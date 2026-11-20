"""Compose the video: spectrograms, captions, narration, sound clips, and final checks."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict
from scipy import signal

from voxmaris.contracts import SourceRef
from voxmaris.errors import PermanentError
from voxmaris.runner import Tool, ToolContext, ToolResult
from voxmaris.tools import overlays, prelude
from voxmaris.tools.dive import DiveOutput
from voxmaris.tools.narrate import NarrateOutput

Audio = NDArray[np.float64]

WIDTH, HEIGHT = 1920, 1080
PRELUDE_FPS = 15
PRELUDE_MIN_S = 8.0
PRELUDE_VOICE_AT = 0.8
DIVE_FPS = 30
DIVE_AFTER_S = 6.0  # under the surface, with the recording and the depth readout
DIVE_LEAD_S = 0.5  # the voice is done this long before the camera goes under
DIVE_MAX_STRETCH = 2.5  # how far the approach may be slowed so the voice fits inside it
DIVE_ABOVE_DB = -12.0  # the bed above the surface, relative to the bed
DIVE_UNDER_DB = 4.0  # and under it: the recording itself, a little louder than the bed
DIVE_ENTRY_RAMP_S = 0.4
DIVE_CARD_IN_S = (0.6, 1.4)
DIVE_DEPTH_LEAD_S = 0.3
AUDIO_RATE = 48000
LEAD_S = 1.5  # silence between the voice and the sound it introduces
BETWEEN_CLIPS_S = 1.2  # two sounds played back to back blur into one
GAP_AFTER_CLIP_S = 1.5  # let a sound land before talking over the quiet after it
BED_DB = -26.0  # the recording's own ambience under everything, audible but below the voice
FADE_S = 0.3
CLIP_VIEW_PAD_S = 1.0
LOW_SOUND_HZ = 250.0
LOW_RATE = 1000
SPEED_UP = 8
# A clip's spectrogram is averaged down to at most this many time columns before it is drawn:
# more than any picture is wide (video frames are 1920), so nothing visible is lost, while a
# full-band clip at 48 kHz would otherwise be drawn from tens of thousands of columns (gigabytes).
MAX_COLUMNS = 2400
TARGET_LUFS = -16.0
LUFS_TOLERANCE = 1.5
DURATION_TOLERANCE_S = 1.0
VIDEO_NAME = "video.mp4"
METADATA_NAME = "youtube.json"
THUMBNAIL_NAME = "thumbnail.png"
BACKGROUND = "#0b1320"
TEXT = "#e8eef5"
ACCENT = "#00e5ff"
COLOURS = ["#4fd1ff", "#ffcf6b", "#7be495", "#ff8a7a", "#c792ea", "#f78c6c", "#89ddff"]
_FFMPEG_LOG = ["-y", "-loglevel", "error"]
_ENCODE_ARGS = (
    *("-c:v", "libx264", "-preset", "medium", "-crf", "20", "-threads", "1"),
    *("-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_RATE)),
)

Track = tuple[float, Audio]  # when a sound starts in the segment, and the sound
Draw = Callable[[Figure], Axes | None]
Stages = Callable[[float], list[tuple[float, Draw]]]  # when each picture appears, given voice time


@dataclass(frozen=True)
class ClipView:
    """A clip as seen and heard: samples at `rate`, the band kept, and how much slower it is."""

    speed: int
    rate: int
    f_lo: float
    f_hi: float
    seconds: float
    samples: Audio
    is_low: bool


@dataclass(frozen=True)
class Voice:
    """One segment's narration. `narrated` is false when the plan gives it no line at all."""

    speech: Audio
    narrated: bool

    @property
    def seconds(self) -> float:
        return len(self.speech) / AUDIO_RATE


class RenderInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: SourceRef
    title: str
    plan: str
    script: str
    soundscape: str
    narration: NarrateOutput
    page_url: str = ""
    dive: DiveOutput | None = None  # AI footage for the prelude; absent means the map zoom


class VideoReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    reference: str
    duration_s: float
    expected_s: float
    loudness_lufs: float
    true_peak_db: float
    width: int
    height: int
    segments: int
    metadata: str = ""
    thumbnail: str = ""
    warnings: list[str] = []


def _ffmpeg(*arguments: str) -> None:
    command = ["ffmpeg", *_FFMPEG_LOG, *arguments]  # the tools are on PATH, the arguments ours
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)  # noqa: S603
    except subprocess.CalledProcessError as exc:
        raise PermanentError(f"ffmpeg failed: {exc.stderr[-300:]}") from exc


def _to_rate(y: Audio, rate: int, speed: int = 1) -> Audio:
    divisor = gcd(AUDIO_RATE, rate * speed)
    resampled: Audio = signal.resample_poly(y, AUDIO_RATE // divisor, rate * speed // divisor)
    return resampled


def _level(z: Audio, db: float = -20.0) -> Audio:
    z = z * 10 ** (db / 20) / (np.sqrt(np.mean(z**2)) + 1e-12)
    limited: Audio = np.tanh(z * 1.5) / 1.5
    return limited


def _fade(z: Audio, seconds: float) -> Audio:
    n = min(int(seconds * AUDIO_RATE), len(z) // 2)
    if n:
        z[:n] *= np.linspace(0, 1, n)
        z[-n:] *= np.linspace(1, 0, n)
    return z


def _caption_parts(text: str, limit: int = 65) -> list[str]:
    parts = [""]
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        if parts[-1] and len(parts[-1]) + len(sentence) > limit:
            parts.append(sentence)
        else:
            parts[-1] = f"{parts[-1]} {sentence}".strip()
    return parts


def _caption_on(path: Path, caption: str) -> None:
    """Burn a caption into an animated frame the way still frames show theirs."""
    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 42)
    box = draw.textbbox((0, 0), caption, font=font)
    width, height = box[2] - box[0], box[3] - box[1]
    x, y = (WIDTH - width) / 2, HEIGHT * 0.925 - height / 2
    draw.rectangle((x - 18, y - 14, x + width + 18, y + height + 18), fill=(0, 0, 0))
    draw.text((x, y), caption, font=font, fill=(232, 238, 245))
    image.save(path)


def _caption_marks(parts: list[str], seconds: float) -> NDArray[np.float64]:
    """When each caption part ends, in proportion to its length, the last at `seconds`."""
    lengths = np.array([max(len(c), 1) for c in parts], float)
    marks: NDArray[np.float64] = np.cumsum(lengths) / lengths.sum() * seconds
    return marks


def _fades(total: float) -> str:
    return f"fade=t=in:st=0:d={FADE_S},fade=t=out:st={max(total - FADE_S, 0):.3f}:d={FADE_S}"


def _play_in_turn(sounds: list[Audio], first_at: float) -> list[float]:
    """Start times that play each sound after the last, with a pause so they do not blur."""
    out = []
    at = first_at
    for audio in sounds:
        out.append(at)
        at += len(audio) / AUDIO_RATE + BETWEEN_CLIPS_S
    return out


def _smooth(x: float) -> float:
    return float(0.5 - 0.5 * np.cos(np.pi * min(max(x, 0.0), 1.0)))


def _ramp(at: float, start: float, end: float) -> float:
    """0 before `start`, 1 after `end`, smooth in between."""
    return _smooth((at - start) / max(end - start, 1e-9))


def _retime(src_s: float, breach_src: float, breach: float, total: float) -> str:
    """Slow the approach so the surface is crossed at `breach`, and fill the rest after it."""
    pre = breach / breach_src
    post = (total - breach) / max(src_s - breach_src, 1e-6)
    return (
        f"[0:v]split[a][b];"
        f"[a]trim=0:{breach_src},setpts=(PTS-STARTPTS)*{pre:.5f}[pre];"
        f"[b]trim={breach_src},setpts=(PTS-STARTPTS)*{post:.5f}[post];"
        f"[pre][post]concat=n=2:v=1:a=0,minterpolate=fps={DIVE_FPS}:mi_mode=blend,"
        f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,crop={WIDTH}:{HEIGHT}[v]"
    )


def _fewer_columns(
    power: NDArray[np.float64], t: NDArray[np.float64], most: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The spectrogram with neighbouring time columns averaged, so it has at most `most`."""
    step = -(-power.shape[1] // most)  # ceiling division
    if step <= 1:
        return power, t
    usable = power.shape[1] // step * step
    pooled = power[:, :usable].reshape(power.shape[0], -1, step).mean(axis=2)
    return pooled, t[:usable].reshape(-1, step).mean(axis=1)


def _window(rate: int, seconds: float) -> int:
    return max(256, int(2 ** round(np.log2(rate * seconds))))


class Studio:
    """Draws and mixes one segment at a time. Knows beats, never anything about one recording."""

    def __init__(self, inp: RenderInput, artifacts: Path) -> None:
        self.inp = inp
        self.artifacts = artifacts
        self.frames_dir = artifacts / "video"
        shutil.rmtree(self.frames_dir, ignore_errors=True)
        self.frames_dir.mkdir()
        self.stills: list[float] = []
        self.clock = 0.0  # where the current segment starts in the video, for the shared bed
        self.voice_seconds = 0.0
        self.words = 0
        self.plan = json.loads((artifacts / inp.plan).read_text())
        self.script: dict[str, str] = json.loads((artifacts / inp.script).read_text())
        self.sections = self.plan["sections"]
        with sf.SoundFile(inp.source.path) as handle:
            self.rate = int(handle.samplerate)
            self.frames = len(handle)
        self.total = self.frames / self.rate
        self.top = self.rate / 2 * 0.95
        scape = json.loads((artifacts / inp.soundscape).read_text())
        edges = np.asarray(scape["edges"], float)
        db = np.asarray(scape["db"], float).T
        self.map_freqs = np.sqrt(edges[:-1] * edges[1:])
        self.map_times = np.asarray(scape["times"], float) / 3600
        self.map_db = db - np.median(db, axis=1, keepdims=True)
        typical = self.sections[0]["ambience_s"] if self.sections else 0.0
        self.bed = _level(self.read(typical, 40.0) if self.total > 1 else np.zeros(1000), BED_DB)
        self.bed = _to_rate(self.bed, self.rate)
        plt.rcParams.update(
            {
                "figure.facecolor": BACKGROUND,
                "axes.facecolor": BACKGROUND,
                "text.color": TEXT,
                "axes.labelcolor": "#b8c4d2",
                "xtick.color": "#8fa1b5",
                "ytick.color": "#8fa1b5",
                "axes.edgecolor": "#33445a",
                "font.size": 15,
            }
        )

    def read(self, t0: float, seconds: float) -> Audio:
        start = max(0.0, t0)
        frames = int(min(seconds, self.total - start) * self.rate)
        with sf.SoundFile(self.inp.source.path) as handle:
            handle.seek(int(start * self.rate))
            data = handle.read(frames, dtype="float64", always_2d=True)[:, 0]
        cleaned: Audio = np.nan_to_num(data)
        return cleaned - float(cleaned.mean())

    # ---- picture pieces ----
    def _frame(self, title: str, subtitle: str, caption: str) -> Figure:
        figure = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100)
        if title:
            figure.text(0.04, 0.93, title, fontsize=38, weight="bold")
        if subtitle:
            figure.text(0.04, 0.885, subtitle, fontsize=20, color="#8fd3ff")
        if caption:
            figure.text(
                0.5, 0.075, caption, fontsize=30, ha="center", va="center", wrap=True,
                bbox={"facecolor": "black", "alpha": 0.6, "edgecolor": "none", "pad": 12},
            )  # fmt: skip
        return figure

    def _ribbon(
        self,
        figure: Figure,
        marks: tuple[float, ...] = (),
        highlight: tuple[float, float] | None = None,
    ) -> None:
        ax = figure.add_axes((0.04, 0.012, 0.92, 0.018))
        ax.set_xlim(0, self.total)
        ax.set_ylim(0, 1)
        ax.axis("off")
        for section in self.sections:
            colour = COLOURS[(section["number"] - 1) % len(COLOURS)]
            ax.axvspan(section["start_s"], section["end_s"], color=colour, alpha=0.45, lw=0)
        if highlight:
            ax.axvspan(*highlight, color="white", alpha=0.9, lw=0)
        for mark in marks:
            ax.axvline(mark, color="white", lw=2.5)

    def _map(self, ax: Axes, marks: tuple[float, ...] = ()) -> None:
        ax.pcolormesh(
            self.map_times,
            self.map_freqs,
            self.map_db,
            shading="auto",
            cmap="magma",
            vmin=-3,
            vmax=14,
            rasterized=True,
        )
        ax.set_yscale("log")
        ax.set_ylim(10, self.top)
        ax.set_xlabel("hours")
        ax.set_ylabel("pitch (Hz)")
        for section in self.sections[1:]:
            ax.axvline(section["start_s"] / 3600, color="white", lw=1.2, alpha=0.7)
        for mark in marks:
            ax.axvline(mark / 3600, color=ACCENT, lw=2.5)

    def _view(self, clip: dict[str, float], low: float | None = None) -> ClipView:
        """How a clip is shown and played: padded in time, banded in pitch, low sounds sped up."""
        is_low = clip["f_hi"] < LOW_SOUND_HZ
        speed = SPEED_UP if is_low else 1
        f_lo = max(5.0, clip["f_lo"] / 1.5 if low is None else low)
        f_hi = min(500.0 if is_low else self.top, max(clip["f_hi"] * 1.5, f_lo * 3))
        start = max(0.0, clip["t0"] - CLIP_VIEW_PAD_S * speed)
        end = min(self.total, clip["t1"] + CLIP_VIEW_PAD_S * speed)
        rate = LOW_RATE if is_low else self.rate
        x = self.read(start, end - start)
        y = signal.resample_poly(x, LOW_RATE, self.rate) if is_low else x
        return ClipView(speed, rate, f_lo, f_hi, end - start, y, is_low)

    def _picture(
        self, ax: Axes, clip: dict[str, float], low: float | None = None
    ) -> tuple[float, int, float, float]:
        """Draw a clip with room around it. Returns seconds shown, playback speed and pitch band."""
        view = self._view(clip, low)
        seconds_per_window = 0.043 if view.f_hi < 1500 else 0.0107
        window = 1024 if view.is_low else _window(view.rate, seconds_per_window)
        f, t, power = signal.spectrogram(
            view.samples, view.rate, nperseg=window, noverlap=int(window * 0.95)
        )
        keep = (f >= view.f_lo) & (f <= view.f_hi)
        power, t = _fewer_columns(power[keep], t, MAX_COLUMNS)
        db = 10 * np.log10(power + 1e-20)
        shown = db - np.percentile(db, 30)
        ax.pcolormesh(
            t,
            f[keep],
            shown,
            shading="gouraud",
            cmap="magma",
            vmin=0,
            vmax=float(np.percentile(shown, 99.8)),
            rasterized=True,
        )
        ax.set_xlim(0, view.seconds)
        ax.set_ylim(view.f_lo, view.f_hi)
        ax.set_ylabel("pitch (Hz)")
        ax.set_xlabel("seconds" if view.speed == 1 else "seconds, played faster so it can be heard")
        return view.seconds, view.speed, view.f_lo, view.f_hi

    def _clip_audio(self, clip: dict[str, float]) -> Audio:
        view = self._view(clip)
        band = signal.butter(
            4,
            [max(view.f_lo, 3.0), min(view.f_hi, view.rate / 2 * 0.95)],
            "bandpass",
            fs=view.rate,
            output="sos",
        )
        samples = signal.sosfiltfilt(band, view.samples)
        return _fade(_level(_to_rate(samples, view.rate, view.speed)), 0.05)

    def _band_audio(self, clip: dict[str, float], pad: float = 0.0) -> Audio:
        """A long clip at its own speed, kept to its sound's band so other sounds stay quiet."""
        start, end = max(0.0, clip["t0"] - pad), min(self.total, clip["t1"] + pad)
        f_lo, f_hi = max(10.0, clip["f_lo"] / 1.5), min(self.top, clip["f_hi"] * 1.5)
        band = signal.butter(4, [f_lo, max(f_hi, f_lo * 2)], "bandpass", fs=self.rate, output="sos")
        x = signal.sosfiltfilt(band, self.read(start, end - start))
        return _fade(_level(_to_rate(x, self.rate)), 0.2)

    # ---- assembling one segment ----
    def _bed(self, total: float) -> Audio:
        """The ambience for the next `total` seconds, carried on from where the last segment left
        off, so it plays without a restart or a gap from one segment to the next."""
        needed = int(total * AUDIO_RATE)
        start = int(self.clock * AUDIO_RATE) % max(len(self.bed), 1)
        repeats = int((start + needed) / max(len(self.bed), 1)) + 1
        return np.tile(self.bed, repeats)[start : start + needed]

    def _narration(self, sid: str) -> Voice:
        """The narrator's line for a segment, counted towards the review's pace and share."""
        recorded = self.inp.narration.segments.get(sid)
        if recorded is None:
            return Voice(np.zeros(0), narrated=False)
        voice, voice_rate = sf.read(self.artifacts / recorded.file, dtype="float64")
        speech = _to_rate(voice, int(voice_rate))
        self.voice_seconds += len(speech) / AUDIO_RATE
        self.words += len(self.script.get(sid, "").split())
        return Voice(speech, narrated=True)

    def _mix(self, voice: Voice, placed: list[Track], voice_at: float, total: float) -> Audio:
        mix = self._bed(total)
        for t, a in placed:
            i = int(t * AUDIO_RATE)
            mix[i : i + len(a)] = 0.0  # the background would add noise to the recording played
            mix[i : i + len(a)] += a[: max(0, len(mix) - i)]
        if voice.seconds:
            i = int(voice_at * AUDIO_RATE)
            mix[i : i + len(voice.speech)] += voice.speech[: max(0, len(mix) - i)] * 0.9
        return _fade(mix, FADE_S)

    def _still_schedule(
        self, sid: str, voice: Voice, voice_at: float, total: float
    ) -> tuple[list[str], list[float]]:
        """One frame per caption part, each held for its share of the voice."""
        parts = _caption_parts(self.script.get(sid, "")) if voice.narrated else [""]
        if not voice.seconds:
            return parts, [total]
        spans = np.diff(np.r_[0.0, _caption_marks(parts, max(voice.seconds, 0.01))])
        spans[-1] += total - (voice_at + voice.seconds)
        if voice_at > 0.6:  # a silent frame carries the picture until the voice comes in
            return ["", *parts], [voice_at, *spans]
        return parts, list(spans)

    def _staged_schedule(
        self, sid: str, voice: Voice, voice_at: float, total: float, stages: Stages
    ) -> tuple[list[str], list[float], list[Draw]]:
        """One frame per stage; the caption shows only while the narrator is still talking."""
        timeline = stages(voice.seconds)
        spoken = self.script.get(sid, "")
        captions: list[str] = []
        spans: list[float] = []
        ends = [start for start, _ in timeline[1:]] + [total]
        for (start, _), end in zip(timeline, ends, strict=True):
            captions.append(spoken if start < voice_at + voice.seconds else "")
            spans.append(max(end - start, 0.04))
        return captions, spans, [draw for _, draw in timeline]

    def _draw_frames(
        self, sid: str, title: str, subtitle: str, schedule: list[tuple[str, float, Draw]]
    ) -> list[Path]:
        images: list[Path] = []
        for index, (caption, seconds, draw) in enumerate(schedule):
            figure = self._frame(title, subtitle, caption)
            draw(figure)
            path = self.frames_dir / f"{sid}_{index}.png"
            figure.savefig(path, dpi=100)
            images.append(path)
            if not sid.startswith("e_cta"):
                self.stills.append(seconds)
            plt.close(figure)
        return images

    def build(
        self,
        sid: str,
        title: str,
        subtitle: str,
        draw: Draw,
        tracks: list[Track] | Callable[[float], list[Track]] | None = None,
        voice_at: float | Callable[[list[Track]], float] = 0.4,
        after: float = 1.2,
        stages: Stages | None = None,
    ) -> float:
        """One segment: picture, voice, sounds. `tracks` and `voice_at` may depend on timing."""
        voice = self._narration(sid)
        placed = tracks(voice.seconds) if callable(tracks) else (tracks or [])
        starts = voice_at(placed) if callable(voice_at) else voice_at
        ends = [starts + voice.seconds + after] if voice.seconds else [after]
        ends += [t + len(a) / AUDIO_RATE + 0.3 for t, a in placed]
        total = max(ends)
        mix = self._mix(voice, placed, starts, total)
        if stages is None:
            captions, spans = self._still_schedule(sid, voice, starts, total)
            draws = [draw] * len(captions)
        else:
            captions, spans, draws = self._staged_schedule(sid, voice, starts, total, stages)
        images = self._draw_frames(
            sid, title, subtitle, list(zip(captions, spans, draws, strict=True))
        )
        listing = self.frames_dir / f"{sid}.txt"
        rows = [
            f"file '{p.resolve()}'\nduration {d:.3f}" for p, d in zip(images, spans, strict=True)
        ]
        listing.write_text("\n".join([*rows, f"file '{images[-1].resolve()}'"]) + "\n")
        wave = self.frames_dir / f"{sid}.wav"
        sf.write(wave, np.clip(mix, -1, 1).astype(np.float32), AUDIO_RATE)
        _ffmpeg(
            *("-f", "concat", "-safe", "0", "-i", str(listing), "-i", str(wave)),
            *("-vf", f"fps=30,{_fades(total)},format=yuv420p"),
            "-t", f"{total:.3f}", *_ENCODE_ARGS, str(self.frames_dir / f"{sid}.mp4"),
        )  # fmt: skip
        return total

    # ---- the teaser's beats ----
    def _prelude(self, item: dict[str, Any]) -> float:
        """From space to the place, then down to the hydrophone, under the spoken context."""
        if self.inp.dive is not None:
            return self._dive_prelude(item, self.inp.dive)
        sid = item["id"]
        voice = self._narration(sid)
        total = max(PRELUDE_MIN_S, PRELUDE_VOICE_AT + voice.seconds + 1.0)
        mix = self._mix(voice, [], PRELUDE_VOICE_AT, total)
        paths = prelude.frames(
            self.plan.get("meta", {}), self.plan.get("zones", []), total, PRELUDE_FPS,
            (WIDTH, HEIGHT), self.frames_dir, sid,
        )  # fmt: skip
        captions = _caption_parts(self.script.get(sid, "")) if voice.seconds else []
        if captions:
            ends = PRELUDE_VOICE_AT + _caption_marks(captions, voice.seconds)
            for index, path in enumerate(paths):
                at = index / PRELUDE_FPS
                if PRELUDE_VOICE_AT <= at < ends[-1]:
                    _caption_on(path, captions[int(np.searchsorted(ends, at, side="right"))])
        wave = self.frames_dir / f"{sid}.wav"
        sf.write(wave, np.clip(mix, -1, 1).astype(np.float32), AUDIO_RATE)
        _ffmpeg(
            "-framerate", str(PRELUDE_FPS), "-i", str(self.frames_dir / f"{sid}_%04d.png"),
            "-i", str(wave), "-vf", f"fps=30,{_fades(total)},format=yuv420p", "-t", f"{total:.3f}",
            *_ENCODE_ARGS, str(self.frames_dir / f"{sid}.mp4"),
        )  # fmt: skip
        return total

    # ---- the AI dive: one continuous clip, no fades or cuts into or out of it ----
    def _dive_prelude(self, item: dict[str, Any], dive: DiveOutput) -> float:
        """Where we are, said while the camera closes in; then the surface, the recording's own
        sound, and the depth on screen. The voice is done before the camera goes under."""
        sid = item["id"]
        meta = self.plan.get("meta", {})
        zones = [(float(z["bottom_m"]), str(z["name"])) for z in self.plan.get("zones", [])]
        voice = self._narration(sid)
        wanted = PRELUDE_VOICE_AT + voice.seconds + DIVE_LEAD_S
        breach = min(max(wanted, dive.breach_s), dive.breach_s * DIVE_MAX_STRETCH)
        total = breach + DIVE_AFTER_S
        graph = _retime(dive.seconds, dive.breach_s, breach, total)
        _ffmpeg(
            "-i", str(self.artifacts / dive.reference), "-filter_complex", graph, "-map", "[v]",
            "-t", f"{total:.3f}", str(self.frames_dir / f"{sid}_%04d.png"),
        )  # fmt: skip
        depth_m = float(meta["depth_m"]) if "depth_m" in meta else 0.0
        for index, path in enumerate(sorted(self.frames_dir.glob(f"{sid}_*.png"))):
            at = index / DIVE_FPS
            image = Image.open(path).convert("RGB")
            card = _ramp(at, *DIVE_CARD_IN_S) * (1 - _ramp(at, breach - 0.9, breach - 0.3))
            if card > 0:
                image = overlays.place_card(image, meta, card).convert("RGB")
            under = at - breach - DIVE_DEPTH_LEAD_S
            if depth_m and under > 0:
                now = depth_m * _smooth(under / (total - breach - DIVE_DEPTH_LEAD_S - 0.5))
                image = overlays.depth_readout(
                    image, now, depth_m, zones, _ramp(under, 0.0, 0.6)
                ).convert("RGB")
            overlays.disclosure_tag(image, dive.tag).convert("RGB").save(path)
        wave = self.frames_dir / f"{sid}.wav"
        sf.write(
            wave,
            np.clip(self._dive_audio(voice, breach, total), -1, 1).astype(np.float32),
            AUDIO_RATE,
        )
        _ffmpeg(
            "-framerate", str(DIVE_FPS), "-i", str(self.frames_dir / f"{sid}_%04d.png"),
            "-i", str(wave), "-vf", "format=yuv420p", "-t", f"{total:.3f}",
            *_ENCODE_ARGS, str(self.frames_dir / f"{sid}.mp4"),
        )  # fmt: skip
        return total

    def _dive_audio(self, voice: Voice, breach: float, total: float) -> Audio:
        """A quiet sea above the surface, the recording itself right after the crossing."""
        t = np.arange(int(total * AUDIO_RATE)) / AUDIO_RATE
        entry = np.clip((t - (breach - 0.1)) / DIVE_ENTRY_RAMP_S, 0.0, 1.0)
        above = self._bed(total)
        mix = (
            above * 10 ** (DIVE_ABOVE_DB / 20) * (1 - entry)
            + above * 10 ** (DIVE_UNDER_DB / 20) * entry
        )
        if voice.seconds:
            i = int(PRELUDE_VOICE_AT * AUDIO_RATE)
            mix[i : i + len(voice.speech)] += voice.speech[: max(0, len(mix) - i)] * 0.9
        edge = int(0.05 * AUDIO_RATE)  # only enough to avoid a click; no audible fade
        mix[:edge] *= np.linspace(0, 1, edge)
        mix[-edge:] *= np.linspace(1, 0, edge)
        return mix

    def _intro(self, item: dict[str, Any]) -> float:
        """The busiest seconds play over the whole recording; then the voice says what it is."""
        clip = item["clip"]
        audio = self._band_audio(clip)
        seconds = len(audio) / AUDIO_RATE

        def draw(figure: Figure) -> Axes:
            ax = figure.add_axes((0.06, 0.17, 0.9, 0.68))
            self._map(ax, marks=(clip["t0"],))
            self._ribbon(figure, (clip["t0"],))
            return ax

        place = self.plan.get("meta", {}).get("place", "")
        return self.build(
            item["id"], self.inp.title, place or "the whole recording in one picture", draw,
            tracks=[(0.4, audio)], voice_at=0.4 + seconds + GAP_AFTER_CLIP_S,
        )  # fmt: skip

    def _list(self, figure: Figure, lit: int | None) -> None:
        """What was found, one line each; the row being played is lit."""
        rows = self.plan["rows"]
        figure.text(0.04, 0.8, self._found_text(), fontsize=40, weight="bold", color=TEXT)
        for index, row in enumerate(rows):
            y = 0.68 - index * 0.1
            on = lit is None or index == lit
            colour = ACCENT if index == lit else (TEXT if on else "#5c6b7d")
            weight = "bold" if index == lit else "normal"
            figure.text(0.05, y, row["screen"], fontsize=30, weight=weight, color=colour)
            detail_colour = "#8fa3b8" if on else "#45505e"
            figure.text(0.05, y - 0.04, row["detail"], fontsize=20, color=detail_colour)

    def _found_text(self) -> str:
        return f"{'at least ' if self.plan.get('capped') else ''}{self.plan['found']:,} sounds"

    def _found(self, item: dict[str, Any]) -> float:
        def draw(figure: Figure) -> Axes:
            self._list(figure, None)
            ax = figure.add_axes((0.46, 0.17, 0.5, 0.62))
            self._map(ax)
            return ax

        return self.build(item["id"], "What was found", "", draw)

    def _row(self, item: dict[str, Any]) -> float:
        """The row is lit, its clearest sound plays, and its spectrogram fills the side."""
        examples = item["examples"]
        sounds = [self._clip_audio(clip) for clip in examples]

        def picture(index: int) -> Any:
            def draw(figure: Figure) -> Axes:
                self._list(figure, item["row"])
                ax = figure.add_axes((0.46, 0.17, 0.5, 0.62))
                self._picture(ax, examples[index])
                self._ribbon(figure, (examples[index]["t0"],))
                return ax

            return draw

        def starts(voice: float) -> list[float]:
            return _play_in_turn(sounds, 0.4 + voice + LEAD_S)

        return self.build(
            item["id"], "What was found", "", picture(0),
            tracks=lambda voice: list(zip(starts(voice), sounds, strict=True)),
            stages=lambda voice: [
                (0.0, picture(0)),
                *[(t, picture(i)) for i, t in enumerate(starts(voice)) if i],
            ],
        )  # fmt: skip

    def _parts(self, item: dict[str, Any]) -> float:
        """A typical sound from each part that differs, one after another, each one lit in turn."""
        examples, labels = item["examples"], item["labels"]
        sounds = [self._clip_audio(clip) for clip in examples]

        def picture(lit: int | None) -> Any:
            def draw(figure: Figure) -> Axes:
                width = 0.9 / len(examples)
                last: Axes | None = None
                for index, clip in enumerate(examples):
                    ax = figure.add_axes((0.06 + index * width, 0.17, width - 0.015, 0.62))
                    self._picture(ax, clip)
                    ax.set_title(labels[index], fontsize=20, color=TEXT, pad=10)
                    if index:
                        ax.set_ylabel("")
                    if lit is not None and index != lit:
                        dim = Rectangle(
                            (0, 0), 1, 1, transform=ax.transAxes, color=BACKGROUND, alpha=0.65
                        )
                        ax.add_patch(dim)
                    last = ax
                self._ribbon(figure, tuple(e["t0"] for e in examples))
                assert last is not None  # noqa: S101
                return last

            return draw

        def starts(voice: float) -> list[float]:
            return _play_in_turn(sounds, 0.4 + voice + LEAD_S)

        return self.build(
            item["id"], "Parts that differ", "a typical sound from each", picture(None),
            tracks=lambda voice: list(zip(starts(voice), sounds, strict=True)),
            stages=lambda voice: [
                (0.0, picture(None)),
                *[(t, picture(i)) for i, t in enumerate(starts(voice))],
            ],
        )  # fmt: skip

    def _cta(self, item: dict[str, Any]) -> float:
        url = self.inp.page_url or "link in the description"

        def draw(figure: Figure) -> None:
            figure.text(0.5, 0.66, self._found_text(), fontsize=80, ha="center", weight="bold")
            figure.text(
                0.5,
                0.5,
                "Listen to every one. Mark what you think it is.",
                fontsize=40,
                ha="center",
            )
            figure.text(0.5, 0.34, url, fontsize=38, ha="center", color="#8fd3ff")

        return self.build(item["id"], "", "", draw, after=4.0)

    def render(self) -> tuple[list[Path], float, list[tuple[str, float]]]:
        handlers = {
            "prelude": self._prelude, "intro": self._intro, "found": self._found,
            "row": self._row, "parts": self._parts, "cta": self._cta,
        }  # fmt: skip
        elapsed = 0.0
        starts: dict[str, float] = {}
        paths: list[Path] = []
        for item in self.plan["segments"]:
            starts[item["id"]] = elapsed
            self.clock = elapsed
            elapsed += handlers[item["kind"]](item)
            paths.append(self.frames_dir / f"{item['id']}.mp4")
        chapters = [(c["title"], starts[c["segment"]]) for c in self.plan["chapters"]]
        return paths, elapsed, chapters

    def thumbnail(self, path: Path) -> None:
        first = next(
            (s["examples"][0] for s in self.plan["segments"] if s["kind"] == "row"),
            next(s["clip"] for s in self.plan["segments"] if s["kind"] == "intro"),
        )
        figure = plt.figure(figsize=(12.8, 7.2), dpi=100)
        ax = figure.add_axes((0.0, 0.0, 1.0, 1.0))
        self._picture(ax, first)
        ax.axis("off")
        figure.text(
            0.05,
            0.8,
            "What made these sounds?",
            fontsize=64,
            weight="bold",
            color="white",
            bbox={"facecolor": "black", "alpha": 0.55, "pad": 14},
        )
        figure.savefig(path, dpi=100)
        plt.close(figure)


MAX_STILL_S = 15.0
MIN_VOICE_SHARE = 0.35
MAX_VOICE_SHARE = 0.75
WORDS_PER_MINUTE = (110.0, 175.0)
MIN_CHAPTER_S = 10.0


def review(studio: Studio, total: float, chapters: list[tuple[str, float]]) -> list[str]:
    """What a careful editor would flag. Warnings, not failures: the video is still made."""
    warnings: list[str] = []
    longest = max(studio.stills, default=0.0)
    if longest > MAX_STILL_S:
        warnings.append(f"a still picture holds for {longest:.0f} s")
    share = studio.voice_seconds / max(total, 1.0)
    if not MIN_VOICE_SHARE <= share <= MAX_VOICE_SHARE:
        warnings.append(f"narration covers {share:.0%} of the video")
    pace = studio.words / max(studio.voice_seconds / 60, 1e-6)
    if not WORDS_PER_MINUTE[0] <= pace <= WORDS_PER_MINUTE[1]:
        warnings.append(f"narration pace is {pace:.0f} words a minute")
    starts = [start for _, start in chapters]
    gaps = np.diff([*starts, total])
    if len(chapters) < 3 or starts[0] != 0.0 or (gaps < MIN_CHAPTER_S).any():
        warnings.append("chapters would not be accepted by YouTube")
    return warnings


def _timestamp(seconds: float) -> str:
    whole = int(seconds)
    return f"{whole // 60}:{whole % 60:02d}"


def _hours(seconds: float) -> str:
    hours = seconds / 3600
    if hours >= 1.5:
        return f"{round(hours)} hours"
    return "An hour" if hours >= 0.75 else f"{max(1, round(seconds / 60))} minutes"


def write_metadata(studio: Studio, chapters: list[tuple[str, float]], path: Path) -> None:
    """Write the title, description and YouTube chapters beside the video."""
    plan = studio.plan
    total = plan["found"]
    more = "+" if plan.get("capped") else ""
    url = studio.inp.page_url or "(link to come)"
    lines = [f"{_timestamp(start)} {title}" for title, start in chapters]
    length = _hours(plan["total_s"])
    description = (
        f"{total:,}{more} sounds picked out automatically from {length.lower()} "
        "of a hydrophone recording.\n\n"
        f"Listen to every sound and mark what you think it is: {url}\n\n"
        + "\n".join(lines)
        + "\n\nSources are named only where a detector has measured evidence. "
        "Most sounds are still unidentified."
    )
    path.write_text(
        json.dumps(
            {
                "title": (f"What made these sounds? {length} under water, {total:,}{more} sounds"),
                "description": description,
                "chapters": lines,
            },
            indent=1,
        )
    )


def _loudness(path: Path) -> dict[str, str]:
    """Measure integrated loudness and true peak with ffmpeg's loudnorm, which prints JSON."""
    audio_filter = f"loudnorm=I={TARGET_LUFS}:TP=-1.5:LRA=11:print_format=json"
    command = ["ffmpeg", "-nostats", "-hide_banner", "-i", str(path), "-af", audio_filter]
    result = subprocess.run(  # noqa: S603
        [*command, "-f", "null", "-"], capture_output=True, text=True, check=False
    )
    text = result.stderr
    measured: dict[str, str] = json.loads(text[text.rindex("{") : text.rindex("}") + 1])
    return measured


def _remix_audio(source: Path, audio_filter: str, output: Path) -> None:
    """Copy the picture, run the sound through `audio_filter` and re-encode it."""
    _ffmpeg(
        "-i", str(source), "-c:v", "copy", "-af", audio_filter,
        "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_RATE), str(output),
    )  # fmt: skip


def _finish(paths: list[Path], directory: Path, output: Path) -> None:
    """Join the segments, normalise loudness, then correct any remaining offset with plain gain."""
    listing = directory / "all.txt"
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in paths))
    raw = directory / "raw.mp4"
    _ffmpeg("-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(raw))
    m = _loudness(raw)
    second = (
        f"loudnorm=I={TARGET_LUFS}:TP=-1.5:LRA=11:"
        f"measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
        f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
        f"offset={m['target_offset']}:linear=true"
    )
    normalised = directory / "normalised.mp4"
    _remix_audio(raw, second, normalised)
    gap = TARGET_LUFS - float(_loudness(normalised)["input_i"])
    _remix_audio(normalised, f"volume={gap:.2f}dB,alimiter=limit=0.89:level=false", output)


def _streams(path: Path) -> dict[str, Any]:
    entries = "stream=codec_type,width,height,duration:format=duration"
    result = subprocess.run(  # noqa: S603
        ["ffprobe", "-v", "error", "-show_entries", entries, "-of", "json", str(path)],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    )
    probed: dict[str, Any] = json.loads(result.stdout)
    return probed


def check_video(path: Path, expected_s: float, segments: int, reference: str) -> VideoReport:
    """The gate runs on the finished file, not on anything that fed it."""
    probe = _streams(path)
    kinds = {stream["codec_type"]: stream for stream in probe["streams"]}
    if "video" not in kinds or "audio" not in kinds:
        raise PermanentError("the rendered file is missing a video or audio stream")
    duration = float(probe["format"]["duration"])
    if abs(duration - expected_s) > DURATION_TOLERANCE_S:
        raise PermanentError(f"video is {duration:.1f} s, expected {expected_s:.1f} s")
    if (
        abs(float(kinds["video"]["duration"]) - float(kinds["audio"]["duration"]))
        > DURATION_TOLERANCE_S
    ):
        raise PermanentError("video and audio streams differ in length")
    measured = _loudness(path)
    lufs, peak = float(measured["input_i"]), float(measured["input_tp"])
    if abs(lufs - TARGET_LUFS) > LUFS_TOLERANCE:
        raise PermanentError(f"loudness is {lufs:.1f} LUFS, target {TARGET_LUFS}")
    return VideoReport(
        reference=reference,
        duration_s=duration,
        expected_s=expected_s,
        loudness_lufs=lufs,
        true_peak_db=peak,
        width=int(kinds["video"]["width"]),
        height=int(kinds["video"]["height"]),
        segments=segments,
    )


class RenderVideo(Tool[RenderInput, VideoReport]):
    name = "render_video"
    version = "16"
    input_model = RenderInput
    output_model = VideoReport
    timeout_s = 7200.0

    def run(self, inp: RenderInput, ctx: ToolContext) -> ToolResult[VideoReport]:
        if shutil.which("ffmpeg") is None:
            raise PermanentError("ffmpeg is not installed")
        studio = Studio(inp, ctx.artifacts_dir)
        paths, expected, chapters = studio.render()
        output = ctx.artifacts_dir / VIDEO_NAME
        _finish(paths, studio.frames_dir, output)
        write_metadata(studio, chapters, ctx.artifacts_dir / METADATA_NAME)
        studio.thumbnail(ctx.artifacts_dir / THUMBNAIL_NAME)
        report = check_video(output, expected, len(paths), VIDEO_NAME)
        warnings = review(studio, expected, chapters)
        return ToolResult(
            report.model_copy(
                update={
                    "metadata": METADATA_NAME,
                    "thumbnail": THUMBNAIL_NAME,
                    "warnings": warnings,
                }
            )
        )
