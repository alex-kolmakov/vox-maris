"""Compose the video: spectrograms, captions, narration, sound clips, and final checks."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from math import gcd
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy import signal

from voxmaris.contracts import SourceRef
from voxmaris.errors import PermanentError
from voxmaris.runner import Tool, ToolContext, ToolResult
from voxmaris.tools.narrate import NarrateOutput

Audio = NDArray[np.float64]

WIDTH, HEIGHT = 1920, 1080
AUDIO_RATE = 48000
LEAD_S = 1.5  # silence between the voice and the sound it introduces
BETWEEN_CLIPS_S = 1.2  # two sounds played back to back blur into one
GAP_AFTER_CLIP_S = 1.5  # let a sound land before talking over the quiet after it
BED_DB = -38.0
FADE_S = 0.3
GAME_THINK_S = 3.0
CLIP_VIEW_PAD_S = 1.0
LOW_SOUND_HZ = 250.0
LOW_RATE = 1000
SPEED_UP = 8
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


class RenderInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: SourceRef
    title: str
    plan: str
    script: str
    soundscape: str
    narration: NarrateOutput
    page_url: str = ""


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
    command = ["ffmpeg", *_FFMPEG_LOG, *arguments]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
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


GAME_ENVELOPE_BINS = 400
WIPE_DIM = 0.7  # the picture shows faintly while the narrator talks, then lights up as it plays


def _caption_parts(text: str, limit: int = 65) -> list[str]:
    parts = [""]
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        if parts[-1] and len(parts[-1]) + len(sentence) > limit:
            parts.append(sentence)
        else:
            parts[-1] = f"{parts[-1]} {sentence}".strip()
    return parts


def _elapsed(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 3600}:{total % 3600 // 60:02d}:{total % 60:02d}"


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
            }  # fmt: skip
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
        ax.pcolormesh(self.map_times, self.map_freqs, self.map_db, shading="auto", cmap="magma", vmin=-3, vmax=14, rasterized=True)  # fmt: skip
        ax.set_yscale("log")
        ax.set_ylim(10, self.top)
        ax.set_xlabel("hours")
        ax.set_ylabel("pitch (Hz)")
        for section in self.sections[1:]:
            ax.axvline(section["start_s"] / 3600, color="white", lw=1.2, alpha=0.7)
        for mark in marks:
            ax.axvline(mark / 3600, color=ACCENT, lw=2.5)

    def _picture(
        self, ax: Axes, clip: dict[str, float], low: float | None = None
    ) -> tuple[float, int, float, float]:
        """Draw a clip with room before and after. Returns seconds shown, playback speed and band."""
        is_low = clip["f_hi"] < LOW_SOUND_HZ
        speed = SPEED_UP if is_low else 1
        rate = LOW_RATE if is_low else self.rate
        f_lo = max(5.0, clip["f_lo"] / 1.5 if low is None else low)
        f_hi = min(500.0 if is_low else self.top, max(clip["f_hi"] * 1.5, f_lo * 3))
        start = max(0.0, clip["t0"] - CLIP_VIEW_PAD_S * speed)
        end = min(self.total, clip["t1"] + CLIP_VIEW_PAD_S * speed)
        x = self.read(start, end - start)
        y = signal.resample_poly(x, LOW_RATE, self.rate) if is_low else x
        window = 1024 if is_low else _window(rate, 0.043 if f_hi < 1500 else 0.0107)
        f, t, power = signal.spectrogram(y, rate, nperseg=window, noverlap=int(window * 0.95))
        keep = (f >= f_lo) & (f <= f_hi)
        db = 10 * np.log10(power[keep] + 1e-20)
        ax.pcolormesh(t, f[keep], db - np.percentile(db, 30), shading="gouraud", cmap="magma", vmin=0, vmax=float(np.percentile(db - np.percentile(db, 30), 99.8)), rasterized=True)  # fmt: skip
        ax.set_xlim(0, end - start)
        ax.set_ylim(f_lo, f_hi)
        ax.set_ylabel("pitch (Hz)")
        ax.set_xlabel("seconds" if speed == 1 else "seconds, played faster so it can be heard")
        return end - start, speed, f_lo, f_hi

    def _clip_audio(self, clip: dict[str, float]) -> Audio:
        is_low = clip["f_hi"] < LOW_SOUND_HZ
        speed = SPEED_UP if is_low else 1
        rate = LOW_RATE if is_low else self.rate
        f_lo = max(5.0, clip["f_lo"] / 1.5)
        f_hi = min(500.0 if is_low else self.top, max(clip["f_hi"] * 1.5, f_lo * 3))
        start = max(0.0, clip["t0"] - CLIP_VIEW_PAD_S * speed)
        end = min(self.total, clip["t1"] + CLIP_VIEW_PAD_S * speed)
        x = self.read(start, end - start)
        y = signal.resample_poly(x, LOW_RATE, self.rate) if is_low else x
        band = signal.butter(
            4, [max(f_lo, 3.0), min(f_hi, rate / 2 * 0.95)], "bandpass", fs=rate, output="sos"
        )
        return _fade(_level(_to_rate(signal.sosfiltfilt(band, y), rate, speed)), 0.05)

    def _band_audio(self, clip: dict[str, float], pad: float = 0.0) -> Audio:
        """A long clip at its own speed, kept to its sound's band so other sounds stay quiet."""
        start, end = max(0.0, clip["t0"] - pad), min(self.total, clip["t1"] + pad)
        f_lo, f_hi = max(10.0, clip["f_lo"] / 1.5), min(self.top, clip["f_hi"] * 1.5)
        band = signal.butter(4, [f_lo, max(f_hi, f_lo * 2)], "bandpass", fs=self.rate, output="sos")
        x = signal.sosfiltfilt(band, self.read(start, end - start))
        return _fade(_level(_to_rate(x, self.rate)), 0.2)

    # ---- assembling one segment ----
    def _bed(self, total: float) -> Audio:
        needed = int(total * AUDIO_RATE)
        repeats = int(needed / max(len(self.bed), 1)) + 1
        return np.tile(self.bed, repeats)[:needed]

    def build(
        self, sid: str, title: str, subtitle: str, draw: Any, tracks: Any = None,
        voice_at: Any = 0.4, after: float = 1.2, wipe: Any = None, stages: Any = None,
    ) -> float:  # fmt: skip
        """One segment: picture, voice, sounds. `tracks` and `voice_at` may depend on timing."""
        audio_seg = self.inp.narration.segments.get(sid)
        speech: Audio = np.zeros(0)
        if audio_seg is not None:
            voice, voice_rate = sf.read(self.artifacts / audio_seg.file, dtype="float64")
            speech = _to_rate(voice, int(voice_rate))
        voice_len = len(speech) / AUDIO_RATE
        self.voice_seconds += voice_len
        self.words += len(self.script.get(sid, "").split()) if audio_seg is not None else 0
        placed = tracks(voice_len) if callable(tracks) else (tracks or [])
        starts = voice_at(placed) if callable(voice_at) else voice_at
        ends = [starts + voice_len + after] if voice_len else [after]
        ends += [t + len(a) / AUDIO_RATE + 0.3 for t, a in placed]
        total = max(ends)
        mix = self._bed(total)
        for t, a in placed:
            i = int(t * AUDIO_RATE)
            mix[i : i + len(a)] = 0.0  # the background would add noise to the recording played
            mix[i : i + len(a)] += a[: max(0, len(mix) - i)]
        if voice_len:
            i = int(starts * AUDIO_RATE)
            mix[i : i + len(speech)] += speech[: max(0, len(mix) - i)] * 0.9
        mix = _fade(mix, FADE_S)
        parts = _caption_parts(self.script.get(sid, "")) if audio_seg is not None else [""]
        images: list[Path] = []
        durations: list[float] = []
        lead = starts if voice_len and starts > 0.6 else 0.0
        schedule = ([""] if lead else []) + parts
        lengths = np.array([max(len(c), 1) for c in parts], float)
        spans = np.diff(np.r_[0.0, np.cumsum(lengths) / lengths.sum() * max(voice_len, 0.01)])
        spans[-1] += total - (starts + voice_len) if voice_len else total
        all_spans = ([lead] if lead else []) + list(spans)
        if not voice_len:
            all_spans = [total]
        if stages is not None:
            timeline = stages(voice_len)
            spoken = self.script.get(sid, "")
            schedule, all_spans, draws = [], [], []
            for index, (start, stage_draw) in enumerate(timeline):
                end = timeline[index + 1][0] if index + 1 < len(timeline) else total
                schedule.append(spoken if start < starts + voice_len else "")
                all_spans.append(max(end - start, 0.04))
                draws.append(stage_draw)
        else:
            draws = [draw] * len(schedule)
        box = None
        for index, caption in enumerate(schedule):
            figure = self._frame(title, subtitle, caption)
            axes = draws[index](figure)
            path = self.frames_dir / f"{sid}_{index}.png"
            figure.savefig(path, dpi=100)
            images.append(path)
            durations.append(all_spans[index])
            animated = wipe is not None and index == len(schedule) - 1
            if not animated and not sid.startswith("e_cta"):
                self.stills.append(all_spans[index])
            box = axes.get_position() if axes is not None else None
            plt.close(figure)
        listing = self.frames_dir / f"{sid}.txt"
        rows = [
            f"file '{p.resolve()}'\nduration {d:.3f}"
            for p, d in zip(images, durations, strict=True)
        ]
        listing.write_text("\n".join([*rows, f"file '{images[-1].resolve()}'"]) + "\n")
        wave = self.frames_dir / f"{sid}.wav"
        sf.write(wave, np.clip(mix, -1, 1).astype(np.float32), AUDIO_RATE)
        out = self.frames_dir / f"{sid}.mp4"
        inputs = ["-f", "concat", "-safe", "0", "-i", str(listing), "-i", str(wave)]
        fades = f"fade=t=in:st=0:d={FADE_S},fade=t=out:st={max(total - FADE_S, 0):.3f}:d={FADE_S}"
        graph: list[str] = ["-vf", f"fps=30,{fades},format=yuv420p"]
        if wipe is not None and box is not None:
            delay, sweep = wipe(placed, voice_len)
            x0, width = box.x0 * WIDTH, box.width * WIDTH
            y0, height = (1 - box.y1) * HEIGHT, box.height * HEIGHT
            colour = BACKGROUND.replace("#", "0x")
            inputs += [
                "-f",
                "lavfi",
                "-i",
                f"color=c={colour}@{WIPE_DIM}:s={int(width) + 40}x{int(height) + 4}:d={total},format=rgba",
            ]
            moving = f"x='{x0:.1f}+{width:.1f}*min(max((t-{delay:.3f})/{max(sweep, 0.01):.3f}\\,0)\\,1)':y={y0 - 2:.1f}"
            graph = [
                "-filter_complex",
                f"[0:v]fps=30[b];[b][2:v]overlay={moving}:eof_action=repeat,fps=30,{fades},format=yuv420p",
            ]
        _ffmpeg(
            *inputs, *graph, "-t", f"{total:.3f}", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-threads", "1", "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_RATE), str(out),
        )  # fmt: skip
        return total

    # ---- beats ----
    def _clip_figure(self, clip: dict[str, float], marks: tuple[float, ...] = ()) -> Any:
        def draw(figure: Figure) -> Axes:
            ax = figure.add_axes((0.06, 0.17, 0.9, 0.68))
            self._picture(ax, clip)
            self._ribbon(figure, marks or (clip["t0"],))
            return ax

        return draw

    def _hook(self, item: dict[str, Any]) -> float:
        clip = item["clip"]
        audio = self._clip_audio(clip)
        seconds = len(audio) / AUDIO_RATE
        return self.build(
            item["id"], "Listen", "", self._clip_figure(clip),
            tracks=[(0.4, audio)], voice_at=0.4 + seconds + GAP_AFTER_CLIP_S,
            wipe=lambda placed, _v: (0.4, seconds),
        )  # fmt: skip

    def _listen(self, item: dict[str, Any]) -> float:
        """A short spoken introduction to the part, then its sound."""
        clip = item["clip"]
        audio = self._clip_audio(clip)
        seconds = len(audio) / AUDIO_RATE
        title = item.get("tease", item["title"])
        return self.build(
            item["id"],
            title[:1].upper() + title[1:],
            "listen",
            self._clip_figure(clip),
            tracks=lambda voice: [(0.4 + voice + LEAD_S if voice else 0.5, audio)],
            wipe=lambda placed, voice: (placed[0][0], seconds),
        )

    def _reveal(self, item: dict[str, Any]) -> float:
        clip = item["clip"]
        audio = self._clip_audio(clip)
        return self.build(
            item["id"],
            item["title"],
            "",
            self._clip_figure(clip),
            tracks=lambda voice: [(0.4 + voice + LEAD_S, audio)],
        )

    def _examples(self, item: dict[str, Any]) -> float:
        examples = item["examples"]
        sounds = [self._clip_audio(clip) for clip in examples]

        def picture(lit: int | None) -> Any:
            def draw(figure: Figure) -> Axes:
                width = 0.9 / len(examples)
                last: Axes | None = None
                for index, clip in enumerate(examples):
                    ax = figure.add_axes((0.06 + index * width, 0.17, width - 0.015, 0.68))
                    self._picture(ax, clip)
                    if index:
                        ax.set_ylabel("")
                        ax.set_yticklabels([])
                    if lit is not None and index != lit:
                        ax.add_patch(
                            Rectangle(
                                (0, 0), 1, 1, transform=ax.transAxes, color=BACKGROUND, alpha=0.65
                            )
                        )
                    last = ax
                self._ribbon(figure, tuple(e["t0"] for e in examples))
                assert last is not None  # noqa: S101
                return last

            return draw

        def starts(voice: float) -> list[float]:
            at, out = 0.4 + voice + LEAD_S, []
            for audio in sounds:
                out.append(at)
                at += len(audio) / AUDIO_RATE + BETWEEN_CLIPS_S
            return out

        def tracks(voice: float) -> list[tuple[float, Audio]]:
            return list(zip(starts(voice), sounds, strict=True))

        def stages(voice: float) -> list[tuple[float, Any]]:
            return [(0.0, picture(None)), *[(t, picture(i)) for i, t in enumerate(starts(voice))]]

        if item.get(
            "silent"
        ):  # already heard in the beat before; the picture stays, the sound does not
            return self.build(item["id"], item["title"], "", picture(None))
        label = f"{len(examples)} more like it" if len(examples) > 1 else "one more like it"
        return self.build(
            item["id"],
            item["title"],
            label,
            picture(None),
            tracks=tracks,
            stages=stages,
        )

    def _scene(self, item: dict[str, Any]) -> float:
        clip = item["clip"]
        audio = self._band_audio(clip, CLIP_VIEW_PAD_S)

        def draw(figure: Figure) -> Axes:
            ax = figure.add_axes((0.06, 0.17, 0.9, 0.68))
            self._picture(ax, {**clip, "f_lo": 10.0, "f_hi": self.top}, low=200.0)
            rate = item["facts"].get("clicks_each_second")
            if rate:
                ax.text(
                    0.97,
                    0.9,
                    f"about {rate} clicks every second",
                    transform=ax.transAxes,
                    ha="right",
                    fontsize=30,
                    weight="bold",
                    color="white",
                    bbox={"facecolor": "black", "alpha": 0.5, "pad": 8},
                )
            self._ribbon(figure, (clip["t0"],))
            return ax

        return self.build(
            item["id"], item["title"], "", draw, voice_at=0.4,
            tracks=lambda voice: [(0.4 + voice + LEAD_S, audio)],
            wipe=lambda placed, voice: (0.4 + voice + LEAD_S, len(audio) / AUDIO_RATE),
        )  # fmt: skip

    def _compare(self, item: dict[str, Any]) -> float:
        before, after = item["clips"]
        first, second = self._band_audio(before), self._band_audio(after)

        def picture(lit: str | None) -> Any:
            def draw(figure: Figure) -> Axes:
                ax1 = figure.add_axes((0.06, 0.17, 0.44, 0.68))
                ax2 = figure.add_axes((0.52, 0.17, 0.44, 0.68))
                for ax, clip, label in ((ax1, before, "BEFORE"), (ax2, after, "AFTER")):
                    self._picture(ax, {**clip, "f_lo": 10.0, "f_hi": self.top}, low=30.0)
                    ax.set_yscale("log")
                    on = lit in (None, label)
                    ax.text(
                        0.03,
                        0.93,
                        label,
                        transform=ax.transAxes,
                        fontsize=34 if lit == label else 28,
                        weight="bold",
                        color="white" if on else "#5c6b7d",
                        bbox={"facecolor": "black", "alpha": 0.55, "pad": 6},
                    )
                    if lit and not on:
                        ax.add_patch(
                            Rectangle(
                                (0, 0), 1, 1, transform=ax.transAxes, color=BACKGROUND, alpha=0.6
                            )
                        )
                ax2.set_ylabel("")
                self._ribbon(figure, (before["t0"], after["t0"]))
                return ax2

            return draw

        def tracks(voice: float) -> list[tuple[float, Audio]]:
            at = 0.4 + voice + LEAD_S
            return [(at, first), (at + len(first) / AUDIO_RATE + BETWEEN_CLIPS_S, second)]

        def stages(voice: float) -> list[tuple[float, Any]]:
            at = 0.4 + voice + LEAD_S
            later = at + len(first) / AUDIO_RATE + BETWEEN_CLIPS_S
            return [(0.0, picture(None)), (at, picture("BEFORE")), (later, picture("AFTER"))]

        return self.build(
            item["id"], item["title"], "", picture(None), tracks=tracks, stages=stages
        )

    def _dots(self, item: dict[str, Any]) -> float:
        points = item["dots"]
        count = item.get("dot_count", len(points))
        clip = item["clip"]

        def draw(figure: Figure) -> Axes:
            ax = figure.add_axes((0.06, 0.17, 0.9, 0.68))
            self._map(ax)
            ax.scatter(
                [t / 3600 for t, _ in points],
                [hz for _, hz in points],
                s=34,
                color="#ffe066",
                zorder=5,
                edgecolors="black",
                linewidths=0.5,
            )
            ax.text(
                0.97,
                0.9,
                f"{count:,} alike",
                transform=ax.transAxes,
                ha="right",
                fontsize=44,
                weight="bold",
                color="white",
                bbox={"facecolor": "black", "alpha": 0.55, "pad": 8},
            )
            self._ribbon(figure, tuple(t for t, _ in points[:60]))
            return ax

        return self.build(
            item["id"],
            item["title"],
            "each dot is a sound alike in pitch and length",
            draw,
            tracks=lambda voice: [(0.4 + voice + LEAD_S, self._clip_audio(clip))],
        )

    def _game(self, item: dict[str, Any]) -> float:
        first, second = item["examples"][0], item["examples"][-1]
        a_audio, b_audio = self._clip_audio(first), self._clip_audio(second)

        def envelope(audio: Audio) -> np.ndarray:
            bins = max(1, len(audio) // GAME_ENVELOPE_BINS)
            level = np.abs(audio[: bins * GAME_ENVELOPE_BINS]).reshape(-1, bins).max(1)
            return level / max(float(level.max()), 1e-9)

        shapes = {"A": envelope(a_audio), "B": envelope(b_audio)}

        def card(lit: str | None, question: bool) -> Any:
            def draw(figure: Figure) -> None:
                for letter, x, colour in (("A", 0.27, "#ffcf6b"), ("B", 0.73, "#7be495")):
                    on = lit in (None, letter)
                    ax = figure.add_axes((x - 0.2, 0.14, 0.4, 0.2))
                    shape = shapes[letter]
                    ax.fill_between(np.arange(len(shape)), -shape, shape, color=colour, lw=0,
                                    alpha=0.9 if lit == letter else 0.3)  # fmt: skip
                    ax.set_axis_off()
                    figure.text(
                        x,
                        0.56,
                        letter,
                        fontsize=200 if lit == letter else 150,
                        ha="center",
                        va="center",
                        weight="bold",
                        color=colour,
                        alpha=1.0 if on else 0.25,
                    )
                if question:
                    figure.text(0.5, 0.8, "Same sound?", fontsize=52, ha="center", weight="bold")

            return draw

        def tracks(voice: float) -> list[tuple[float, Audio]]:
            at = 0.4 + voice + LEAD_S
            return [(at, a_audio), (at + len(a_audio) / AUDIO_RATE + 1.0, b_audio)]

        def stages(voice: float) -> list[tuple[float, Any]]:
            at = 0.4 + voice + LEAD_S
            b_at = at + len(a_audio) / AUDIO_RATE + 1.0
            return [
                (0.0, card(None, True)),
                (at, card("A", False)),
                (b_at, card("B", False)),
                (b_at + len(b_audio) / AUDIO_RATE, card(None, True)),
            ]

        return self.build(
            item["id"],
            item["title"],
            "",
            card(None, True),
            tracks=tracks,
            after=GAME_THINK_S,
            stages=stages,
        )

    def _game_answer(self, item: dict[str, Any]) -> float:
        return self._examples({**item, "examples": [item["examples"][0], item["examples"][-1]]})

    def _rise(self, item: dict[str, Any]) -> float:
        clip = item["clip"]
        start, end = item["window"]
        audio = self._band_audio(clip, CLIP_VIEW_PAD_S)

        def curve(figure: Figure) -> Axes:
            """The minutes around the passage, drawn like the map: the low band brightens as
            it comes and fades as it goes. A level line alone did not show what changed."""
            ax = figure.add_axes((0.06, 0.17, 0.9, 0.68))
            keep = (self.map_times * 3600 >= start - 900) & (self.map_times * 3600 <= end + 900)
            minutes = (self.map_times[keep] * 3600 - start) / 60
            ax.pcolormesh(minutes, self.map_freqs, self.map_db[:, keep], shading="auto", cmap="magma", vmin=-3, vmax=14, rasterized=True)  # fmt: skip
            ax.set_yscale("log")
            ax.set_ylim(10, self.top)
            for edge in (0.0, (end - start) / 60):
                ax.axvline(edge, color="white", lw=1.5, ls="--", alpha=0.8)
            ax.axhspan(clip["f_lo"], clip["f_hi"], xmin=0, xmax=1, color="white", alpha=0.06)
            ax.axvline((clip["t0"] - start) / 60, color=ACCENT, lw=2.5)
            ax.set_xlabel("minutes")
            ax.set_ylabel("pitch (Hz)")
            self._ribbon(figure, (start,), (start, end))
            return ax

        def heard(figure: Figure) -> Axes:
            ax = figure.add_axes((0.06, 0.17, 0.9, 0.68))
            self._picture(ax, {**clip, "f_lo": 10.0, "f_hi": self.top}, low=20.0)
            ax.set_yscale("log")
            self._ribbon(figure, (clip["t0"],), (start, end))
            return ax

        def stages(voice: float) -> list[tuple[float, Any]]:
            return [(0.0, curve), (0.4 + voice + LEAD_S, heard)]

        return self.build(
            item["id"], item["title"], "", curve, stages=stages,
            tracks=lambda voice: [(0.4 + voice + LEAD_S, audio)],
            wipe=lambda placed, voice: (0.4 + voice + LEAD_S, len(audio) / AUDIO_RATE),
        )  # fmt: skip

    def _map_beat(self, item: dict[str, Any]) -> float:
        def draw(figure: Figure) -> Axes:
            ax = figure.add_axes((0.06, 0.17, 0.9, 0.68))
            self._map(ax)
            self._ribbon(figure)
            return ax

        return self.build(item["id"], self.inp.title, "the whole recording in one picture", draw)

    def _close(self, item: dict[str, Any]) -> float:
        # The opening clip has been heard twice by now; a third time reads as padding.
        return self.build(item["id"], "Where we started", "", self._clip_figure(item["clip"]))

    def _cta(self, item: dict[str, Any]) -> float:
        counts = self.plan["counts"]
        url = self.inp.page_url or "link in the description"

        def draw(figure: Figure) -> None:
            figure.text(
                0.5,
                0.66,
                f"{counts['clear'] + counts['short_bursts']:,} sounds",
                fontsize=92,
                ha="center",
                weight="bold",
            )
            figure.text(
                0.5,
                0.5,
                "Listen to every one. Mark what you think it is.",
                fontsize=40,
                ha="center",
            )
            figure.text(0.5, 0.34, url, fontsize=38, ha="center", color="#8fd3ff")

        return self.build(item["id"], "", "", draw, after=8.0)

    def render(self) -> tuple[list[Path], float, list[tuple[str, float]]]:
        handlers = {
            "hook": self._hook, "map": self._map_beat, "listen": self._listen,
            "reveal": self._reveal, "examples": self._examples, "scene": self._scene,
            "compare": self._compare, "dots": self._dots, "game": self._game,
            "game_answer": self._game_answer, "rise": self._rise, "close": self._close, "cta": self._cta,
        }  # fmt: skip
        elapsed = 0.0
        starts: dict[str, float] = {}
        paths: list[Path] = []
        for item in self.plan["segments"]:
            starts[item["id"]] = elapsed
            elapsed += handlers[item["kind"]](item)
            paths.append(self.frames_dir / f"{item['id']}.mp4")
        chapters = [(c["title"], starts[c["segment"]]) for c in self.plan["chapters"]]
        return paths, elapsed, chapters

    def thumbnail(self, path: Path) -> None:
        hook = next(s for s in self.plan["segments"] if s["kind"] == "hook")
        figure = plt.figure(figsize=(12.8, 7.2), dpi=100)
        ax = figure.add_axes((0.0, 0.0, 1.0, 1.0))
        self._picture(ax, hook["clip"])
        ax.axis("off")
        figure.text(
            0.05,
            0.8,
            "What made this sound?",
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
    plan = studio.plan
    counts = plan["counts"]
    total = counts["clear"] + counts["short_bursts"]
    url = studio.inp.page_url or "(link to come)"
    lines = [f"{_timestamp(start)} {title}" for title, start in chapters]
    description = (
        f"{total:,} sounds picked out automatically from {_hours(plan['total_s']).lower()} of a hydrophone recording.\n\n"
        f"Listen to every sound and mark what you think it is: {url}\n\n"
        + "\n".join(lines)
        + "\n\nSources are named only where a detector has measured evidence. Most sounds are still unidentified."
    )
    path.write_text(
        json.dumps(
            {
                "title": f"What made this sound? {_hours(plan['total_s'])} under water, {total:,} sounds",
                "description": description,
                "chapters": lines,
            },
            indent=1,
        )
    )


def _loudness(path: Path, filter_arguments: str = "") -> dict[str, str]:
    audio_filter = f"loudnorm=I={TARGET_LUFS}:TP=-1.5:LRA=11:print_format=json{filter_arguments}"
    result = subprocess.run(
        ["ffmpeg", "-nostats", "-hide_banner", "-i", str(path), "-af", audio_filter, "-f", "null", "-"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    text = result.stderr
    measured: dict[str, str] = json.loads(text[text.rindex("{") : text.rindex("}") + 1])
    return measured


def _finish(paths: list[Path], directory: Path, output: Path) -> None:
    """Join the segments, normalise loudness, then correct any remaining offset with plain gain."""
    listing = directory / "all.txt"
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in paths))
    raw = directory / "raw.mp4"
    _ffmpeg("-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(raw))
    m = _loudness(raw)
    second = (
        f"loudnorm=I={TARGET_LUFS}:TP=-1.5:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
        f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true"
    )
    normalised = directory / "normalised.mp4"
    _ffmpeg(
        "-i",
        str(raw),
        "-c:v",
        "copy",
        "-af",
        second,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        str(AUDIO_RATE),
        str(normalised),
    )
    gap = TARGET_LUFS - float(_loudness(normalised)["input_i"])
    correction = f"volume={gap:.2f}dB,alimiter=limit=0.89:level=false"
    _ffmpeg(
        "-i",
        str(normalised),
        "-c:v",
        "copy",
        "-af",
        correction,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        str(AUDIO_RATE),
        str(output),
    )


def _streams(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,duration:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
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
    version = "11"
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
