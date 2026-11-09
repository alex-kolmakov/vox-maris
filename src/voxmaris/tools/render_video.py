"""Compose the video: spectrograms, captions, narration, sound clips, and final checks."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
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
LEAD_S = 1.2
AMBIENCE_VIEW_S = 26.0
LOW_SOUND_HZ = 250.0
LOW_RATE = 1000
SPEED_UP = 8
TARGET_LUFS = -16.0
LUFS_TOLERANCE = 1.5
DURATION_TOLERANCE_S = 1.0
VIDEO_NAME = "video.mp4"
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


def _caption_parts(text: str, limit: int = 150) -> list[str]:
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


@dataclass
class Clip:
    picture: list[tuple[Any, Any, Any]]
    boxes: list[tuple[float, float, float, float, float]]
    audio: list[Audio]
    rate: int
    length: float
    low: float
    high: float
    speed: int


class Studio:
    def __init__(self, inp: RenderInput, artifacts: Path) -> None:
        self.inp = inp
        self.artifacts = artifacts
        self.frames_dir = artifacts / "video"
        self.frames_dir.mkdir(exist_ok=True)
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

    def draw_map(
        self, ax: Axes, highlight: int | None = None, marks: tuple[float, ...] = ()
    ) -> None:
        ax.pcolormesh(
            self.map_times, self.map_freqs, self.map_db, shading="auto", cmap="magma",
            vmin=-3, vmax=12, rasterized=True,
        )  # fmt: skip
        ax.set_yscale("log")
        ax.set_ylim(10, self.top)
        ax.set_ylabel("Hz")
        ax.set_xlabel("hours from start")
        for section in self.sections:
            a, b = section["start_s"] / 3600, section["end_s"] / 3600
            colour = COLOURS[(section["number"] - 1) % len(COLOURS)]
            on = highlight in (None, section["number"])
            ax.axvline(a, color="white", lw=1, alpha=0.6)
            if not on:
                ax.axvspan(a, b, color=BACKGROUND, alpha=0.6, lw=0)
            ax.text(
                (a + b) / 2, self.top * 0.8, str(section["number"]), color=colour, ha="center",
                va="top", fontsize=20 if on else 14, weight="bold",
            )  # fmt: skip
            if highlight == section["number"]:
                ax.axvspan(a, b, fill=False, ec=colour, lw=3)
        for mark in marks:
            ax.axvline(mark / 3600, color=ACCENT, lw=2.5)

    def clip_of(self, examples: list[dict[str, float]]) -> Clip:
        is_low = max(e["f_hi"] for e in examples) < LOW_SOUND_HZ
        speed = SPEED_UP if is_low else 1
        rate = LOW_RATE if is_low else self.rate
        low = max(5.0, min(e["f_lo"] for e in examples) / 1.5)
        high = min(
            500.0 if is_low else self.top, max(max(e["f_hi"] for e in examples) * 1.5, low * 3)
        )
        window = 512 if is_low else _window(rate, 0.043 if high < 1500 else 0.0107)
        picture, boxes, audio = [], [], []
        offset = 0.0
        for example in examples:
            start = max(0.0, example["t0"] - 1.0 * speed)
            end = min(self.total, example["t1"] + 0.4 * speed)
            x = self.read(start, end - start)
            y = signal.resample_poly(x, LOW_RATE, self.rate) if is_low else x
            f, t, power = signal.spectrogram(y, rate, nperseg=window, noverlap=int(window * 0.9))
            keep = (f >= low) & (f <= high)
            db = 10 * np.log10(power[keep] + 1e-20)
            picture.append((t + offset, f[keep], db - np.percentile(db, 30)))
            boxes.append(
                (
                    offset + example["t0"] - start,
                    example["t1"] - example["t0"],
                    example["f_lo"],
                    example["f_hi"],
                    example["t0"],
                )
            )
            audio.append(y)
            offset += end - start + 0.9 * speed
        return Clip(picture, boxes, audio, rate, offset - 0.9 * speed, low, high, speed)

    def clip_audio(self, clip: Clip, narration_s: float) -> Audio:
        band = signal.butter(
            4, [max(clip.low, 3.0), min(clip.high, clip.rate / 2 * 0.95)], "bandpass",
            fs=clip.rate, output="sos",
        )  # fmt: skip
        parts: list[Audio] = []
        for index, y in enumerate(clip.audio):
            parts.append(
                _fade(_level(_to_rate(signal.sosfiltfilt(band, y), clip.rate, clip.speed)), 0.03)
            )
            if index < len(clip.audio) - 1:
                parts.append(np.zeros(int(0.9 * AUDIO_RATE)))
        joined = np.concatenate(parts)
        start = int((narration_s + LEAD_S) * AUDIO_RATE)
        out = np.zeros(start + len(joined) + int(0.8 * AUDIO_RATE))
        out[start : start + len(joined)] = joined
        return out

    def ambience_audio(self, t0: float, narration_s: float) -> Audio:
        x = self.read(t0, max(AMBIENCE_VIEW_S, narration_s + 9))
        high_pass = signal.butter(2, 10, "hp", fs=self.rate, output="sos")
        z = _level(_to_rate(signal.sosfiltfilt(high_pass, x), self.rate))
        envelope = np.ones(len(z))
        duck = min(int(narration_s * AUDIO_RATE), len(z))
        envelope[:duck] = 0.22
        rise = min(AUDIO_RATE, len(z) - duck)
        if rise > 0:
            envelope[duck : duck + rise] = np.linspace(0.22, 1, rise)
        return _fade(z * envelope, 0.5)

    def _caption_figure(self, title: str, tags: str, caption: str) -> Figure:
        figure = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100)
        figure.text(0.04, 0.945, title, fontsize=32, weight="bold")
        figure.text(0.04, 0.905, tags, fontsize=17, color="#8fd3ff")
        figure.text(
            0.5, 0.045, caption, fontsize=23, ha="center", va="center", wrap=True,
            bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none", "pad": 10},
        )  # fmt: skip
        return figure

    def build(
        self, sid: str, title: str, tags: str, draw: Any, audio: Any = None,
        playhead: Any = None, after: float = 3.0,
    ) -> float:  # fmt: skip
        segment = self.inp.narration.segments[sid]
        voice, voice_rate = sf.read(self.artifacts / segment.file, dtype="float64")
        speech = _to_rate(voice, int(voice_rate))
        narration_s = len(speech) / AUDIO_RATE + 0.3
        total = narration_s + after
        mix = np.zeros(int(total * AUDIO_RATE))
        if audio is not None:
            sound = audio(narration_s)
            total = max(total, len(sound) / AUDIO_RATE + 0.3)
            mix = np.zeros(int(total * AUDIO_RATE))
            mix[: len(sound)] += sound
        start = int(0.3 * AUDIO_RATE)
        mix[start : start + len(speech)] += speech * 0.9
        parts = _caption_parts(self.script[sid])
        images, box = [], None
        for index, caption in enumerate(parts):
            figure = self._caption_figure(title, tags, caption)
            axes = draw(figure)
            path = self.frames_dir / f"{sid}_{index}.png"
            figure.savefig(path, dpi=100)
            images.append(path)
            box = axes.get_position() if axes is not None else None
            plt.close(figure)
        lengths = np.array([len(c) for c in parts], float)
        durations = np.diff(np.r_[0.0, np.cumsum(lengths) / lengths.sum() * narration_s])
        durations[-1] += total - narration_s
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
        graph: list[str] = ["-vf", "fps=30,format=yuv420p"]
        if playhead is not None and box is not None:
            delay, sweep = playhead(narration_s)
            x0, x1 = box.x0 * WIDTH, box.x1 * WIDTH
            y0 = (1 - box.y1) * HEIGHT
            inputs += [
                "-f",
                "lavfi",
                "-i",
                f"color=c=0x4fd1ff:s=4x{int(box.height * HEIGHT)}:d={total}",
            ]
            overlay = f"x='{x0:.1f}+({x1 - x0:.1f})*min(max((t-{delay:.3f})/{max(sweep, 0.01):.3f}\\,0)\\,1)':y={y0:.1f}"
            graph = [
                "-filter_complex",
                f"[0:v]fps=30[b];[b][2:v]overlay={overlay}:eof_action=repeat,fps=30,format=yuv420p",
            ]
        _ffmpeg(
            *inputs, *graph, "-t", f"{total:.3f}", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_RATE), str(out),
        )  # fmt: skip
        return total

    def _intro(self) -> float:
        def draw(figure: Figure) -> Axes:
            ax = figure.add_axes((0.06, 0.16, 0.9, 0.70))
            self.draw_map(ax)
            return ax

        count = len(self.sections)
        return self.build(
            "intro",
            self.inp.title,
            f"{count} sections found automatically where the soundscape changes",
            draw,
        )

    def _ambience(self, item: dict[str, Any]) -> float:
        section = self.sections[item["section"] - 1]
        t0 = float(item["t0"])

        def draw(figure: Figure) -> Axes:
            top = figure.add_axes((0.06, 0.70, 0.9, 0.17))
            self.draw_map(top, highlight=section["number"], marks=(t0,))
            ax = figure.add_axes((0.06, 0.17, 0.9, 0.46))
            x = self.read(t0, AMBIENCE_VIEW_S)
            window = _window(self.rate, 0.085)
            f, t, power = signal.spectrogram(
                x, self.rate, nperseg=window, noverlap=int(window * 0.85)
            )
            keep = (f >= 10) & (f <= self.top)
            db = 10 * np.log10(power[keep] + 1e-20)
            ax.pcolormesh(
                t,
                f[keep],
                db,
                shading="auto",
                cmap="magma",
                vmin=np.percentile(db, 20),
                vmax=np.percentile(db, 99.7),
                rasterized=True,
            )
            ax.set_yscale("log")
            ax.set_ylim(10, self.top)
            ax.set_xlim(0, AMBIENCE_VIEW_S)
            ax.set_ylabel("Hz")
            ax.set_xlabel(f"seconds from {_elapsed(t0)} · raw, real speed")
            return ax

        title = f"Section {section['number']} · {_elapsed(section['start_s'])}–{_elapsed(section['end_s'])}"
        return self.build(
            item["id"], title, "typical stretch, unprocessed", draw,
            audio=lambda n: self.ambience_audio(t0, n),
            playhead=lambda _n: (0.0, AMBIENCE_VIEW_S),
        )  # fmt: skip

    def _closeup(self, item: dict[str, Any]) -> float:
        clip = self.clip_of(item["examples"])
        section = item["section"]

        def draw(figure: Figure) -> Axes:
            top = figure.add_axes((0.06, 0.70, 0.9, 0.17))
            self.draw_map(top, highlight=section, marks=tuple(e["t0"] for e in item["examples"]))
            ax = figure.add_axes((0.06, 0.17, 0.9, 0.46))
            vmax = max(float(np.percentile(d, 99.8)) for _, _, d in clip.picture)
            for t, f, db in clip.picture:
                ax.pcolormesh(
                    t, f, db, shading="auto", cmap="magma", vmin=0, vmax=vmax, rasterized=True
                )
            for x0, width, f_lo, f_hi, when in clip.boxes:
                ax.add_patch(
                    Rectangle(
                        (x0, max(f_lo, clip.low)),
                        width,
                        min(f_hi, clip.high) - max(f_lo, clip.low),
                        fill=False,
                        ec=ACCENT,
                        lw=2,
                    )
                )
                ax.text(
                    x0 + width / 2,
                    clip.high * 0.97,
                    _elapsed(when),
                    color="white",
                    ha="center",
                    va="top",
                    fontsize=13,
                    bbox={"facecolor": "black", "alpha": 0.6, "pad": 2},
                )
            ax.set_xlim(0, clip.length)
            ax.set_ylim(clip.low, clip.high)
            ax.set_ylabel("Hz")
            ax.set_xticks([])
            ax.set_xlabel(
                "similar examples, one after another"
                if len(clip.boxes) > 1
                else "isolated by filtering"
            )
            return ax

        count = len(item["examples"])
        name = {
            "sound": "Unidentified sound",
            "click": "Short burst",
            "humpback": "Humpback whale song (probable)",
            "shrimp": "Snapping shrimp (probable)",
            "vessel": "Passing vessel (possible)",
        }[item["label"]]
        title = f"{name} · {count} similar examples" if count > 1 else name
        first = item["examples"][0]
        pitch = float(np.sqrt(max(first["f_lo"], 5.0) * first["f_hi"]))
        speed_note = f"{SPEED_UP}x faster (very low)" if clip.speed > 1 else "real speed"
        similar = " · alike in pitch and length, not proven the same" if count > 1 else ""
        tags = f"{speed_note} · isolated by filtering · ~{pitch:.0f} Hz, {first['t1'] - first['t0']:.1f} s{similar}"
        return self.build(
            item["id"], title, tags, draw,
            audio=lambda n: self.clip_audio(clip, n),
            playhead=lambda n: (n + LEAD_S, clip.length / clip.speed),
        )  # fmt: skip

    def _summary(self) -> float:
        def draw(figure: Figure) -> None:
            y = 0.82
            for section in self.sections:
                y -= 0.095
                figure.text(
                    0.06,
                    y,
                    f"{section['number']}. {_elapsed(section['start_s'])}–{_elapsed(section['end_s'])}",
                    fontsize=20,
                    color=COLOURS[(section["number"] - 1) % len(COLOURS)],
                )
                picks = [
                    s
                    for s in self.plan["segments"]
                    if s.get("section") == section["number"] and s["kind"] == "closeup"
                ]
                text = " · ".join(
                    f"{ {'sound': 'sound', 'click': 'burst', 'humpback': 'humpback', 'shrimp': 'shrimp', 'vessel': 'vessel?'}[s['label']] } ~{np.sqrt(max(s['examples'][0]['f_lo'], 5.0) * s['examples'][0]['f_hi']):.0f} Hz"
                    for s in picks
                )
                figure.text(0.30, y, text, fontsize=16)

        return self.build(
            "outro",
            "What we found",
            "sections found by the computer · names shown only with evidence",
            draw,
        )

    def render(self) -> tuple[list[Path], float]:
        total = 0.0
        paths: list[Path] = []
        for item in self.plan["segments"]:
            kind = item["kind"]
            total += (
                self._intro() if kind == "map"
                else self._ambience(item) if kind == "ambience"
                else self._closeup(item) if kind == "closeup"
                else self._summary()
            )  # fmt: skip
            paths.append(self.frames_dir / f"{item['id']}.mp4")
        return paths, total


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
    listing = directory / "all.txt"
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in paths))
    raw = directory / "raw.mp4"
    _ffmpeg("-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(raw))
    m = _loudness(raw)
    second = (
        f"loudnorm=I={TARGET_LUFS}:TP=-1.5:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
        f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true"
    )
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
    version = "1"
    input_model = RenderInput
    output_model = VideoReport
    timeout_s = 7200.0

    def run(self, inp: RenderInput, ctx: ToolContext) -> ToolResult[VideoReport]:
        if shutil.which("ffmpeg") is None:
            raise PermanentError("ffmpeg is not installed")
        studio = Studio(inp, ctx.artifacts_dir)
        paths, expected = studio.render()
        output = ctx.artifacts_dir / VIDEO_NAME
        _finish(paths, studio.frames_dir, output)
        return ToolResult(check_video(output, expected, len(paths), VIDEO_NAME))
