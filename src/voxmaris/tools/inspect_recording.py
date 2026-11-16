"""Decide whether a recording can be analysed, without trusting anything it claims."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from voxmaris.contracts import Finding, SourceRef, Verdict
from voxmaris.errors import PermanentError
from voxmaris.limits import Limits
from voxmaris.runner import Tool, ToolContext, ToolResult

LOSSLESS_FORMATS = frozenset({"WAV", "WAVEX", "RF64", "W64", "FLAC", "AIFF", "CAF"})
LOSSY_FORMATS = frozenset({"MP3", "OGG"})
_DECODE_ERRORS = (sf.LibsndfileError, RuntimeError, ValueError, TypeError, EOFError)
_CLIP_LEVEL = 0.999
_MIN_RAIL_PEAK = 0.01
_PARTIAL_SILENCE_MIN = 0.05
_MAX_BLOCK_FRAMES = 1 << 20


class InspectInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: SourceRef


class InspectReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    verdict: Verdict
    findings: tuple[Finding, ...]
    format: str = ""
    subtype: str = ""
    sample_rate: int = 0
    channels: int = 0
    frames: int = 0
    duration_s: float = 0.0
    rms_dbfs: float | None = None
    peak: float | None = None
    clipped_fraction: float | None = None
    silent_block_fraction: float | None = None


class _Stats(TypedDict, total=False):
    rms_dbfs: float | None
    peak: float
    clipped_fraction: float
    silent_block_fraction: float


def _verdict(findings: list[Finding]) -> Verdict:
    severities = {finding.severity for finding in findings}
    if "reject" in severities:
        return Verdict.REJECTED
    return Verdict.DIFFICULT if "difficult" in severities else Verdict.ANALYSABLE


def _header_findings(info: sf._SoundFileInfo, limits: Limits) -> list[Finding]:
    duration = info.frames / info.samplerate if info.samplerate > 0 else 0.0
    rejects = [
        (
            info.format not in LOSSLESS_FORMATS | LOSSY_FORMATS,
            "unsupported_format",
            f"format {info.format} is not accepted",
        ),
        (
            not limits.min_sample_rate <= info.samplerate <= limits.max_sample_rate,
            "bad_sample_rate",
            f"sample rate {info.samplerate} Hz is outside the accepted range",
        ),
        (
            not 1 <= info.channels <= limits.max_channels,
            "bad_channel_count",
            f"{info.channels} channels is outside the accepted range",
        ),
        (duration > limits.max_duration_s, "too_long", f"{duration:.0f} s exceeds the limit"),
        (duration < limits.min_duration_s, "too_short", f"{duration:.1f} s is below the minimum"),
    ]
    findings = [Finding(code=c, detail=d, severity="reject") for bad, c, d in rejects if bad]
    if info.format in LOSSY_FORMATS:
        findings.append(
            Finding(
                code="lossy_format", detail=f"{info.format} discards detail", severity="difficult"
            )
        )
    if limits.min_sample_rate <= info.samplerate < limits.low_sample_rate:
        findings.append(
            Finding(
                code="low_sample_rate",
                detail=f"{info.samplerate} Hz limits the pitch range available",
                severity="difficult",
            )
        )
    if info.channels > 1:
        findings.append(
            Finding(
                code="multi_channel", detail="only the first channel is analysed", severity="info"
            )
        )
    return findings


def _sample_blocks(
    path: Path, info: sf._SoundFileInfo, limits: Limits
) -> tuple[list[NDArray[np.float64]], int]:
    """Read evenly spaced blocks, bounded in memory. Returns the blocks and failed-read count."""
    block_frames = min(info.samplerate, _MAX_BLOCK_FRAMES, info.frames)
    last_start = info.frames - block_frames
    starts = np.unique(np.linspace(0, last_start, limits.inspect_blocks, dtype=np.int64))
    blocks: list[NDArray[np.float64]] = []
    failed = 0
    with sf.SoundFile(path) as handle:
        for start in starts:
            try:
                handle.seek(int(start))
                block = handle.read(block_frames, dtype="float64", always_2d=True)
            except _DECODE_ERRORS:
                failed += 1
                continue
            if block.shape[0] < block_frames:
                failed += 1
            if block.size:
                blocks.append(block)
    return blocks, failed


def _clipped_fraction(values: NDArray[np.float64], peak: float) -> float:
    """Share of samples on the rail, including rails below full scale after a gain change.

    A clipped signal piles up on exactly one value. Faint files are excluded from the
    below-full-scale rule because a few quantisation steps also repeat the peak value.
    """
    if not values.size:
        return 0.0
    rail = min(_CLIP_LEVEL, peak) if peak >= _MIN_RAIL_PEAK else _CLIP_LEVEL
    return float(np.mean(values >= rail))


def _signal_stats(blocks: list[NDArray[np.float64]], values: NDArray[np.float64]) -> _Stats:
    """Level, peak, clipping and silence, measured over the finite samples (as magnitudes)."""
    peak = float(values.max()) if values.size else 0.0
    power = float(np.mean(values**2)) if values.size else 0.0
    return {
        "rms_dbfs": 10 * np.log10(power) if power > 0 else None,
        "peak": peak,
        "clipped_fraction": _clipped_fraction(values, peak),
        "silent_block_fraction": sum(1 for b in blocks if not np.nan_to_num(b).any()) / len(blocks),
    }


def _level_findings(stats: _Stats, limits: Limits) -> list[Finding]:
    """What the measured level says about the recording, silence first."""
    if stats["peak"] == 0.0:
        return [Finding(code="all_silent", detail="every sample is zero", severity="reject")]
    findings: list[Finding] = []
    silent = stats["silent_block_fraction"]
    if silent >= _PARTIAL_SILENCE_MIN:
        findings.append(
            Finding(
                code="partial_silence",
                detail=f"{silent:.0%} of sampled blocks are digital silence",
                severity="difficult",
            )
        )
    clipped = stats["clipped_fraction"]
    if clipped > limits.heavy_clip_fraction:
        findings.append(
            Finding(
                code="heavy_clipping", detail=f"{clipped:.1%} of samples clip", severity="difficult"
            )
        )
    rms_dbfs = stats["rms_dbfs"]
    if rms_dbfs is not None and rms_dbfs < limits.quiet_rms_dbfs:
        findings.append(
            Finding(
                code="very_quiet", detail="level is near the recorder's floor", severity="difficult"
            )
        )
    return findings


def _content_findings(
    blocks: list[NDArray[np.float64]], failed: int, limits: Limits
) -> tuple[list[Finding], _Stats]:
    findings: list[Finding] = []
    if failed:
        findings.append(
            Finding(
                code="truncated",
                detail=f"{failed} sampled positions could not be read in full",
                severity="difficult",
            )
        )
    if not blocks:
        unreadable = Finding(
            code="unreadable", detail="no audio could be decoded", severity="reject"
        )
        return [*findings, unreadable], {}
    samples = np.concatenate(blocks, axis=0)
    finite = np.isfinite(samples)
    if not finite.all():
        findings.append(
            Finding(
                code="non_finite_samples", detail="contains NaN or infinity", severity="difficult"
            )
        )
    stats = _signal_stats(blocks, np.abs(samples[finite]))
    return [*findings, *_level_findings(stats, limits)], stats


def inspect_file(path: Path, limits: Limits) -> InspectReport:
    """Header first, so a hostile header is refused before any audio is decoded."""
    try:
        info = sf.info(path)
    except _DECODE_ERRORS:
        finding = Finding(code="unreadable", detail="not a readable audio file", severity="reject")
        return InspectReport(verdict=Verdict.REJECTED, findings=(finding,))
    findings = _header_findings(info, limits)
    header = {
        "format": info.format,
        "subtype": info.subtype or "",
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "frames": info.frames,
        "duration_s": info.frames / info.samplerate if info.samplerate > 0 else 0.0,
    }
    if _verdict(findings) is Verdict.REJECTED:
        return InspectReport(verdict=Verdict.REJECTED, findings=tuple(findings), **header)
    try:
        blocks, failed = _sample_blocks(path, info, limits)
    except _DECODE_ERRORS:
        blocks, failed = [], 1
    content, stats = _content_findings(blocks, failed, limits)
    findings += content
    return InspectReport(verdict=_verdict(findings), findings=tuple(findings), **header, **stats)


class InspectRecording(Tool[InspectInput, InspectReport]):
    name = "inspect_recording"
    version = "1"
    input_model = InspectInput
    output_model = InspectReport
    timeout_s = 120.0

    def run(self, inp: InspectInput, ctx: ToolContext) -> ToolResult[InspectReport]:
        path = Path(inp.source.path)
        if not path.is_file():
            raise PermanentError("source file is missing")
        return ToolResult(inspect_file(path, ctx.limits))
