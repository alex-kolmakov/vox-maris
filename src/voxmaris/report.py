"""Turn per-chunk results into ranked lists and a table Raven can open."""

from __future__ import annotations

from typing import Any

COLUMNS = [
    "Selection",
    "View",
    "Channel",
    "Begin Time (s)",
    "End Time (s)",
    "Low Freq (Hz)",
    "High Freq (Hz)",
    "List",
    "Rank",
    "Peak (dB)",
]


def rank_sounds(
    chunks: list[dict[str, Any]], limit: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Tonal and percussive stay separate: merging them lost ground on held-out reefs."""
    sounds = [row for chunk in chunks for row in chunk["sounds"]]
    clear = sorted((s for s in sounds if s["clear"]), key=lambda s: s["peak_db"], reverse=True)
    percussive = sorted(
        (row for chunk in chunks for row in chunk["percussive"]),
        key=lambda row: row["score"],
        reverse=True,
    )
    truncated = max(0, len(clear) + len(percussive) - limit)
    keep_clear = clear[:limit]
    keep_percussive = percussive[: max(0, limit - len(keep_clear))]
    return keep_clear, keep_percussive, truncated


def selection_table(
    clear: list[dict[str, Any]], percussive: list[dict[str, Any]], rate: int
) -> str:
    """Tab-separated, with frequencies clamped so Raven will not refuse the table."""
    lines = ["\t".join(COLUMNS)]
    nyquist = rate / 2
    entries = [("sound", clear), ("percussive", percussive)]
    number = 0
    for label, rows in entries:
        for rank, row in enumerate(rows, start=1):
            low = max(0.0, float(row["f_lo"]))
            high = min(nyquist, float(row["f_hi"]))
            if high <= low:
                continue
            number += 1
            values = [
                str(number),
                "Spectrogram 1",
                "1",
                f"{row['t0']:.3f}",
                f"{row['t1']:.3f}",
                f"{low:.1f}",
                f"{high:.1f}",
                label,
                str(rank),
                f"{row['peak_db']:.1f}",
            ]
            lines.append("\t".join(values))
    return "\n".join(lines) + "\n"
