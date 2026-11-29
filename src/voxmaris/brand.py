"""The look of Vox Maris, in one place: the logo and the colours, all from the magma spectrogram.

The logo is the V of *vox* drawn as a call on a spectrogram: a down-and-up sweep, the kind of
sound animals really make, standing out of faint ocean noise that is loudest at low pitch, in
the magma colours every spectrogram in the project uses. It is computed, not drawn: each cell's
brightness is how close it lies to the call, plus seeded noise, so the same code always gives
the same logo. The palette comes from the same colours: near-black purple, magenta, warm orange.

    python -m voxmaris.brand <folder>    writes logo.svg, logo-small.svg, PNGs and favicon.ico
"""

from __future__ import annotations

import math
import sys
from itertools import pairwise
from pathlib import Path

from PIL import Image, ImageDraw

MAGMA = (
    (0.0, "#000004"), (0.13, "#1c1044"), (0.25, "#4f127b"), (0.38, "#812581"), (0.5, "#b5367a"),
    (0.63, "#e55064"), (0.75, "#fb8761"), (0.88, "#fec287"), (1.0, "#fcfdbf"),
)  # fmt: skip

# The palette. Dark is the default look (pages and videos); light is for the page's light theme.
DARK = {
    "bg": "#0b0712", "bg2": "#110a1c", "surface": "#170f25", "surface2": "#21152f",
    "ink": "#f4eefb", "ink2": "#b4a5c8", "line": "#2f2143", "line2": "#47315f",
    "accent": "#f0628c", "accent_ink": "#1a0610", "warm": "#fb8761", "cream": "#fec287",
    "purple": "#812581", "magenta": "#b5367a", "ok": "#7be0a0", "bad": "#ff8a7a",
    "scope": "#07040c",
}  # fmt: skip
LIGHT = {
    "bg": "#f7f3fa", "bg2": "#eee6f4", "surface": "#fdfbfe", "surface2": "#efe7f5",
    "ink": "#1d1030", "ink2": "#5f4f75", "line": "#dacfe6", "line2": "#bba9cf",
    "accent": "#a8286f", "accent_ink": "#ffffff", "warm": "#9a4a12", "cream": "#9a4a12",
    "purple": "#6a1f78", "magenta": "#a8286f", "ok": "#17703f", "bad": "#b3261e",
    "scope": "#f1eaf6",
}  # fmt: skip

LOGO_BG = "#000004"
# The call: one V, a down-then-up sweep, as two cubic curves on a 100 x 100 spectrogram.
V_CALL = (((24, 22), (32, 52), (40, 76), (50, 78)), ((50, 78), (60, 76), (68, 52), (76, 22)))


def rgb(colour: str) -> tuple[int, int, int]:
    return int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16)


def hex_colour(colour: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*colour)


def magma(t: float) -> tuple[int, int, int]:
    """The magma colour at `t` from 0 (silence) to 1 (loudest)."""
    t = min(max(t, 0.0), 1.0)
    for (a, ca), (b, cb) in pairwise(MAGMA):
        if t <= b:
            u = (t - a) / (b - a)
            return tuple(round(x + (y - x) * u) for x, y in zip(rgb(ca), rgb(cb), strict=True))  # type: ignore[return-value]
    return rgb(MAGMA[-1][1])


def _call_points(per_curve: int = 200) -> list[tuple[float, float]]:
    points = []
    for p0, p1, p2, p3 in V_CALL:
        for k in range(per_curve):
            t = k / (per_curve - 1)
            u = 1 - t
            points.append(tuple(
                u**3 * a + 3 * u * u * t * b + 3 * u * t * t * c + t**3 * d
                for a, b, c, d in zip(p0, p1, p2, p3, strict=True)
            ))  # fmt: skip
    return points  # type: ignore[return-value]


def _random(seed: int) -> list[float]:
    """The page's own generator (a linear congruential one), so the logo matches it."""
    state, out = seed, []
    for _ in range(4096):
        state = (state * 1664525 + 1013904223) % 2**32
        out.append(state / 2**32)
    return out


def logo_cells(n: int = 22, width: float = 4.6, seed: int = 7) -> list[list[float]]:
    """Brightness of each cell, 0 to 1, row by row from the top (high pitch) down."""
    points = _call_points()
    noise = _random(seed)
    size = 100 / n
    cells = [[0.0] * n for _ in range(n)]
    k = 0
    for i in range(n):  # the page walks across time first, then down the pitch
        for j in range(n):
            x, y = (i + 0.5) * size, (j + 0.5) * size
            nearest = min((px - x) ** 2 + (py - y) ** 2 for px, py in points)
            value = math.exp(-nearest / width**2) + 0.12 * noise[k] + 0.05
            value += 0.16 * (y / 100) ** 4  # ocean noise is loudest at low pitch
            cells[j][i] = min(1.0, value)
            k += 1
    return cells


def logo_svg(n: int = 22, rounded: bool = True) -> str:
    """The logo as an SVG: a dark tile of magma cells with the V call standing out."""
    size, gap = 100 / n, 100 / n * 0.12
    radius = f' rx="{size * 0.18:.2f}"' if rounded else ""
    rects = "".join(
        f'<rect x="{c * size + gap / 2:.2f}" y="{r * size + gap / 2:.2f}" width="{size - gap:.2f}"'
        f' height="{size - gap:.2f}"{radius} fill="{hex_colour(magma(v))}"/>'
        for r, row in enumerate(logo_cells(n))
        for c, v in enumerate(row)
    )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" role="img" '
        f'aria-label="Vox Maris"><rect width="100" height="100" fill="{LOGO_BG}"/>{rects}</svg>'
    )


def logo_png(pixels: int, n: int = 22, corner: float = 0.22) -> Image.Image:
    """The logo as an image, with rounded corners like an app icon."""
    scale = 4  # drawn larger, then shrunk, for smooth edges
    big = pixels * scale
    image = Image.new("RGBA", (big, big), (*rgb(LOGO_BG), 255))
    draw = ImageDraw.Draw(image)
    size, gap = big / n, big / n * 0.12
    for r, row in enumerate(logo_cells(n)):
        for c, v in enumerate(row):
            box = (c * size + gap / 2, r * size + gap / 2, (c + 1) * size - gap / 2,
                   (r + 1) * size - gap / 2)  # fmt: skip
            draw.rounded_rectangle(box, radius=size * 0.18, fill=magma(v))
    mask = Image.new("L", (big, big), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, big - 1, big - 1), radius=big * corner, fill=255)
    image.putalpha(mask)
    return image.resize((pixels, pixels), Image.Resampling.LANCZOS)


def write_assets(folder: Path) -> list[Path]:
    """Every file the app and the videos use: the SVGs, PNG sizes and a favicon."""
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, n in (("logo.svg", 22), ("logo-small.svg", 12)):
        (folder / name).write_text(logo_svg(n) + "\n")
        written.append(folder / name)
    for pixels in (32, 180, 192, 512, 1024):
        path = folder / f"logo-{pixels}.png"
        logo_png(pixels, n=12 if pixels <= 32 else 22).save(path)
        written.append(path)
    icon = folder / "favicon.ico"
    logo_png(64, n=12).save(icon, sizes=[(16, 16), (32, 32), (48, 48), (64, 64)])
    written.append(icon)
    return written


if __name__ == "__main__":
    for path in write_assets(Path(sys.argv[1] if len(sys.argv) > 1 else "brand")):
        sys.stdout.write(f"{path}\n")
