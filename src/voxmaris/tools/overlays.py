"""On-screen graphics for the teaser's map: the site card and the lines it carries. Pure drawing;
nothing here touches a model or the network.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from voxmaris import brand

TEXT = brand.rgb(brand.DARK["ink"])
ACCENT = brand.rgb(brand.DARK["accent"])
PANEL = brand.rgb(brand.DARK["bg"])


@lru_cache(maxsize=8)
def _font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    weight = "bold" if bold else "normal"
    return ImageFont.truetype(
        font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight=weight)),
        size,
    )


def coordinates(lat: float, lon: float) -> str:
    """Degrees with hemisphere letters, for example 36.71° N   122.19° W."""
    ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
    return f"{abs(lat):.2f}° {ns}   {abs(lon):.2f}° {ew}"


def _panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], alpha: int) -> None:
    draw.rounded_rectangle(box, radius=18, fill=(*PANEL, alpha))


def site_lines(meta: dict[str, Any]) -> list[str]:
    """What the site card says: where exactly, how deep, and when. "about" when the position was
    given as approximate."""
    lines = []
    if "lat" in meta and "lon" in meta:
        about = "about " if str(meta.get("position", "")).startswith("approx") else ""
        lines.append(about + coordinates(float(meta["lat"]), float(meta["lon"])))
    if "depth_m" in meta:
        lines.append(f"{float(meta['depth_m']):,.0f} m deep")
    if meta.get("date"):
        lines.append(str(meta["date"]))
    return lines


def site_card(
    frame: Image.Image, meta: dict[str, Any], visible: float, origin: tuple[int, int], size: int
) -> Image.Image:
    """Coordinates, depth and date on the map, so the narrator need not read them out. The first
    line is the largest; `origin` is the card's top left, `size` the first line's font size."""
    lines = site_lines(meta)
    if not lines or visible <= 0:
        return frame
    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    alpha = int(255 * min(visible, 1.0))
    fonts = [_font(size, True)] + [_font(round(size * 0.8), False)] * (len(lines) - 1)
    pad, gap = round(size * 0.6), round(size * 0.35)
    widest = max(draw.textlength(line, font=font) for line, font in zip(lines, fonts, strict=True))
    tall = sum(round(f.size * 1.2) for f in fonts) + gap * (len(lines) - 1)
    x, y = origin
    _panel(draw, (x, y, int(x + widest + 2 * pad), y + tall + 2 * pad), int(170 * visible))
    y += pad
    for index, (line, font) in enumerate(zip(lines, fonts, strict=True)):
        colour = ACCENT if index == 0 else TEXT
        draw.text((x + pad, y), line, font=font, fill=(*colour, alpha))
        y += round(font.size * 1.2) + gap
    return Image.alpha_composite(frame.convert("RGBA"), layer)
