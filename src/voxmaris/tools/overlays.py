"""On-screen graphics laid over the AI dive footage: the place card, the depth readout, and the
disclosure tag. Pure drawing on 1920 x 1080 frames; nothing here touches a model or the network.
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


def place_card(frame: Image.Image, meta: dict[str, Any], visible: float) -> Image.Image:
    """The place and its coordinates, bottom left. `visible` runs 0 to 1."""
    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    alpha = int(255 * visible)
    place = str(meta.get("place", ""))
    position = (
        coordinates(float(meta["lat"]), float(meta["lon"]))
        if "lat" in meta and "lon" in meta
        else ""
    )
    widest = max(
        draw.textlength(place, font=_font(40, True)),
        draw.textlength(position, font=_font(32, False)),
    )
    _panel(draw, (60, 860, int(90 + widest + 40), 1010 if position else 940), int(150 * visible))
    draw.text((90, 878), place, font=_font(40, True), fill=(*TEXT, alpha))
    if position:
        draw.text((90, 940), position, font=_font(32, False), fill=(*ACCENT, alpha))
    return Image.alpha_composite(frame.convert("RGBA"), layer)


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


def depth_readout(
    frame: Image.Image, now_m: float, depth_m: float, zones: list[tuple[float, str]], visible: float
) -> Image.Image:
    """A depth counter and a slim bar from the surface to the recorder, right side."""
    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    alpha = int(255 * visible)
    zone = next((name for bottom, name in zones if now_m < bottom), zones[-1][1]) if zones else ""
    _panel(draw, (1440, 300, 1860, 560), int(150 * visible))
    draw.text((1480, 320), "DEPTH", font=_font(26, True), fill=(*ACCENT, alpha))
    draw.text((1480, 360), f"{now_m:,.0f} m", font=_font(96, True), fill=(*TEXT, alpha))
    draw.text((1480, 490), zone[:1].upper() + zone[1:], font=_font(32, False), fill=(*TEXT, alpha))
    top, bottom, x = 140, 940, 1890  # surface at the top, the recorder at the bottom
    draw.line((x, top, x, bottom), fill=(*TEXT, int(90 * visible)), width=4)
    filled = top + (bottom - top) * min(max(now_m / max(depth_m, 1e-9), 0.0), 1.0)
    draw.line((x, top, x, filled), fill=(*ACCENT, alpha), width=6)
    draw.ellipse((x - 11, filled - 11, x + 11, filled + 11), fill=(*ACCENT, alpha))
    draw.text(
        (x - 150, bottom + 12), f"{depth_m:,.0f} m", font=_font(26, False), fill=(*TEXT, alpha)
    )
    return Image.alpha_composite(frame.convert("RGBA"), layer)


def disclosure_tag(frame: Image.Image, label: str) -> Image.Image:
    """The mark that says this footage is generated, top left, on every frame."""
    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    width = int(draw.textlength(label, font=_font(26, False))) + 40
    _panel(draw, (60, 40, 60 + width, 92), 120)
    draw.text((80, 50), label, font=_font(26, False), fill=(*TEXT, 220))
    return Image.alpha_composite(frame.convert("RGBA"), layer)


def prompt_still(prompt: str, size: tuple[int, int] = (1920, 1080)) -> Image.Image:
    """A dark placeholder frame with the dive prompt written on it, clear of the place card
    (bottom left) and the depth readout (right), so a reviewer can read what would be generated."""
    height = size[1]
    frame = Image.new("RGB", size, (6, 12, 24))
    draw = ImageDraw.Draw(frame)
    draw.text((90, 120), "Dive prompt (placeholder: no video generated)",
              font=_font(36, True), fill=ACCENT)  # fmt: skip
    font, line, y = _font(30, False), 40, 190
    words, current = prompt.split(), ""
    for word in words:
        trial = f"{current} {word}".strip()
        if draw.textlength(trial, font=font) > 1260 and current:
            draw.text((90, y), current, font=font, fill=TEXT)
            current, y = word, y + line
        else:
            current = trial
        if y > height - 340:  # never reach the place card
            current = current.rstrip() + " …"
            break
    draw.text((90, y), current, font=font, fill=TEXT)
    return frame
