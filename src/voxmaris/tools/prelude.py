"""The opening seconds for a recording with metadata: from space down to the place, then down
through the water to the hydrophone's depth.

Everything comes from the metadata and one pinned public-domain map (Natural Earth shaded
relief with water, checked by SHA-256), so the same recording always gives the same frames.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import font_manager
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from voxmaris import brand
from voxmaris.errors import PermanentError
from voxmaris.paths import maps_dir

MAP_URL = "https://naciscdn.org/naturalearth/50m/raster/NE1_50M_SR_W.zip"
MAP_SHA256 = (  # a public checksum, not a secret
    "9e85417223414bbed425aea5dca0f0b4c5661fc94d4f14494140a21a08dfa450"  # pragma: allowlist secret
)
MAP_MEMBER = "NE1_50M_SR_W/NE1_50M_SR_W.tif"
SPACE = (5, 8, 16)
WATER_TOP = np.array([40, 120, 170], float)
WATER_DEEP = np.array([4, 10, 24], float)
FINAL_VIEW_DEG = 6.0  # the closest view, about as wide as the map's detail allows
GLOBE_SHARE = 0.55  # of the prelude, when there is also a depth to show
ACCENT = (0, 229, 255)
TEXT = (232, 238, 245)

# The project's two looks, from the listening page's colours: water, land (dark to light relief),
# the space around the globe, the site marker, and the label's box and text.
THEMES: dict[str, dict[str, tuple[int, int, int]]] = {
    "magma": {  # the brand's: deep purple sea, muted mauve land, the logo's pink marker
        "water_lo": (18, 9, 32), "water_hi": (56, 26, 80),
        "land_lo": (50, 34, 64), "land_hi": (178, 152, 190),
        "space": brand.rgb(brand.DARK["bg"]), "accent": brand.rgb(brand.DARK["accent"]),
        "box": brand.rgb(brand.DARK["surface"]), "text": brand.rgb(brand.DARK["ink"]),
    },
    "dark": {
        "water_lo": (8, 26, 40), "water_hi": (22, 56, 76),
        "land_lo": (34, 52, 66), "land_hi": (120, 142, 154),
        "space": (6, 16, 26), "accent": (63, 216, 200),
        "box": (14, 28, 42), "text": (230, 239, 246),
    },
    "light": {
        "water_lo": (178, 202, 210), "water_hi": (222, 234, 238),
        "land_lo": (70, 96, 111), "land_hi": (150, 168, 176),
        "space": (237, 243, 244), "accent": (0, 107, 125),
        "box": (255, 255, 255), "text": (11, 33, 50),
    },
}  # fmt: skip

BAND_ROWS = 600  # the map is recoloured this many rows at a time...
BAND_PAD = 8  # ...with this many more above and below, so the softened coast has no seams

Image.MAX_IMAGE_PIXELS = None  # the pinned map is 10800 x 5400


def map_dir() -> Path:
    """Where the pinned map data lives: $VOXMARIS_MAP_DIR, else the data folder's maps."""
    return Path(os.environ.get("VOXMARIS_MAP_DIR") or maps_dir())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def world() -> NDArray[np.uint8]:
    """The pinned world map as an array, downloaded and checked once, then cached."""
    folder = map_dir()
    cached = folder / "NE1_50M_SR_W.npy"
    if cached.is_file():
        loaded: NDArray[np.uint8] = np.load(cached)
        return loaded
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "NE1_50M_SR_W.zip"
    if not archive.is_file():
        urllib.request.urlretrieve(MAP_URL, archive)
    if _sha256(archive) != MAP_SHA256:
        raise PermanentError(f"map archive {archive} does not match its pinned checksum")
    with zipfile.ZipFile(archive) as bundle, bundle.open(MAP_MEMBER) as member:
        image = np.asarray(Image.open(member).convert("RGB"))
    np.save(cached, image)
    return image


@lru_cache(maxsize=2)
def themed_world(theme: str) -> NDArray[np.uint8]:
    """The pinned map in one of the project's looks: its water and land recoloured from the
    theme's palette, keeping the map's own relief shading as light and dark. Worked out a band
    of rows at a time: the whole map at once in floating point takes gigabytes."""
    if theme not in THEMES:
        return world()
    colours = {k: np.array(v, np.float32) for k, v in THEMES[theme].items()}
    image = world()
    height = image.shape[0]
    sample = image[::7, ::7].mean(axis=2)  # the relief's spread, from every 7th pixel
    lo, hi = (float(v) for v in np.percentile(sample, [2, 98]))
    out = np.empty_like(image)
    pad = BAND_PAD
    for top in range(0, height, BAND_ROWS):
        start, stop = max(0, top - pad), min(height, top + BAND_ROWS + pad)
        band = image[start:stop].astype(np.float32)
        red, blue = band[..., 0], band[..., 2]
        # how much each pixel is water, soft at the coast so a close view has no jagged edge
        water = ndimage.gaussian_filter(np.clip((blue - red - 4.0) / 24.0, 0.0, 1.0), 1.2)
        shade = np.clip((band.mean(axis=2) - lo) / max(hi - lo, 1.0), 0.0, 1.0)[..., None]
        ocean = colours["water_lo"] + (colours["water_hi"] - colours["water_lo"]) * shade**1.5
        land = colours["land_lo"] + (colours["land_hi"] - colours["land_lo"]) * shade
        mixed = ocean * water[..., None] + land * (1.0 - water[..., None])
        keep = slice(top - start, top - start + min(BAND_ROWS, height - top))
        out[top : top + BAND_ROWS] = np.clip(mixed[keep], 0, 255).astype(np.uint8)
    return out


def globe(
    lat0: float,
    lon0: float,
    radius: float,
    size: tuple[int, int],
    image: NDArray[np.uint8],
    space: tuple[int, int, int] = SPACE,
) -> Image.Image:
    """An orthographic view of the map centred on (lat0, lon0); radius is the globe's in pixels."""
    width, height = size
    ys, xs = np.mgrid[0:height, 0:width].astype(float)
    x, y = (xs - width / 2) / radius, (height / 2 - ys) / radius
    rho = np.hypot(x, y)
    on = rho < 1.0
    c = np.arcsin(np.clip(rho, 0.0, 1.0))
    phi0, lam0 = np.radians(lat0), np.radians(lon0)
    safe = np.where(rho == 0, 1.0, rho)
    lat = np.arcsin(np.clip(np.cos(c) * np.sin(phi0) + y * np.sin(c) * np.cos(phi0) / safe, -1, 1))
    lon = lam0 + np.arctan2(
        x * np.sin(c), safe * np.cos(c) * np.cos(phi0) - y * np.sin(c) * np.sin(phi0)
    )
    rows = (np.pi / 2 - lat) / np.pi * image.shape[0]
    cols = ((lon + np.pi) % (2 * np.pi)) / (2 * np.pi) * image.shape[1]
    out = np.empty((height, width, 3), np.uint8)
    for channel in range(3):
        sampled = ndimage.map_coordinates(image[..., channel], [rows, cols], order=1, mode="wrap")
        out[..., channel] = np.where(on, sampled, space[channel])
    limb = (rho > 0.97) & on  # a thin bright edge so the globe reads as a globe
    out[limb] = (out[limb] * 0.6 + 100).astype(np.uint8)
    return Image.fromarray(out)


@lru_cache(maxsize=4)
def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)


def _ease(t: float) -> float:
    return float(0.5 - 0.5 * np.cos(np.pi * min(max(t, 0.0), 1.0)))


def place_frame(
    meta: dict[str, Any], t: float, size: tuple[int, int], theme: str = "", label: bool = True
) -> Image.Image:
    """t from 0 to 1: the globe turns to the place, then the view closes in on it. `theme` is
    one of THEMES, or empty for the map's own colours; `label` names the place at the end."""
    width, height = size
    look = THEMES.get(theme, {})
    accent, text = look.get("accent", ACCENT), look.get("text", TEXT)
    box = look.get("box", (0, 0, 0))
    lat, lon = float(meta["lat"]), float(meta["lon"])
    turn, zoom = _ease(t / 0.45), _ease((t - 0.45) / 0.55)
    start_lat, start_lon = lat * 0.3, lon - 60.0
    centre_lat = start_lat + (lat - start_lat) * turn
    centre_lon = start_lon + (lon - start_lon) * turn
    near = (width / 2) / np.sin(np.radians(FINAL_VIEW_DEG / 2))
    narrow = min(width, height)  # a portrait frame fits the globe across its width
    radius = 0.42 * narrow * (near / (0.42 * narrow)) ** zoom
    half = (width // 2, height // 2)
    space = look.get("space", SPACE)
    image = themed_world(theme) if look else world()
    frame = globe(centre_lat, centre_lon, radius / 2, half, image, space).resize(
        size, Image.Resampling.LANCZOS
    )
    draw = ImageDraw.Draw(frame)
    if zoom > 0.6:
        alpha = min(1.0, (zoom - 0.6) / 0.25)
        r = 18
        cx, cy = width / 2, height / 2
        colour = tuple(int(c * alpha + s * (1 - alpha)) for c, s in zip(accent, space, strict=True))
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=colour, width=5)
        draw.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=colour)
        if label and meta.get("place"):
            name = str(meta["place"])
            bounds = draw.textbbox((0, 0), name, font=_font(40))
            x0 = cx - (bounds[2] - bounds[0]) / 2
            draw.rectangle((x0 - 14, cy + 36, x0 + bounds[2] - bounds[0] + 14, cy + 96), fill=box)
            shown = tuple(int(c * alpha + b * (1 - alpha)) for c, b in zip(text, box, strict=True))
            draw.text((x0, cy + 42), name, font=_font(40), fill=shown)
    return frame


def depth_frame(
    depth_m: float, zones: list[dict[str, Any]], t: float, size: tuple[int, int]
) -> Image.Image:
    """t from 0 to 1: a marker sinks from the surface to the hydrophone, through the zones."""
    width, height = size
    bottom = max(depth_m * 1.25, 60.0)
    top, base = 140, height - 90
    scale = (base - top) / bottom
    depths = (np.arange(height) - top) / scale
    light = np.clip(np.exp(-np.clip(depths, 0, None) / 180.0), 0, 1)[:, None]
    column = WATER_DEEP + (WATER_TOP - WATER_DEEP) * light
    column[:top] = SPACE
    frame = Image.fromarray(np.repeat(column[:, None, :], width, axis=1).astype(np.uint8))
    draw = ImageDraw.Draw(frame)
    draw.line((0, top, width, top), fill=(160, 210, 240), width=3)
    upper = 0.0
    for zone in zones:
        lower = float(zone["bottom_m"])
        if upper >= bottom:
            break
        y = top + upper * scale
        draw.text((80, y + 14), str(zone["name"]).capitalize(), font=_font(34), fill=TEXT)
        if lower < bottom:
            y2 = top + lower * scale
            draw.line((60, y2, width - 60, y2), fill=(120, 150, 180), width=2)
            draw.text(
                (width - 300, y2 - 44), f"{int(lower):,} m", font=_font(30), fill=(160, 180, 200)
            )
        upper = lower
    now = depth_m * _ease(t / 0.85)
    y = top + now * scale
    draw.line((width * 0.62, top, width * 0.62, y), fill=(200, 220, 235), width=2)
    draw.ellipse((width * 0.62 - 16, y - 16, width * 0.62 + 16, y + 16), fill=ACCENT)
    draw.text((width * 0.62 + 34, y - 22), f"{round(now):,} m", font=_font(38), fill=TEXT)
    return frame


def frames(
    meta: dict[str, Any], zones: list[dict[str, Any]], seconds: float, fps: int,
    size: tuple[int, int], out: Path, prefix: str,
) -> list[Path]:  # fmt: skip
    """Every frame of the prelude as a PNG, in order."""
    count = max(1, round(seconds * fps))
    located = "lat" in meta and "lon" in meta
    deep = "depth_m" in meta
    split = GLOBE_SHARE if located and deep else (1.0 if located else 0.0)
    paths = []
    for index in range(count):
        t = index / max(count - 1, 1)
        if t < split or not deep:
            frame = place_frame(meta, t / split if split else 1.0, size)
        else:
            frame = depth_frame(float(meta["depth_m"]), zones, (t - split) / (1 - split), size)
        path = out / f"{prefix}_{index:04d}.png"
        frame.save(path)
        paths.append(path)
    return paths
