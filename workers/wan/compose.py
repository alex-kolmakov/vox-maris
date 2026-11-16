"""Join the two AI shots and draw the depth interface on top. args: <request.json>

STATUS: unfinished prototype for the AI dive prelude (moved from the old vox-maris-video folder on
2026-11-15). Not called by the pipeline or any test; the shipped prelude is
src/voxmaris/tools/prelude.py. generate.py needs a Wan environment (torch, diffusers) that is not
part of workers/requirements.lock. Do not use for shared videos until the prelude is decided.

request: shot1 (frames dir), shot2 (frames dir), meta {place, lat, lon, depth_m}, out (mp4),
fps, zones [[bottom_m, name], ...]
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1920, 1080
CROSSFADE = 12
TEXT = (236, 242, 248)
ACCENT = (0, 229, 255)
FONT = font_manager.findfont("DejaVu Sans")
BOLD = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def fit(frame):
    """Scale to fill 1920x1080 and crop the overflow evenly."""
    scale = max(WIDTH / frame.width, HEIGHT / frame.height)
    frame = frame.resize(
        (round(frame.width * scale), round(frame.height * scale)), Image.Resampling.LANCZOS
    )
    left, top = (frame.width - WIDTH) // 2, (frame.height - HEIGHT) // 2
    return frame.crop((left, top, left + WIDTH, top + HEIGHT))


LIGHT_SCALE_M = 560.0  # how fast the picture dims with depth: a cue, set by the real depth
DARKEST = 0.2


def darken(frame, depth_now):
    """Dim the AI water by the real depth, so 900 m looks darker than a 14 m reef."""
    light = max(DARKEST, float(np.exp(-depth_now / LIGHT_SCALE_M)))
    return Image.eval(frame, lambda v: int(v * light))


def ease(t):
    return 0.5 - 0.5 * np.cos(np.pi * min(max(t, 0.0), 1.0))


def coordinates(lat, lon):
    return (
        f"{abs(lat):.2f}° {'N' if lat >= 0 else 'S'}   {abs(lon):.2f}° {'E' if lon >= 0 else 'W'}"
    )


def panel(draw, box, alpha=150):
    draw.rounded_rectangle(box, radius=18, fill=(4, 10, 20, alpha))


def place_ui(frame, meta, fade):
    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    a = int(255 * fade)
    panel(draw, (60, 860, 1000, 1010), int(150 * fade))
    draw.text((90, 878), meta.get("place", ""), font=font(40, True), fill=(*TEXT, a))
    if "lat" in meta:
        draw.text(
            (90, 940), coordinates(meta["lat"], meta["lon"]), font=font(32), fill=(*ACCENT, a)
        )
    return Image.alpha_composite(frame.convert("RGBA"), layer)


def depth_ui(frame, depth_now, depth_m, zones):
    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    zone = next((name for bottom, name in zones if depth_now < bottom), zones[-1][1])
    panel(draw, (1440, 300, 1860, 560))
    draw.text((1480, 320), "DEPTH", font=font(26, True), fill=(*ACCENT, 255))
    draw.text((1480, 360), f"{depth_now:,.0f} m", font=font(96, True), fill=(*TEXT, 255))
    draw.text((1480, 490), zone[:1].upper() + zone[1:], font=font(32), fill=(*TEXT, 230))
    top, bottom, x = 140, 940, 1890  # a slim bar: surface at the top, the recorder at the bottom
    draw.line((x, top, x, bottom), fill=(*TEXT, 90), width=4)
    filled = top + (bottom - top) * depth_now / depth_m
    draw.line((x, top, x, filled), fill=(*ACCENT, 255), width=6)
    draw.ellipse((x - 11, filled - 11, x + 11, filled + 11), fill=(*ACCENT, 255))
    draw.text((x - 150, bottom + 12), f"{depth_m:,.0f} m", font=font(26), fill=(*TEXT, 200))
    return Image.alpha_composite(frame.convert("RGBA"), layer)


def tag(frame):
    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    panel(draw, (60, 40, 470, 92), 120)
    draw.text((80, 50), "AI-generated illustration", font=font(26), fill=(*TEXT, 220))
    return Image.alpha_composite(frame, layer)


def load(folder):
    return [fit(Image.open(p).convert("RGB")) for p in sorted(Path(folder).glob("frame_*.png"))]


PAN_ZOOM = 1.35  # the last shot is enlarged this much so the view can slide down through it


def descend(frames):
    """Slide the view down through the shot, so the surface light rises out of the frame."""
    out = []
    for index, frame in enumerate(frames):
        big = frame.resize(
            (round(WIDTH * PAN_ZOOM), round(HEIGHT * PAN_ZOOM)), Image.Resampling.LANCZOS
        )
        spare_x, spare_y = big.width - WIDTH, big.height - HEIGHT
        top = round(spare_y * ease(index / max(len(frames) - 1, 1)))
        out.append(big.crop((spare_x // 2, top, spare_x // 2 + WIDTH, top + HEIGHT)))
    return out


def join(shots):
    """Crossfade each shot into the next; returns the frames and where the last shot starts."""
    frames = list(shots[0])
    for shot in shots[1:]:
        tail = frames[-CROSSFADE:]
        frames = frames[:-CROSSFADE]
        frames += [
            Image.blend(tail[i], shot[i], (i + 1) / (CROSSFADE + 1)) for i in range(CROSSFADE)
        ]
        start = len(frames) - CROSSFADE
        frames += shot[CROSSFADE:]
    return frames, start


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    meta, zones = request["meta"], request["zones"]
    shots = [load(folder) for folder in request["shots"]]
    if request.get("descend_last"):
        shots[-1] = descend(shots[-1])
    frames, split = join(shots)
    depth_m = float(meta.get("depth_m", 0))
    with tempfile.TemporaryDirectory() as scratch:
        for index, frame in enumerate(frames):
            if index < split + CROSSFADE // 2:
                out = place_ui(frame, meta, min(1.0, index / 12))
            else:
                t = (index - split) / max(len(frames) - split - 1, 1)
                now = depth_m * ease(t / 0.9)
                out = (
                    depth_ui(darken(frame, now), now, depth_m, zones)
                    if depth_m
                    else frame.convert("RGBA")
                )
            tag(out).convert("RGB").save(f"{scratch}/f_{index:04d}.png")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(request["fps"]),
                "-i",
                f"{scratch}/f_%04d.png",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                request["out"],
            ],
            check=True,
        )
    print("wrote", request["out"], len(frames), "frames")


if __name__ == "__main__":
    main()
