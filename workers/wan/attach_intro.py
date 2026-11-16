"""Put a generated intro clip in place of the prelude's pictures in a finished narrated video.

The narration, the other segments and all audio stay exactly as the pipeline made them. Only the
picture of the first segment (m_prelude) is replaced: the intro clip is slowed to the length of the
narration, scaled to 1920x1080, and tagged "AI-generated illustration". Any mp4 works, so a clip
from a hosted model can be dropped in the same way as a local one.

usage: python attach_intro.py <run_dir> <intro.mp4> <out.mp4>
       run_dir is a run folder with artifacts/video/ (for example runs/bench-monterey)
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
TAG = "AI-generated illustration"


def run(*args: str) -> str:
    done = subprocess.run(args, capture_output=True, text=True, check=False)
    if done.returncode:
        raise SystemExit(f"{args[0]} failed:\n{done.stderr[-1500:]}")
    return done.stdout.strip()


def duration(path: Path) -> float:
    return float(
        run(
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(path),
        )
    )


def make_tag(path: Path) -> None:
    image = Image.new("RGBA", (420, 52), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, 419, 51), radius=12, fill=(4, 10, 20, 130))
    draw.text((20, 10), TAG, font=ImageFont.load_default(size=26), fill=(236, 242, 248, 225))
    image.save(path)


def main() -> None:
    run_dir, intro, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    video = run_dir / "artifacts" / "video"
    prelude = video / "m_prelude.mp4"
    length = duration(prelude)
    stretch = length / duration(intro)
    picture = (
        f"setpts=PTS*{stretch:.5f},"
        f"minterpolate=fps={FPS}:mi_mode=blend,"
        f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
        f"fps={FPS},format=yuv420p[base];[base][2:v]overlay=60:40:format=auto,format=yuv420p"
    )
    with tempfile.TemporaryDirectory() as scratch:
        tag = Path(scratch) / "tag.png"
        make_tag(tag)
        new_prelude = Path(scratch) / "m_prelude.mp4"
        run(
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(intro), "-i", str(prelude), "-i", str(tag),
            "-filter_complex", f"[0:v]{picture}[v]",
            "-map", "[v]", "-map", "1:a", "-t", f"{length:.3f}",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS),
            "-c:a", "copy", str(new_prelude),
        )  # fmt: skip
        names = [
            line.split("/")[-1].rstrip("'\n")
            for line in (video / "all.txt").read_text().splitlines()
            if line.strip()
        ]
        listing = Path(scratch) / "all.txt"
        listing.write_text(
            "".join(f"file '{new_prelude if n == 'm_prelude.mp4' else video / n}'\n" for n in names)
        )
        raw = Path(scratch) / "raw.mp4"
        run("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
            "-i", str(listing), "-c", "copy", str(raw))  # fmt: skip
        # The pipeline's own final loudness pass is already in the segments' audio levels; the
        # original video.mp4 audio is reused so loudness matches it exactly.
        original = run_dir / "artifacts" / "video.mp4"
        run("ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-i", str(original),
            "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "copy", "-shortest",
            str(out))  # fmt: skip
    print(f"wrote {out}  (prelude {length:.1f}s, intro slowed x{stretch:.2f})")


if __name__ == "__main__":
    main()
