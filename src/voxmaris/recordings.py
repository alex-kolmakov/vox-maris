"""The recordings of a records file, made again from their public originals.

An archive keeps a day of listening as many files, or as one very long one. A record says which
originals its audio was made from, in order (`originals`), and which part was used (`from_s`,
`seconds`). `audio_md5` is of the decoded samples, so it is the same whatever encoder wrote the
file; audio that differs is refused.
"""

from __future__ import annotations

import subprocess
import tempfile
import urllib.request
from pathlib import Path
from shutil import copyfileobj
from typing import Any

from voxmaris.errors import PermanentError


def _ffmpeg(*args: str) -> str:
    done = subprocess.run(  # noqa: S603  (fixed argument list, no shell)
        ["ffmpeg", "-nostdin", "-v", "error", "-y", *args],  # noqa: S607
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    if done.returncode:
        raise PermanentError(f"ffmpeg: {done.stderr.strip()[-400:]}")
    return done.stdout.strip()


def audio_md5(path: Path) -> str:
    return _ffmpeg("-i", str(path), "-c:a", "pcm_s32le", "-f", "md5", "-").removeprefix("MD5=")


def _download(url: str, into: Path) -> Path:
    if not url.startswith("https://"):
        raise PermanentError(f"not an https link: {url}")
    with urllib.request.urlopen(url, timeout=120) as answer, into.open("wb") as out:  # noqa: S310
        copyfileobj(answer, out, 1 << 20)
    return into


def fetch(rec: dict[str, Any], folder: Path) -> Path:
    """The record's audio in `folder`, downloaded, joined and cut only if it is not there yet."""
    made = folder / f"{rec['id']}.flac"
    if made.is_file():
        return made
    if not rec.get("originals"):
        raise PermanentError(f"{rec['id']}: no originals to download; see {rec.get('source')}")
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / f"{rec['id']}.part.flac"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        links = rec["originals"]
        if len(links) == 1 and rec.get("from_s"):  # only the wanted part of a very long file
            source = ["-ss", str(rec["from_s"]), "-i", links[0]]
        else:
            listing = Path(tmp) / "list.txt"
            files = [_download(url, Path(tmp) / f"{n}.audio") for n, url in enumerate(links)]
            listing.write_text("".join(f"file '{file}'\n" for file in files))
            source = ["-f", "concat", "-safe", "0", "-i", str(listing)]
        length = ["-t", str(rec["seconds"])] if rec.get("seconds") else []
        _ffmpeg(*source, *length, "-c:a", "flac", str(partial))
    if rec.get("audio_md5") and audio_md5(partial) != rec["audio_md5"]:
        partial.unlink()
        raise PermanentError(f"{rec['id']}: the audio is not the one in the records; try again")
    partial.replace(made)
    return made
