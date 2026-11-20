"""What it takes to make the same video again."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

_HF = Path("~/.cache/huggingface/hub").expanduser()
_HF_MODELS = {
    "kokoro": "models--hexgrad--Kokoro-82M",
    "whisper": "models--mlx-community--whisper-large-v3-turbo",
}


class DirtyRepositoryError(Exception):
    """Videos may only come from committed code."""


def _git(repo: Path, *arguments: str) -> str:
    done = subprocess.run(  # noqa: S603  (fixed argument list, no shell)
        ["git", "-C", str(repo), *arguments],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        raise DirtyRepositoryError(f"not a git repository: {repo}")
    return done.stdout.strip()


def require_committed(repo: Path) -> str:
    """Return the commit, or refuse: a video from uncommitted code cannot be remade. A copy of
    the code without its repository (a container image) names the commit it was built from in
    VOXMARIS_COMMIT; an image built from uncommitted code leaves it empty, and is refused."""
    if not (repo / ".git").exists():
        commit = os.environ.get("VOXMARIS_COMMIT", "").strip()
        if not commit:
            raise DirtyRepositoryError(
                "this copy of the code has no repository and was not built from a commit "
                "(VOXMARIS_COMMIT is empty): commit your changes and build the image again"
            )
        return commit
    changes = _git(repo, "status", "--porcelain")
    if changes:
        raise DirtyRepositoryError(f"commit your changes before making a video:\n{changes}")
    return _git(repo, "rev-parse", "HEAD")


def file_sha(path: Path) -> str | None:
    """SHA-256 of a file, or None if it does not exist."""
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def _snapshot(folder: str) -> str | None:
    reference = _HF / folder / "refs" / "main"
    return reference.read_text().strip() if reference.is_file() else None


def lm_model_fingerprint(model: str) -> dict[str, Any]:
    """Names, sizes and config hashes of the local model's files. Hashing the weights is slow."""
    root = Path("~/.lmstudio/models").expanduser()
    name = model.rsplit("/", maxsplit=1)[-1].lower()
    matches = [p for p in root.glob("*/*") if name in p.name.lower()]
    if not matches:
        return {"model": model, "files": None}
    return {
        "model": model,
        "path": matches[0].name,
        "files": sorted((p.name, p.stat().st_size) for p in matches[0].iterdir() if p.is_file()),
        "config_sha256": file_sha(matches[0] / "config.json"),
    }


def build_manifest(
    repo: Path, commit: str, settings: dict[str, Any], package: Path
) -> dict[str, Any]:
    """What a result was made from: commit, settings, lock and config hashes, model revisions."""
    return {
        "commit": commit,
        "settings": settings,
        "locks": {
            "uv_lock": file_sha(repo / "uv.lock"),
            "media_lock": file_sha(repo / "workers/requirements.lock"),
        },
        "configuration": {
            name: file_sha(package / name)
            for name in ("limits.yaml", "models.yaml", "sources.yaml")
        },
        "model_revisions": {key: _snapshot(folder) for key, folder in _HF_MODELS.items()},
    }
