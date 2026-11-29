from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from voxmaris.provenance import DirtyRepositoryError, require_committed


@pytest.fixture(autouse=True)
def own_repository_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inside a git hook, GIT_DIR and friends point at the real repository; a test that runs
    git must never inherit them, or its init, config and commit land in the real one."""
    for name in [n for n in os.environ if n.startswith("GIT_")]:
        monkeypatch.delenv(name)


def repository(tmp_path: Path) -> Path:
    for arguments in (
        ["init", "-q"],
        ["config", "user.email", "test@example.invalid"],
        ["config", "user.name", "Test"],
    ):
        subprocess.run(["git", "-C", str(tmp_path), *arguments], check=True)
    (tmp_path / "a.txt").write_text("x")
    subprocess.run(["git", "-C", str(tmp_path), "add", "a.txt"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "first"], check=True)
    return tmp_path


def test_uncommitted_changes_refuse_the_video(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    (repo / "a.txt").write_text("changed")
    with pytest.raises(DirtyRepositoryError, match=r"a\.txt"):
        require_committed(repo)


def test_untracked_files_refuse_the_video(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    (repo / "new.py").write_text("x")
    with pytest.raises(DirtyRepositoryError):
        require_committed(repo)
