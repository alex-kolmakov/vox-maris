"""One data folder: VOXMARIS_DATA, defaulting to vox-maris-data next to the repository."""

from pathlib import Path

import pytest

from voxmaris import cli, paths
from voxmaris.tools import prelude


def test_the_default_data_folder_sits_next_to_the_repository_not_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("VOXMARIS_DATA", raising=False)
    monkeypatch.chdir(tmp_path)
    assert paths.data_root() == paths.REPO_ROOT.parent / "vox-maris-data"
    assert (paths.REPO_ROOT / "pyproject.toml").is_file()


def test_the_environment_variable_moves_the_data_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VOXMARIS_DATA", str(tmp_path / "elsewhere"))
    assert paths.data_root() == tmp_path / "elsewhere"
    assert paths.in_data("recordings/dev") == tmp_path / "elsewhere/recordings/dev"


def test_absolute_and_home_paths_are_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VOXMARIS_DATA", str(tmp_path))
    assert paths.in_data("/abs/file.wav") == Path("/abs/file.wav")
    assert paths.in_data("~/x.wav") == Path("~/x.wav").expanduser()


def test_runs_maps_and_models_live_under_the_data_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VOXMARIS_DATA", str(tmp_path))
    monkeypatch.delenv("VOXMARIS_MAP_DIR", raising=False)
    monkeypatch.delenv("VOXMARIS_MING_DIR", raising=False)
    assert paths.runs_dir() == tmp_path / "runs"
    assert prelude.map_dir() == tmp_path / "maps"
    assert paths.models_dir() == tmp_path / "models"


def test_the_map_folder_can_still_be_set_on_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VOXMARIS_MAP_DIR", str(tmp_path / "m"))
    assert prelude.map_dir() == tmp_path / "m"


def test_the_command_line_defaults_follow_the_data_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VOXMARIS_DATA", str(tmp_path))
    monkeypatch.delenv("VOXMARIS_MING_DIR", raising=False)
    args = cli.build_parser().parse_args(["run", "a.wav", "--id", "r"])
    assert args.runs_dir == tmp_path / "runs"
    assert args.ming_dir == str(tmp_path / "models")
