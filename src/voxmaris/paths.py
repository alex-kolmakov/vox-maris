"""Where the data lives: one folder, set by VOXMARIS_DATA.

The default is a `vox-maris-data` folder next to the repository, found from this file and never
from the working directory. Recordings, models, map cache and run folders all live under it, so
nothing in the code names an absolute path.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ENV = "VOXMARIS_DATA"


def data_root() -> Path:
    """The data folder: $VOXMARIS_DATA, else `vox-maris-data` next to the repository."""
    value = os.environ.get(DATA_ENV)
    if value:
        return Path(value).expanduser()
    return REPO_ROOT.parent / "vox-maris-data"


def in_data(value: str | Path) -> Path:
    """A path from a config file: absolute and `~` paths stay, relative ones are under the data."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else data_root() / path


def runs_dir() -> Path:
    return data_root() / "runs"


def maps_dir() -> Path:
    return data_root() / "maps"


def backgrounds_dir() -> Path:
    """Generated background clips, named by the hash of what made them, so each is made once."""
    return data_root() / "backgrounds"


def models_dir() -> Path:
    return data_root() / "models"
