"""Synthetic recordings. No real audio ever enters the repository."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray


def noise(seconds: float, rate: int, level: float = 0.05, seed: int = 0) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(0, level, int(seconds * rate)), -0.9, 0.9)


def write(path: Path, samples: NDArray[np.float64], rate: int, **kwargs: str) -> Path:
    sf.write(path, samples, rate, **kwargs)
    return path
