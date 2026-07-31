"""Typed containers for cached EEG data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    paradigm: str
    broad_band: tuple[float, float]
    epoch_tmin: float
    epoch_tmax: float
    analysis_tmin: float
    analysis_tmax: float
    class_labels: tuple[str, ...] | None = None
    frequencies: tuple[float, ...] | None = None


@dataclass
class SubjectData:
    dataset: str
    subject: int
    X: np.ndarray
    y: np.ndarray
    label_names: tuple[str, ...]
    ch_names: tuple[str, ...]
    sfreq: float
    times: np.ndarray
    positions_3d: np.ndarray
    rejected_epochs: int
    total_epochs: int


@dataclass(frozen=True)
class SubjectCachePaths:
    root: Path

    @property
    def x(self) -> Path:
        return self.root / "X.npy"

    @property
    def y(self) -> Path:
        return self.root / "y.npy"

    @property
    def times(self) -> Path:
        return self.root / "times.npy"

    @property
    def positions(self) -> Path:
        return self.root / "positions_3d.npy"

    @property
    def metadata(self) -> Path:
        return self.root / "metadata.json"
