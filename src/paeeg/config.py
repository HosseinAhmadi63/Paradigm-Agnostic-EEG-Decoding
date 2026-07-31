"""YAML configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PathsConfig:
    data_root: Path = Path("data/cache")
    results_root: Path = Path("results")


@dataclass(frozen=True)
class ClassicalConfig:
    n_jobs: int = -1
    select_k: int = 1000
    random_seed: int = 2026


@dataclass(frozen=True)
class DeepConfig:
    batch_size: int = 64
    max_epochs: int = 200
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    lr_patience: int = 7
    lr_factor: float = 0.5
    min_lr: float = 1e-5
    early_stopping_patience: int = 20
    gradient_clip_norm: float = 1.0
    validation_fraction: float = 0.15
    seeds: tuple[int, ...] = (11, 29, 47)
    num_workers: int = 0
    save_checkpoints: bool = True


@dataclass(frozen=True)
class StatisticsConfig:
    bootstrap_resamples: int = 10_000
    permutation_resamples: int = 100_000
    alpha: float = 0.05
    random_seed: int = 2026


@dataclass(frozen=True)
class ExperimentConfig:
    datasets: tuple[str, ...]
    paths: PathsConfig = field(default_factory=PathsConfig)
    classical: ClassicalConfig = field(default_factory=ClassicalConfig)
    deep: DeepConfig = field(default_factory=DeepConfig)
    statistics: StatisticsConfig = field(default_factory=StatisticsConfig)


def _make_dataclass(cls: type, payload: dict[str, Any] | None):
    payload = payload or {}
    if cls is PathsConfig:
        payload = {**payload}
        for key in ("data_root", "results_root"):
            if key in payload:
                payload[key] = Path(payload[key])
    if cls is DeepConfig and "seeds" in payload:
        payload = {**payload, "seeds": tuple(int(x) for x in payload["seeds"])}
    return cls(**payload)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load a paper experiment configuration from YAML."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not raw.get("datasets"):
        raise ValueError("Configuration must define a non-empty 'datasets' list.")
    return ExperimentConfig(
        datasets=tuple(raw["datasets"]),
        paths=_make_dataclass(PathsConfig, raw.get("paths")),
        classical=_make_dataclass(ClassicalConfig, raw.get("classical")),
        deep=_make_dataclass(DeepConfig, raw.get("deep")),
        statistics=_make_dataclass(StatisticsConfig, raw.get("statistics")),
    )
