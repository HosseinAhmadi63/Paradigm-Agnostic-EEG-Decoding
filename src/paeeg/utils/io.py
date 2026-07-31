"""Filesystem helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def save_json(payload: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    ensure_dir(target.parent)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_dataframe(frame: pd.DataFrame, path: str | Path) -> None:
    target = Path(path)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)


def save_array(array: np.ndarray, path: str | Path) -> None:
    target = Path(path)
    ensure_dir(target.parent)
    np.save(target, array)
