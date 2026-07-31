"""Environment and configuration provenance for reproducible runs."""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from paeeg import __version__
from paeeg.config import ExperimentConfig
from paeeg.utils.io import ensure_dir, save_json


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_provenance(config: ExperimentConfig, output_root: str | Path) -> Path:
    """Write a machine-readable snapshot without failing on optional packages."""
    output = ensure_dir(output_root) / "provenance.json"
    resolved = asdict(config)
    resolved["paths"] = {key: str(value) for key, value in resolved["paths"].items()}
    payload = {
        "paeeg_version": __version__,
        "python": sys.version,
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        "packages": {
            name: _version(name)
            for name in (
                "numpy",
                "scipy",
                "pandas",
                "scikit-learn",
                "mne",
                "moabb",
                "xgboost",
                "torch",
                "braindecode",
            )
        },
        "config": resolved,
    }
    save_json(payload, output)
    return output
