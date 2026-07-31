"""Subject-wise MOABB loading, artifact rejection, and disk caching."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable

import numpy as np

from paeeg.constants import ARTIFACT_PTP_UV
from paeeg.utils.io import ensure_dir, load_json, save_json

from .registry import build_dataset, build_paradigm, get_spec
from .types import SubjectCachePaths, SubjectData

LOGGER = logging.getLogger(__name__)


def _normalise_label(value: object) -> str:
    return re.sub(r"[^a-z0-9.]+", "", str(value).lower())


def _ordered_labels(dataset_name: str, labels: np.ndarray) -> tuple[str, ...]:
    spec = get_spec(dataset_name)
    unique = [str(x) for x in np.unique(labels)]
    if spec.paradigm == "mi":
        desired = ["left_hand", "right_hand"]
        lookup = {_normalise_label(x): x for x in unique}
        return tuple(lookup[_normalise_label(x)] for x in desired)
    if spec.paradigm == "erp":
        lookup = {_normalise_label(x): x for x in unique}
        non_target = next(v for k, v in lookup.items() if "non" in k and "target" in k)
        target = next(v for k, v in lookup.items() if k == "target")
        return non_target, target

    def frequency(label: str) -> float:
        match = re.search(r"[-+]?\d*\.?\d+", label)
        if not match:
            raise ValueError(f"Cannot parse SSVEP label {label!r}")
        return float(match.group())

    return tuple(sorted(unique, key=frequency))


def _positions_from_info(info) -> np.ndarray:
    montage = info.get_montage()
    if montage is None:
        import mne

        montage = mne.channels.make_standard_montage("standard_1005")
        info.set_montage(montage, match_case=False, match_alias=True, on_missing="ignore")
        montage = info.get_montage()
    if montage is None:
        raise RuntimeError("No montage is available for topographic interpolation.")
    ch_pos = montage.get_positions()["ch_pos"]
    positions = []
    for ch in info["ch_names"]:
        pos = ch_pos.get(ch)
        if pos is None or not np.all(np.isfinite(pos)):
            positions.append([np.nan, np.nan, np.nan])
        else:
            positions.append(pos)
    return np.asarray(positions, dtype=np.float64)


def load_subject(dataset_name: str, subject: int) -> SubjectData:
    """Load and preprocess one subject exactly once."""
    spec = get_spec(dataset_name)
    dataset = build_dataset(dataset_name)
    paradigm = build_paradigm(dataset_name)
    LOGGER.info("Loading %s subject %s", dataset_name, subject)
    epochs, labels, _metadata = paradigm.get_data(
        dataset=dataset,
        subjects=[subject],
        return_epochs=True,
        n_jobs=1,
    )
    epochs.load_data().pick("eeg")
    if spec.paradigm == "erp":
        epochs.crop(tmin=spec.analysis_tmin, tmax=spec.analysis_tmax, include_tmax=False)
    epochs.set_eeg_reference("average", projection=False, verbose=False)

    X = epochs.get_data(copy=True).astype(np.float32, copy=False)
    finite = np.isfinite(X).all(axis=(1, 2))
    ptp_uv = np.ptp(X, axis=2).max(axis=1) * 1e6
    good = finite & (ptp_uv <= ARTIFACT_PTP_UV)
    rejected = int((~good).sum())
    labels = np.asarray(labels)[good]
    X = X[good]

    label_names = _ordered_labels(dataset_name, labels)
    label_to_index = {label: idx for idx, label in enumerate(label_names)}
    y = np.asarray([label_to_index[str(label)] for label in labels], dtype=np.int64)
    positions = _positions_from_info(epochs.info)
    return SubjectData(
        dataset=dataset_name,
        subject=int(subject),
        X=X,
        y=y,
        label_names=label_names,
        ch_names=tuple(epochs.ch_names),
        sfreq=float(epochs.info["sfreq"]),
        times=epochs.times.astype(np.float64),
        positions_3d=positions,
        rejected_epochs=rejected,
        total_epochs=int(len(good)),
    )


def subject_cache_paths(cache_root: str | Path, dataset_name: str, subject: int) -> SubjectCachePaths:
    return SubjectCachePaths(Path(cache_root) / dataset_name / f"subject_{int(subject):03d}")


def cache_subject(cache_root: str | Path, dataset_name: str, subject: int, overwrite: bool = False) -> Path:
    paths = subject_cache_paths(cache_root, dataset_name, subject)
    if paths.metadata.exists() and not overwrite:
        LOGGER.info("Cache exists: %s", paths.root)
        return paths.root
    data = load_subject(dataset_name, subject)
    ensure_dir(paths.root)
    np.save(paths.x, data.X)
    np.save(paths.y, data.y)
    np.save(paths.times, data.times)
    np.save(paths.positions, data.positions_3d)
    save_json(
        {
            "dataset": data.dataset,
            "subject": data.subject,
            "label_names": list(data.label_names),
            "ch_names": list(data.ch_names),
            "sfreq": data.sfreq,
            "rejected_epochs": data.rejected_epochs,
            "total_epochs": data.total_epochs,
            "retained_epochs": int(data.X.shape[0]),
        },
        paths.metadata,
    )
    return paths.root


def cache_dataset(
    cache_root: str | Path,
    dataset_name: str,
    subjects: Iterable[int] | None = None,
    overwrite: bool = False,
) -> list[Path]:
    dataset = build_dataset(dataset_name)
    selected = list(subjects) if subjects is not None else list(dataset.subject_list)
    return [cache_subject(cache_root, dataset_name, subject, overwrite=overwrite) for subject in selected]


def list_cached_subjects(cache_root: str | Path, dataset_name: str) -> list[int]:
    root = Path(cache_root) / dataset_name
    if not root.exists():
        return []
    subjects = []
    for path in sorted(root.glob("subject_*")):
        if (path / "metadata.json").exists():
            subjects.append(int(path.name.split("_")[-1]))
    return subjects


def load_cached_subject(
    cache_root: str | Path,
    dataset_name: str,
    subject: int,
    mmap_mode: str | None = "r",
) -> SubjectData:
    paths = subject_cache_paths(cache_root, dataset_name, subject)
    if not paths.metadata.exists():
        raise FileNotFoundError(
            f"Missing cache for {dataset_name} subject {subject}. Run the cache command first."
        )
    meta = load_json(paths.metadata)
    return SubjectData(
        dataset=dataset_name,
        subject=subject,
        X=np.load(paths.x, mmap_mode=mmap_mode),
        y=np.load(paths.y, mmap_mode=mmap_mode),
        label_names=tuple(meta["label_names"]),
        ch_names=tuple(meta["ch_names"]),
        sfreq=float(meta["sfreq"]),
        times=np.load(paths.times),
        positions_3d=np.load(paths.positions),
        rejected_epochs=int(meta["rejected_epochs"]),
        total_epochs=int(meta["total_epochs"]),
    )
