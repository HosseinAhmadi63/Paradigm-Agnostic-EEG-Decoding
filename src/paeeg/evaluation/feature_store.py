"""Subject-wise deterministic feature cache."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from paeeg.constants import POSTERIOR_CHANNELS
from paeeg.data import get_spec, list_cached_subjects, load_cached_subject
from paeeg.features import (
    cca_scores,
    extract_common_features,
    extract_erp_features,
    extract_mi_features,
    extract_ssvep_features,
    fbcca_scores,
)
from paeeg.features.utils import butter_filter, channel_indices
from paeeg.utils.io import ensure_dir, save_json

LOGGER = logging.getLogger(__name__)


COMMON_REPRESENTATIONS = (
    "Time statistics",
    "Hjorth",
    "Absolute bandpower",
    "Log-bandpower",
    "Relative bandpower",
    "Spectral entropy",
    "Differential entropy",
    "Hemispheric asymmetry",
    "Common_all",
)

MI_REPRESENTATIONS = (
    "Beta-band power",
    "Mu-band power",
    "Sensorimotor asymmetry",
    "ERD/ERS",
    "Mu+beta bandpower",
    "MI_specific_all",
    "CSP",
    "FBCSP",
)

ERP_REPRESENTATIONS = (
    "P200 amplitude",
    "N200 amplitude",
    "P300 latency",
    "ERP window means",
    "P300 amplitude",
    "ERP_specific_all",
    "xDAWN covariance",
    "xDAWN",
)

SSVEP_REPRESENTATIONS = (
    "Harmonic power",
    "PLV",
    "Fundamental power",
    "Fundamental + harmonics",
    "Narrowband SNR",
    "CCA",
    "SSVEP_specific_all",
    "CCA features",
    "FBCCA features",
    "FBCCA",
)


def representations_for_dataset(dataset_name: str) -> tuple[str, ...]:
    paradigm = get_spec(dataset_name).paradigm
    extra = {"mi": MI_REPRESENTATIONS, "erp": ERP_REPRESENTATIONS, "ssvep": SSVEP_REPRESENTATIONS}[paradigm]
    return COMMON_REPRESENTATIONS + extra


def feature_path(cache_root: str | Path, dataset_name: str, representation: str, subject: int) -> Path:
    safe = representation.lower().replace("+", "plus").replace("/", "_").replace(" ", "_")
    return Path(cache_root) / "features" / dataset_name / safe / f"subject_{subject:03d}.npy"


def _subject_feature_blocks(dataset_name: str, subject: int, cache_root: str | Path):
    data = load_cached_subject(cache_root, dataset_name, subject)
    spec = get_spec(dataset_name)
    X = np.asarray(data.X)
    # The common SSVEP analysis uses 0-4 s for both datasets.
    common_X = X
    if spec.paradigm == "ssvep":
        common_samples = min(X.shape[-1], int(round(4.0 * data.sfreq)))
        common_X = X[..., :common_samples]
    blocks = extract_common_features(common_X, data.sfreq, data.ch_names)

    if spec.paradigm == "mi":
        blocks.update(extract_mi_features(X, data.sfreq, data.times, data.ch_names))
    elif spec.paradigm == "erp":
        erp_X = butter_filter(X, data.sfreq, (0.5, 20.0))
        blocks.update(extract_erp_features(erp_X, data.times, data.ch_names))
    else:
        frequencies = tuple(spec.frequencies or ())
        ssvep_X = butter_filter(X, data.sfreq, (4.0, 45.0))
        blocks.update(extract_ssvep_features(ssvep_X, data.sfreq, data.ch_names, frequencies))
        posterior_idx, _ = channel_indices(data.ch_names, POSTERIOR_CHANNELS)
        posterior = ssvep_X[:, posterior_idx]
        posterior_broad = X[:, posterior_idx]
        from paeeg.features.common import FeatureBlock

        blocks["CCA features"] = FeatureBlock(
            cca_scores(posterior, data.sfreq, frequencies),
            tuple(f"cca_score:{f:g}" for f in frequencies),
        )
        blocks["FBCCA features"] = FeatureBlock(
            fbcca_scores(posterior_broad, data.sfreq, frequencies),
            tuple(f"fbcca_score:{f:g}" for f in frequencies),
        )
    return blocks


def cache_deterministic_features(
    cache_root: str | Path,
    dataset_name: str,
    subjects: list[int] | None = None,
    overwrite: bool = False,
) -> None:
    selected = subjects or list_cached_subjects(cache_root, dataset_name)
    if not selected:
        raise FileNotFoundError(f"No cached subjects for {dataset_name}.")
    for subject in selected:
        LOGGER.info("Extracting deterministic features: %s subject %s", dataset_name, subject)
        blocks = _subject_feature_blocks(dataset_name, subject, cache_root)
        for representation, block in blocks.items():
            target = feature_path(cache_root, dataset_name, representation, subject)
            if target.exists() and not overwrite:
                continue
            ensure_dir(target.parent)
            np.save(target, block.values.astype(np.float32, copy=False))
            save_json({"names": list(block.names)}, target.with_suffix(".json"))


def load_feature(cache_root: str | Path, dataset_name: str, representation: str, subject: int) -> np.ndarray:
    path = feature_path(cache_root, dataset_name, representation, subject)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing feature cache {path}. Run 'paeeg features --dataset {dataset_name}' first."
        )
    return np.load(path, mmap_mode="r")
