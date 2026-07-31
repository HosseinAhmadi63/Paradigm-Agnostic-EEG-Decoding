"""Paradigm-agnostic handcrafted features from Table 2."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from paeeg.constants import COMMON_BANDS, EPSILON, HEMISPHERIC_PAIRS

from .utils import integrate_band, pair_indices, safe_log, welch_psd


@dataclass(frozen=True)
class FeatureBlock:
    values: np.ndarray
    names: tuple[str, ...]


def time_statistics(X: np.ndarray, ch_names: tuple[str, ...]) -> FeatureBlock:
    values = [
        np.mean(X, axis=-1),
        np.var(X, axis=-1, ddof=1),
        np.std(X, axis=-1, ddof=1),
        np.sqrt(np.mean(np.square(X), axis=-1)),
        np.ptp(X, axis=-1),
        stats.skew(X, axis=-1, bias=False, nan_policy="omit"),
        stats.kurtosis(X, axis=-1, fisher=True, bias=False, nan_policy="omit"),
    ]
    labels = ["mean", "variance", "std", "rms", "ptp", "skewness", "excess_kurtosis"]
    matrix = np.concatenate(values, axis=1).astype(np.float32)
    names = tuple(f"time:{stat}:{ch}" for stat in labels for ch in ch_names)
    return FeatureBlock(matrix, names)


def hjorth_parameters(X: np.ndarray, ch_names: tuple[str, ...]) -> FeatureBlock:
    d1 = np.diff(X, axis=-1)
    d2 = np.diff(d1, axis=-1)
    activity = np.var(X, axis=-1, ddof=1)
    var_d1 = np.var(d1, axis=-1, ddof=1)
    var_d2 = np.var(d2, axis=-1, ddof=1)
    mobility = np.sqrt(var_d1 / (activity + EPSILON))
    complexity = np.sqrt(var_d2 / (var_d1 + EPSILON)) / (mobility + EPSILON)
    matrix = np.concatenate([activity, mobility, complexity], axis=1).astype(np.float32)
    names = tuple(f"hjorth:{measure}:{ch}" for measure in ("activity", "mobility", "complexity") for ch in ch_names)
    return FeatureBlock(matrix, names)


def spectral_blocks(X: np.ndarray, sfreq: float, ch_names: tuple[str, ...]) -> dict[str, FeatureBlock]:
    freqs, psd = welch_psd(X, sfreq)
    powers = {name: integrate_band(freqs, psd, limits) for name, limits in COMMON_BANDS.items()}
    ordered = list(COMMON_BANDS)
    absolute = np.concatenate([powers[name] for name in ordered], axis=1)
    log_power = safe_log(absolute)
    total = integrate_band(freqs, psd, (1.0, 40.0))
    relative = np.concatenate([powers[name] / (total + EPSILON) for name in ordered], axis=1)

    spectral_mask = (freqs >= 1.0) & (freqs <= 40.0)
    p = psd[..., spectral_mask]
    p = p / (p.sum(axis=-1, keepdims=True) + EPSILON)
    entropy = -np.sum(p * np.log(p + EPSILON), axis=-1)
    entropy /= np.log(max(2, p.shape[-1]))

    differential = 0.5 * np.log(2.0 * np.pi * np.e * absolute + EPSILON)
    band_names = tuple(f"{band}:{ch}" for band in ordered for ch in ch_names)
    return {
        "Absolute bandpower": FeatureBlock(absolute.astype(np.float32), tuple(f"abs_power:{x}" for x in band_names)),
        "Log-bandpower": FeatureBlock(log_power.astype(np.float32), tuple(f"log_power:{x}" for x in band_names)),
        "Relative bandpower": FeatureBlock(relative.astype(np.float32), tuple(f"relative_power:{x}" for x in band_names)),
        "Spectral entropy": FeatureBlock(entropy.astype(np.float32), tuple(f"spectral_entropy:{ch}" for ch in ch_names)),
        "Differential entropy": FeatureBlock(differential.astype(np.float32), tuple(f"differential_entropy:{x}" for x in band_names)),
    }


def hemispheric_asymmetry(X: np.ndarray, sfreq: float, ch_names: tuple[str, ...]) -> FeatureBlock:
    pairs = pair_indices(ch_names, HEMISPHERIC_PAIRS)
    if not pairs:
        return FeatureBlock(np.empty((X.shape[0], 0), dtype=np.float32), tuple())
    freqs, psd = welch_psd(X, sfreq)
    columns: list[np.ndarray] = []
    names: list[str] = []
    for band_name, limits in COMMON_BANDS.items():
        log_power = safe_log(integrate_band(freqs, psd, limits))
        for left, right, pair_name in pairs:
            columns.append(log_power[:, left] - log_power[:, right])
            names.append(f"asymmetry:{band_name}:{pair_name}")
    return FeatureBlock(np.column_stack(columns).astype(np.float32), tuple(names))


def extract_common_features(X: np.ndarray, sfreq: float, ch_names: tuple[str, ...]) -> dict[str, FeatureBlock]:
    blocks: dict[str, FeatureBlock] = {
        "Time statistics": time_statistics(X, ch_names),
        "Hjorth": hjorth_parameters(X, ch_names),
    }
    blocks.update(spectral_blocks(X, sfreq, ch_names))
    blocks["Hemispheric asymmetry"] = hemispheric_asymmetry(X, sfreq, ch_names)
    concatenated = np.concatenate([block.values for block in blocks.values()], axis=1)
    names = tuple(name for block in blocks.values() for name in block.names)
    blocks["Common_all"] = FeatureBlock(concatenated.astype(np.float32), names)
    return blocks
