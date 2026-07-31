"""Shared numerical utilities for feature extraction."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy import signal

from paeeg.constants import EPSILON


def channel_indices(ch_names: Iterable[str], requested: Iterable[str]) -> tuple[list[int], list[str]]:
    lookup = {name.lower(): i for i, name in enumerate(ch_names)}
    indices: list[int] = []
    retained: list[str] = []
    for name in requested:
        idx = lookup.get(name.lower())
        if idx is not None:
            indices.append(idx)
            retained.append(name)
    return indices, retained


def pair_indices(ch_names: Iterable[str], pairs: Iterable[tuple[str, str]]) -> list[tuple[int, int, str]]:
    lookup = {name.lower(): i for i, name in enumerate(ch_names)}
    retained = []
    for left, right in pairs:
        li, ri = lookup.get(left.lower()), lookup.get(right.lower())
        if li is not None and ri is not None:
            retained.append((li, ri, f"{left}-{right}"))
    return retained


def time_mask(times: np.ndarray, start: float, stop: float) -> np.ndarray:
    mask = (times >= start) & (times < stop)
    if not np.any(mask):
        raise ValueError(f"No samples in time interval [{start}, {stop}).")
    return mask


def welch_psd(X: np.ndarray, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD using the paper's one-second-or-shorter segments."""
    n_times = X.shape[-1]
    nperseg = min(n_times, int(round(sfreq)))
    noverlap = nperseg // 2
    freqs, psd = signal.welch(
        X,
        fs=sfreq,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
        axis=-1,
    )
    return freqs, psd


def integrate_band(freqs: np.ndarray, psd: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    low, high = band
    mask = (freqs >= low) & (freqs < high)
    if mask.sum() == 0:
        raise ValueError(f"No PSD bins found for {band} Hz.")
    if mask.sum() == 1:
        resolution = float(np.median(np.diff(freqs))) if len(freqs) > 1 else 1.0
        return psd[..., mask].squeeze(-1) * resolution
    return np.trapezoid(psd[..., mask], freqs[mask], axis=-1)


def bandpowers(X: np.ndarray, sfreq: float, bands: dict[str, tuple[float, float]]) -> dict[str, np.ndarray]:
    freqs, psd = welch_psd(X, sfreq)
    return {name: integrate_band(freqs, psd, limits) for name, limits in bands.items()}


def butter_filter(X: np.ndarray, sfreq: float, band: tuple[float, float], order: int = 4) -> np.ndarray:
    sos = signal.butter(order, band, btype="bandpass", fs=sfreq, output="sos")
    return signal.sosfiltfilt(sos, X, axis=-1).astype(np.float32, copy=False)


def safe_log(values: np.ndarray) -> np.ndarray:
    return np.log(np.asarray(values) + EPSILON)


def feature_names(prefix: str, ch_names: Iterable[str], suffixes: Iterable[str] | None = None) -> list[str]:
    if suffixes is None:
        return [f"{prefix}:{ch}" for ch in ch_names]
    return [f"{prefix}:{ch}:{suffix}" for suffix in suffixes for ch in ch_names]
