"""SSVEP spectral, PLV, CCA, and FBCCA representations."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy import signal
from sklearn.cross_decomposition import CCA

from paeeg.constants import EPSILON, FBCCA_BANKS, POSTERIOR_CHANNELS

from .common import FeatureBlock
from .utils import butter_filter, channel_indices


def parse_frequency(label: str) -> float:
    match = re.search(r"[-+]?\d*\.?\d+", str(label))
    if not match:
        raise ValueError(f"Cannot parse frequency from {label!r}")
    return float(match.group())


def valid_harmonics(frequency: float, max_frequency: float = 45.0) -> list[float]:
    return [frequency * harmonic for harmonic in (1, 2, 3) if frequency * harmonic <= max_frequency + 1e-9]


def _rfft_power(X: np.ndarray, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    n_times = X.shape[-1]
    window = signal.windows.hann(n_times, sym=False).astype(X.dtype)
    spectrum = np.fft.rfft(X * window, axis=-1)
    scale = np.square(window).sum() * sfreq
    power = np.square(np.abs(spectrum)) / max(scale, EPSILON)
    freqs = np.fft.rfftfreq(n_times, d=1.0 / sfreq)
    return freqs, power


def _nearest_bin(freqs: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(freqs - target)))


def _spectral_values(X: np.ndarray, sfreq: float, candidate_frequencies: tuple[float, ...]):
    freqs, power = _rfft_power(X, sfreq)
    fundamental: list[np.ndarray] = []
    harmonic: list[np.ndarray] = []
    snr: list[np.ndarray] = []
    descriptors: list[tuple[float, int]] = []
    for f in candidate_frequencies:
        for harmonic_idx, target in enumerate(valid_harmonics(f), start=1):
            bin_idx = _nearest_bin(freqs, target)
            value = np.log(power[..., bin_idx] + EPSILON)
            neighbours = [
                idx for idx in range(max(0, bin_idx - 5), min(power.shape[-1], bin_idx + 6))
                if abs(idx - bin_idx) >= 2
            ]
            noise = power[..., neighbours].mean(axis=-1) if neighbours else np.full_like(value, EPSILON)
            ratio = power[..., bin_idx] / (noise + EPSILON)
            descriptors.append((f, harmonic_idx))
            snr.append(np.log(ratio + EPSILON))
            (fundamental if harmonic_idx == 1 else harmonic).append(value)
    return fundamental, harmonic, snr, descriptors


def _with_summaries(columns: list[np.ndarray], prefix: str, ch_names: tuple[str, ...], descriptors: list[tuple[float, int]]) -> FeatureBlock:
    if not columns:
        return FeatureBlock(np.empty((0, 0), dtype=np.float32), tuple())
    values: list[np.ndarray] = []
    names: list[str] = []
    for column, descriptor in zip(columns, descriptors, strict=True):
        frequency, harmonic = descriptor
        values.extend([column, column.mean(axis=1, keepdims=True), column.max(axis=1, keepdims=True)])
        names.extend(f"{prefix}:f{frequency:g}:h{harmonic}:{ch}" for ch in ch_names)
        names.extend([f"{prefix}:f{frequency:g}:h{harmonic}:posterior_mean", f"{prefix}:f{frequency:g}:h{harmonic}:posterior_max"])
    return FeatureBlock(np.concatenate(values, axis=1).astype(np.float32), tuple(names))


def _plv_block(X: np.ndarray, sfreq: float, candidate_frequencies: tuple[float, ...], ch_names: tuple[str, ...]) -> FeatureBlock:
    n_times = X.shape[-1]
    times = np.arange(n_times) / sfreq
    values: list[np.ndarray] = []
    names: list[str] = []
    nyquist = sfreq / 2.0
    for f in candidate_frequencies:
        for harmonic_idx, target in enumerate(valid_harmonics(f), start=1):
            width = min(1.0, max(0.35, target * 0.04))
            low = max(0.5, target - width)
            high = min(45.0, nyquist - 0.1, target + width)
            filtered = butter_filter(X, sfreq, (low, high))
            analytic_phase = np.angle(signal.hilbert(filtered, axis=-1))
            reference_phase = 2.0 * np.pi * target * times
            plv = np.abs(np.mean(np.exp(1j * (analytic_phase - reference_phase)), axis=-1))
            values.extend([plv, plv.mean(axis=1, keepdims=True), plv.max(axis=1, keepdims=True)])
            names.extend(f"plv:f{f:g}:h{harmonic_idx}:{ch}" for ch in ch_names)
            names.extend([f"plv:f{f:g}:h{harmonic_idx}:posterior_mean", f"plv:f{f:g}:h{harmonic_idx}:posterior_max"])
    return FeatureBlock(np.concatenate(values, axis=1).astype(np.float32), tuple(names))


def extract_ssvep_features(
    X: np.ndarray,
    sfreq: float,
    ch_names: tuple[str, ...],
    candidate_frequencies: tuple[float, ...],
) -> dict[str, FeatureBlock]:
    posterior_idx, posterior_names = channel_indices(ch_names, POSTERIOR_CHANNELS)
    if not posterior_idx:
        raise ValueError("No posterior channels are available for SSVEP features.")
    posterior = X[:, posterior_idx]
    fundamental, harmonic, snr, descriptors = _spectral_values(posterior, sfreq, candidate_frequencies)
    fundamental_desc = [d for d in descriptors if d[1] == 1]
    harmonic_desc = [d for d in descriptors if d[1] > 1]
    fundamental_block = _with_summaries(fundamental, "fundamental_power", tuple(posterior_names), fundamental_desc)
    harmonic_block = _with_summaries(harmonic, "harmonic_power", tuple(posterior_names), harmonic_desc)
    combined = FeatureBlock(
        np.concatenate([fundamental_block.values, harmonic_block.values], axis=1),
        fundamental_block.names + harmonic_block.names,
    )
    snr_block = _with_summaries(snr, "narrowband_snr", tuple(posterior_names), descriptors)
    plv_block = _plv_block(posterior, sfreq, candidate_frequencies, tuple(posterior_names))
    specific = FeatureBlock(
        np.concatenate([combined.values, snr_block.values, plv_block.values], axis=1),
        combined.names + snr_block.names + plv_block.names,
    )
    return {
        "Fundamental power": fundamental_block,
        "Harmonic power": harmonic_block,
        "Fundamental + harmonics": combined,
        "Narrowband SNR": snr_block,
        "PLV": plv_block,
        "SSVEP_specific_all": specific,
    }


def _reference_matrix(frequency: float, sfreq: float, n_times: int, n_harmonics: int = 3) -> np.ndarray:
    t = np.arange(n_times, dtype=np.float64) / sfreq
    components = []
    for harmonic in range(1, n_harmonics + 1):
        components.append(np.sin(2.0 * np.pi * harmonic * frequency * t))
        components.append(np.cos(2.0 * np.pi * harmonic * frequency * t))
    return np.column_stack(components)


def cca_scores(X: np.ndarray, sfreq: float, candidate_frequencies: tuple[float, ...], n_harmonics: int = 3) -> np.ndarray:
    scores = np.empty((X.shape[0], len(candidate_frequencies)), dtype=np.float32)
    references = [_reference_matrix(f, sfreq, X.shape[-1], n_harmonics) for f in candidate_frequencies]
    for epoch_idx, epoch in enumerate(X):
        epoch_t = epoch.T
        for frequency_idx, reference in enumerate(references):
            model = CCA(n_components=1, max_iter=1000, scale=False)
            x_c, y_c = model.fit_transform(epoch_t, reference)
            corr = np.corrcoef(x_c[:, 0], y_c[:, 0])[0, 1]
            scores[epoch_idx, frequency_idx] = 0.0 if not np.isfinite(corr) else abs(float(corr))
    return scores


def fbcca_scores(X: np.ndarray, sfreq: float, candidate_frequencies: tuple[float, ...]) -> np.ndarray:
    weights = np.asarray([(index + 1) ** -1.25 + 0.25 for index in range(len(FBCCA_BANKS))], dtype=np.float64)
    weights /= weights.sum()
    combined = np.zeros((X.shape[0], len(candidate_frequencies)), dtype=np.float64)
    for weight, band in zip(weights, FBCCA_BANKS, strict=True):
        filtered = butter_filter(X, sfreq, band)
        combined += weight * np.square(cca_scores(filtered, sfreq, candidate_frequencies))
    return combined.astype(np.float32)


@dataclass
class DirectFrequencyRecognizer:
    method: str
    sfreq: float
    frequencies: tuple[float, ...]

    def scores(self, X: np.ndarray) -> np.ndarray:
        if self.method == "CCA":
            return cca_scores(X, self.sfreq, self.frequencies)
        if self.method == "FBCCA":
            return fbcca_scores(X, self.sfreq, self.frequencies)
        raise ValueError(self.method)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.scores(X), axis=1)
