"""ERP/P300 deterministic and xDAWN-derived representations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from paeeg.constants import CENTROPARIETAL_CHANNELS, ERP_WINDOWS, N200_WINDOW, P200_WINDOW, P300_WINDOWS

from .common import FeatureBlock
from .utils import butter_filter, channel_indices, time_mask


def _peak_amplitude(X: np.ndarray, times: np.ndarray, window: tuple[float, float], positive: bool) -> tuple[np.ndarray, np.ndarray]:
    mask = time_mask(times, *window)
    segment = X[..., mask]
    local_times = times[mask]
    if positive:
        indices = np.argmax(segment, axis=-1)
        amplitude = np.max(segment, axis=-1)
    else:
        indices = np.argmin(segment, axis=-1)
        amplitude = np.min(segment, axis=-1)
    latency = local_times[indices]
    return amplitude, latency


def _p300_blocks(X: np.ndarray, times: np.ndarray, ch_names: tuple[str, ...]) -> tuple[FeatureBlock, FeatureBlock]:
    cp_indices, _ = channel_indices(ch_names, CENTROPARIETAL_CHANNELS)
    amp_parts: list[np.ndarray] = []
    lat_parts: list[np.ndarray] = []
    amp_names: list[str] = []
    lat_names: list[str] = []
    for idx, window in enumerate(P300_WINDOWS, start=1):
        amplitude, latency = _peak_amplitude(X, times, window, positive=True)
        amp_parts.append(amplitude)
        lat_parts.append(latency)
        amp_names.extend(f"p300_amp_w{idx}:{ch}" for ch in ch_names)
        lat_names.extend(f"p300_latency_w{idx}:{ch}" for ch in ch_names)
        if cp_indices:
            cp_amp = amplitude[:, cp_indices]
            amp_parts.extend([
                cp_amp.mean(axis=1, keepdims=True),
                cp_amp.max(axis=1, keepdims=True),
                cp_amp.std(axis=1, ddof=1, keepdims=True),
            ])
            amp_names.extend([f"p300_cp_mean_w{idx}", f"p300_cp_max_w{idx}", f"p300_cp_spatial_std_w{idx}"])
            # Latency of the strongest centro-parietal positive peak.
            strongest = np.argmax(cp_amp, axis=1)
            cp_latency = latency[:, cp_indices][np.arange(len(X)), strongest][:, None]
            lat_parts.append(cp_latency)
            lat_names.append(f"p300_cp_peak_latency_w{idx}")
    return (
        FeatureBlock(np.concatenate(amp_parts, axis=1).astype(np.float32), tuple(amp_names)),
        FeatureBlock(np.concatenate(lat_parts, axis=1).astype(np.float32), tuple(lat_names)),
    )


def extract_erp_features(X: np.ndarray, times: np.ndarray, ch_names: tuple[str, ...]) -> dict[str, FeatureBlock]:
    means = []
    mean_names = []
    for idx, window in enumerate(ERP_WINDOWS, start=1):
        value = X[..., time_mask(times, *window)].mean(axis=-1)
        means.append(value)
        mean_names.extend(f"erp_mean_w{idx}:{ch}" for ch in ch_names)
    window_means = FeatureBlock(np.concatenate(means, axis=1).astype(np.float32), tuple(mean_names))

    p200_amp, _ = _peak_amplitude(X, times, P200_WINDOW, positive=True)
    n200_amp, _ = _peak_amplitude(X, times, N200_WINDOW, positive=False)
    p200 = FeatureBlock(p200_amp.astype(np.float32), tuple(f"p200_amp:{ch}" for ch in ch_names))
    n200 = FeatureBlock(n200_amp.astype(np.float32), tuple(f"n200_amp:{ch}" for ch in ch_names))
    p300_amp, p300_latency = _p300_blocks(X, times, ch_names)

    specific = FeatureBlock(
        np.concatenate([window_means.values, p200.values, n200.values, p300_amp.values, p300_latency.values], axis=1),
        window_means.names + p200.names + n200.names + p300_amp.names + p300_latency.names,
    )
    return {
        "ERP window means": window_means,
        "P200 amplitude": p200,
        "N200 amplitude": n200,
        "P300 amplitude": p300_amp,
        "P300 latency": p300_latency,
        "ERP_specific_all": specific,
    }


def _ledoit_wolf_from_moments(
    xtx: np.ndarray,
    x2tx2: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    """Ledoit--Wolf covariance from centered streaming moments.

    This follows the shrinkage equations used by scikit-learn while avoiding
    materialization of every epoch-time sample in one matrix.
    """
    n_features = xtx.shape[0]
    empirical = xtx / n_samples
    empirical_trace = np.diag(empirical)
    mu = float(empirical_trace.sum() / n_features)
    delta_ = float(np.square(xtx).sum() / (n_samples**2))
    beta_ = float(x2tx2.sum())
    beta = (beta_ / n_samples - delta_) / (n_features * n_samples)
    delta = (delta_ - 2.0 * mu * empirical_trace.sum() + n_features * mu**2) / n_features
    if delta <= np.finfo(float).eps:
        shrinkage = 0.0
    else:
        shrinkage = max(0.0, min(beta, delta)) / delta
    return (1.0 - shrinkage) * empirical + shrinkage * mu * np.eye(n_features)


def _in_memory_ledoit_wolf(samples: np.ndarray) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float64)
    centered = samples - samples.mean(axis=0, keepdims=True)
    xtx = centered.T @ centered
    squared = np.square(centered)
    x2tx2 = squared.T @ squared
    return _ledoit_wolf_from_moments(xtx, x2tx2, len(centered))


@dataclass
class XdawnTransformer:
    """Memory-conscious four-filter target xDAWN implementation.

    The target-class prototype covariance is contrasted with the global signal
    covariance through a generalized eigendecomposition.  Both covariances use
    Ledoit--Wolf shrinkage.  The implementation exposes exactly four filters,
    matching the manuscript description.
    """

    n_components: int = 4
    mode: str = "features"  # features | covariance
    band: tuple[float, float] = (0.5, 20.0)
    target_class: int = 1
    chunk_epochs: int = 256

    def _filtered_chunks(self, arrays: list[np.ndarray]):
        for array in arrays:
            for start in range(0, len(array), self.chunk_epochs):
                yield butter_filter(
                    np.asarray(array[start : start + self.chunk_epochs]),
                    self.sfreq_,
                    self.band,
                )

    def fit_subjects(
        self,
        X_subjects: list[np.ndarray],
        y_subjects: list[np.ndarray],
        sfreq: float,
        times: np.ndarray,
        ch_names: tuple[str, ...],
    ):
        from scipy.linalg import eigh

        if not X_subjects:
            raise ValueError("At least one training subject is required for xDAWN.")
        self.sfreq_ = float(sfreq)
        self.times_ = np.asarray(times)
        self.ch_names_ = tuple(ch_names)
        n_channels = X_subjects[0].shape[1]
        n_times = X_subjects[0].shape[2]

        sample_sum = np.zeros(n_channels, dtype=np.float64)
        target_sum = np.zeros((n_channels, n_times), dtype=np.float64)
        n_samples = 0
        n_targets = 0
        for X, y in zip(X_subjects, y_subjects, strict=True):
            y = np.asarray(y)
            for start in range(0, len(X), self.chunk_epochs):
                stop = start + self.chunk_epochs
                chunk = butter_filter(np.asarray(X[start:stop]), self.sfreq_, self.band).astype(np.float64)
                sample_sum += chunk.sum(axis=(0, 2))
                n_samples += chunk.shape[0] * chunk.shape[2]
                local_y = y[start:stop]
                target_mask = local_y == self.target_class
                if np.any(target_mask):
                    target_sum += chunk[target_mask].sum(axis=0)
                    n_targets += int(target_mask.sum())
        if n_targets == 0:
            raise ValueError(f"No target-class ({self.target_class}) epochs were found for xDAWN.")
        sample_mean = sample_sum / n_samples
        prototype = target_sum / n_targets

        xtx = np.zeros((n_channels, n_channels), dtype=np.float64)
        x2tx2 = np.zeros_like(xtx)
        for chunk in self._filtered_chunks(X_subjects):
            flat = np.transpose(chunk, (0, 2, 1)).reshape(-1, n_channels).astype(np.float64)
            flat -= sample_mean
            xtx += flat.T @ flat
            squared = np.square(flat)
            x2tx2 += squared.T @ squared

        signal_cov = _ledoit_wolf_from_moments(xtx, x2tx2, n_samples)
        prototype_cov = _in_memory_ledoit_wolf(prototype.T)
        regularizer = np.finfo(np.float64).eps * max(1.0, np.trace(signal_cov) / n_channels)
        eigenvalues, eigenvectors = eigh(
            prototype_cov,
            signal_cov + regularizer * np.eye(n_channels),
            check_finite=False,
        )
        order = np.argsort(eigenvalues)[::-1]
        selected = eigenvectors[:, order[: self.n_components]]
        selected /= np.maximum(np.linalg.norm(selected, axis=0, keepdims=True), np.finfo(float).eps)
        self.filters_ = selected.T.astype(np.float64)
        return self

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sfreq: float,
        times: np.ndarray,
        ch_names: tuple[str, ...],
    ):
        return self.fit_subjects([X], [y], sfreq, times, ch_names)

    def _filtered(self, X: np.ndarray) -> np.ndarray:
        filtered = butter_filter(X, self.sfreq_, self.band)
        return np.einsum("kc,ect->ekt", self.filters_, filtered, optimize=True).astype(np.float32)

    def transform(self, X: np.ndarray) -> np.ndarray:
        filtered = self._filtered(X)
        if self.mode == "covariance":
            centred = filtered - filtered.mean(axis=-1, keepdims=True)
            cov = centred @ np.swapaxes(centred, -1, -2) / max(1, filtered.shape[-1] - 1)
            rows, cols = np.triu_indices(cov.shape[1])
            return cov[:, rows, cols].astype(np.float32)
        component_names = tuple(f"xdawn_{i + 1}" for i in range(filtered.shape[1]))
        blocks = extract_erp_features(filtered, self.times_, component_names)
        selected = [blocks["ERP window means"], blocks["P300 amplitude"], blocks["P300 latency"]]
        return np.concatenate([block.values for block in selected], axis=1).astype(np.float32)

