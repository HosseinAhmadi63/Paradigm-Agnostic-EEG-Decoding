"""Motor-imagery feature blocks and supervised CSP/FBCSP transformers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from paeeg.constants import EPSILON, FBCSP_BANDS, MI_BANDS, MOTOR_CHANNELS, MOTOR_PAIRS

from .common import FeatureBlock
from .utils import bandpowers, butter_filter, channel_indices, pair_indices, safe_log, time_mask


def extract_mi_features(
    X: np.ndarray,
    sfreq: float,
    times: np.ndarray,
    ch_names: tuple[str, ...],
) -> dict[str, FeatureBlock]:
    indices, retained_channels = channel_indices(ch_names, MOTOR_CHANNELS)
    if not indices:
        raise ValueError("No predefined motor-region channels are available.")
    motor = X[:, indices]
    powers = bandpowers(motor, sfreq, MI_BANDS)
    total = powers["mu"] + powers["beta"]

    single_blocks: dict[str, FeatureBlock] = {}
    for label, key in (("Mu-band power", "mu"), ("Beta-band power", "beta")):
        absolute = safe_log(powers[key])
        relative = powers[key] / (total + EPSILON)
        values = np.concatenate([absolute, relative], axis=1).astype(np.float32)
        names = tuple(
            [f"{key}:log_power:{ch}" for ch in retained_channels]
            + [f"{key}:relative_power:{ch}" for ch in retained_channels]
        )
        single_blocks[label] = FeatureBlock(values, names)

    mu_beta = FeatureBlock(
        np.concatenate([single_blocks["Mu-band power"].values, single_blocks["Beta-band power"].values], axis=1),
        single_blocks["Mu-band power"].names + single_blocks["Beta-band power"].names,
    )

    early = time_mask(times, 0.0, 0.5)
    late = times >= 0.5
    erd_columns: list[np.ndarray] = []
    erd_names: list[str] = []
    for band_name, limits in MI_BANDS.items():
        early_power = bandpowers(motor[..., early], sfreq, {band_name: limits})[band_name]
        late_power = bandpowers(motor[..., late], sfreq, {band_name: limits})[band_name]
        contrast = safe_log(late_power) - safe_log(early_power)
        erd_columns.append(contrast)
        erd_names.extend(f"erd_proxy:{band_name}:{ch}" for ch in retained_channels)
    erd = FeatureBlock(np.concatenate(erd_columns, axis=1).astype(np.float32), tuple(erd_names))

    all_powers = bandpowers(X, sfreq, MI_BANDS)
    available_pairs = pair_indices(ch_names, MOTOR_PAIRS)
    asym_columns: list[np.ndarray] = []
    asym_names: list[str] = []
    for band_name in MI_BANDS:
        log_values = safe_log(all_powers[band_name])
        for left, right, pair_name in available_pairs:
            asym_columns.append(log_values[:, left] - log_values[:, right])
            asym_names.append(f"sensorimotor_asymmetry:{band_name}:{pair_name}")
    asym = FeatureBlock(
        np.column_stack(asym_columns).astype(np.float32) if asym_columns else np.empty((X.shape[0], 0), dtype=np.float32),
        tuple(asym_names),
    )

    specific = FeatureBlock(
        np.concatenate([mu_beta.values, asym.values, erd.values], axis=1),
        mu_beta.names + asym.names + erd.names,
    )
    return {
        **single_blocks,
        "Mu+beta bandpower": mu_beta,
        "ERD/ERS": erd,
        "Sensorimotor asymmetry": asym,
        "MI_specific_all": specific,
    }


@dataclass
class CSPTransformer:
    band: tuple[float, float] = (8.0, 30.0)
    n_components: int = 4

    def fit(self, X: np.ndarray, y: np.ndarray, sfreq: float):
        from mne.decoding import CSP

        self.sfreq_ = float(sfreq)
        self.csp_ = CSP(
            n_components=self.n_components,
            reg="ledoit_wolf",
            log=True,
            cov_est="concat",
            transform_into="average_power",
            norm_trace=False,
        )
        self.csp_.fit(butter_filter(X, sfreq, self.band), y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.csp_.transform(butter_filter(X, self.sfreq_, self.band)), dtype=np.float32)


@dataclass
class FBCSPTransformer:
    bands: tuple[tuple[float, float], ...] = tuple(FBCSP_BANDS)
    n_components: int = 4

    def fit(self, X: np.ndarray, y: np.ndarray, sfreq: float):
        self.sfreq_ = float(sfreq)
        self.models_ = []
        for band in self.bands:
            model = CSPTransformer(band=band, n_components=self.n_components).fit(X, y, sfreq)
            self.models_.append(model)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.concatenate([model.transform(X) for model in self.models_], axis=1).astype(np.float32)
