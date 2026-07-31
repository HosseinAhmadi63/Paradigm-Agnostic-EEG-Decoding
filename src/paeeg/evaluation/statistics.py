"""Participant-level bootstrap, permutation, multiplicity, and effect-size analyses."""

from __future__ import annotations

import itertools

import numpy as np
from scipy import stats


def bca_mean_ci(differences: np.ndarray, confidence_level: float = 0.95, n_resamples: int = 10_000, seed: int = 2026) -> tuple[float, float]:
    values = np.asarray(differences, dtype=float)
    result = stats.bootstrap(
        (values,),
        np.mean,
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        method="BCa",
        random_state=np.random.default_rng(seed),
        vectorized=False,
    )
    return float(result.confidence_interval.low), float(result.confidence_interval.high)


def sign_flip_pvalue(differences: np.ndarray, n_resamples: int = 100_000, seed: int = 2026) -> float:
    values = np.asarray(differences, dtype=float)
    observed = abs(float(values.mean()))
    n = len(values)
    total_exact = 2**n
    if total_exact <= n_resamples:
        means = []
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            means.append(abs(float(np.mean(values * np.asarray(signs)))))
        distribution = np.asarray(means)
        return float(np.mean(distribution >= observed - np.finfo(float).eps))
    rng = np.random.default_rng(seed)
    exceed = 0
    chunk_size = 10_000
    completed = 0
    while completed < n_resamples:
        current = min(chunk_size, n_resamples - completed)
        signs = rng.choice((-1.0, 1.0), size=(current, n))
        permuted = np.abs(np.mean(signs * values, axis=1))
        exceed += int(np.sum(permuted >= observed - np.finfo(float).eps))
        completed += current
    return float((exceed + 1) / (n_resamples + 1))


def holm_adjust(pvalues: list[float]) -> list[float]:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * p[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def rank_biserial(differences: np.ndarray) -> float:
    values = np.asarray(differences, dtype=float)
    nonzero = values[values != 0]
    if len(nonzero) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nonzero), method="average")
    positive = ranks[nonzero > 0].sum()
    negative = ranks[nonzero < 0].sum()
    return float((positive - negative) / (positive + negative))


def paired_summary(
    toposeqnet: np.ndarray,
    comparator: np.ndarray,
    bootstrap_resamples: int = 10_000,
    permutation_resamples: int = 100_000,
    seed: int = 2026,
) -> dict[str, float]:
    differences = np.asarray(toposeqnet, dtype=float) - np.asarray(comparator, dtype=float)
    low, high = bca_mean_ci(differences, n_resamples=bootstrap_resamples, seed=seed)
    return {
        "mean_difference": float(differences.mean()),
        "ci_low": low,
        "ci_high": high,
        "p_raw": sign_flip_pvalue(differences, n_resamples=permutation_resamples, seed=seed),
        "rank_biserial": rank_biserial(differences),
        "n": int(len(differences)),
    }
