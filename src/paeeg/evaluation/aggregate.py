"""Aggregate LOSO outputs into the principal comparison tables and statistics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from paeeg.data import get_spec
from paeeg.utils.io import ensure_dir

from .feature_store import COMMON_REPRESENTATIONS
from .metrics import chance_corrected_balanced_accuracy
from .statistics import holm_adjust, paired_summary


def _read_deep(results_root: Path, dataset: str, model: str) -> pd.DataFrame:
    path = results_root / dataset / "deep" / model.replace(" ", "_") / "loso_scores.csv"
    frame = pd.read_csv(path)
    return frame.rename(columns={"balanced_accuracy": model})[["test_subject", model]]


def _best_classical(frame: pd.DataFrame, allowed: set[str]) -> tuple[str, str, pd.DataFrame]:
    subset = frame[frame["representation"].isin(allowed)].copy()
    means = subset.groupby(["representation", "classifier"], as_index=False)["balanced_accuracy"].mean()
    winner = means.sort_values("balanced_accuracy", ascending=False).iloc[0]
    selected = subset[
        (subset["representation"] == winner["representation"])
        & (subset["classifier"] == winner["classifier"])
    ][["test_subject", "balanced_accuracy"]]
    return str(winner["representation"]), str(winner["classifier"]), selected


def build_principal_results(results_root: str | Path, datasets: list[str] | tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(results_root)
    all_subject_scores = []
    summary_rows = []
    for dataset in datasets:
        classical = pd.read_csv(root / dataset / "classical_loso.csv")
        common_rep, common_clf, common = _best_classical(classical, set(COMMON_REPRESENTATIONS))
        specific_allowed = set(classical["representation"]) - set(COMMON_REPRESENTATIONS)
        specific_rep, specific_clf, specific = _best_classical(classical, specific_allowed)
        merged = common.rename(columns={"balanced_accuracy": "Best common"})
        merged = merged.merge(specific.rename(columns={"balanced_accuracy": "Best specific/classical"}), on="test_subject")
        for model in ("EEGNet", "EEG Conformer", "TopoSeqNet"):
            merged = merged.merge(_read_deep(root, dataset, model), on="test_subject")
        merged.insert(0, "dataset", dataset)
        all_subject_scores.append(merged)
        row = {
            "dataset": dataset,
            "best_common_representation": common_rep,
            "best_common_classifier": common_clf,
            "best_specific_representation": specific_rep,
            "best_specific_classifier": specific_clf,
        }
        for column in ("Best common", "Best specific/classical", "EEGNet", "EEG Conformer", "TopoSeqNet"):
            row[f"{column}_mean"] = merged[column].mean()
            row[f"{column}_std"] = merged[column].std(ddof=1)
        summary_rows.append(row)
    subjects = pd.concat(all_subject_scores, ignore_index=True)
    summary = pd.DataFrame(summary_rows)
    ensure_dir(root / "summary")
    subjects.to_csv(root / "summary" / "principal_subject_scores.csv", index=False)
    summary.to_csv(root / "summary" / "principal_summary.csv", index=False)
    return subjects, summary


def build_cross_dataset_summary(principal_summary: pd.DataFrame) -> pd.DataFrame:
    methods = ("Best common", "Best specific/classical", "EEGNet", "EEG Conformer", "TopoSeqNet")
    rows = []
    corrected_by_dataset = []
    for _, row in principal_summary.iterrows():
        n_classes = len(get_spec(str(row["dataset"])).class_labels or get_spec(str(row["dataset"])).frequencies or ())
        corrected = {
            method: float(chance_corrected_balanced_accuracy(row[f"{method}_mean"], n_classes))
            for method in methods
        }
        corrected_by_dataset.append(corrected)
    corrected_frame = pd.DataFrame(corrected_by_dataset, index=principal_summary["dataset"])
    rank_frame = corrected_frame.rank(axis=1, ascending=False, method="average")
    for method in methods:
        rows.append(
            {
                "method": method,
                "mean_corrected_balanced_accuracy": corrected_frame[method].mean(),
                "average_rank": rank_frame[method].mean(),
                "min_rank": rank_frame[method].min(),
                "max_rank": rank_frame[method].max(),
                "wins": int((rank_frame[method] == 1).sum()),
            }
        )
    return pd.DataFrame(rows)


def build_headline_statistics(
    principal_subject_scores: pd.DataFrame,
    bootstrap_resamples: int = 10_000,
    permutation_resamples: int = 100_000,
    seed: int = 2026,
) -> pd.DataFrame:
    comparators = ("Best common", "Best specific/classical", "EEGNet", "EEG Conformer")
    rows = []
    for dataset, group in principal_subject_scores.groupby("dataset", sort=False):
        dataset_rows = []
        for index, comparator in enumerate(comparators):
            result = paired_summary(
                group["TopoSeqNet"].to_numpy(),
                group[comparator].to_numpy(),
                bootstrap_resamples=bootstrap_resamples,
                permutation_resamples=permutation_resamples,
                seed=seed + index,
            )
            result.update(dataset=dataset, comparator=comparator)
            dataset_rows.append(result)
        adjusted = holm_adjust([row["p_raw"] for row in dataset_rows])
        for row, p_holm in zip(dataset_rows, adjusted, strict=True):
            row["p_holm"] = p_holm
            rows.append(row)
    return pd.DataFrame(rows)
