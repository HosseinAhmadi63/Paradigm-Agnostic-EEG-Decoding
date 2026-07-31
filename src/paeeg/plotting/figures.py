"""Manuscript-oriented figure generation from cached outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paeeg.data import get_spec, list_cached_subjects, load_cached_subject
from paeeg.evaluation.feature_store import COMMON_REPRESENTATIONS
from paeeg.evaluation.metrics import chance_corrected_balanced_accuracy
from paeeg.topomaps import TopomapProjector
from paeeg.utils.io import ensure_dir, load_json


DATASET_ORDER = ("Lee2019_MI", "Cho2017", "Lee2019_ERP", "BI2014a", "Lee2019_SSVEP", "Wang2016")
METHOD_ORDER = ("Best common", "Best specific/classical", "EEGNet", "EEG Conformer", "TopoSeqNet")


def _save(fig, output: Path) -> None:
    ensure_dir(output.parent)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_epoch_rejection(cache_root: str | Path, output: str | Path) -> None:
    labels, rejected, annotations = [], [], []
    for dataset in DATASET_ORDER:
        total = retained = 0
        for subject in list_cached_subjects(cache_root, dataset):
            meta = load_json(Path(cache_root) / dataset / f"subject_{subject:03d}" / "metadata.json")
            total += int(meta["total_epochs"])
            retained += int(meta["retained_epochs"])
        percentage = 100.0 * (total - retained) / total
        labels.append(dataset.replace("_", " "))
        rejected.append(percentage)
        annotations.append(f"{percentage:.1f}% rejected; {100-percentage:.1f}% retained (n={retained:,})")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.barh(labels, rejected)
    ax.invert_yaxis()
    ax.set_xlabel("Rejected epochs (%)")
    for bar, text in zip(bars, annotations, strict=True):
        ax.text(bar.get_width() + 0.03, bar.get_y() + bar.get_height() / 2, text, va="center", fontsize=8)
    _save(fig, Path(output))


def plot_common_heatmaps(results_root: str | Path, output: str | Path) -> None:
    classifiers = ("sLDA", "Linear SVM", "RBF-SVM", "XGBoost")
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    image = None
    for ax, dataset in zip(axes.ravel(), DATASET_ORDER, strict=True):
        frame = pd.read_csv(Path(results_root) / dataset / "classical_loso.csv")
        frame = frame[frame["representation"].isin(COMMON_REPRESENTATIONS)]
        means = frame.groupby(["representation", "classifier"])["balanced_accuracy"].mean().unstack()
        means = means.reindex(index=COMMON_REPRESENTATIONS, columns=classifiers)
        image = ax.imshow(means.to_numpy(), aspect="auto", vmin=0.0, vmax=1.0)
        ax.set_title(dataset.replace("_", " "))
        ax.set_xticks(range(len(classifiers)), classifiers, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(COMMON_REPRESENTATIONS)), COMMON_REPRESENTATIONS, fontsize=7)
        for row in range(means.shape[0]):
            for col in range(means.shape[1]):
                ax.text(col, row, f"{means.iloc[row, col]:.3f}", ha="center", va="center", fontsize=6)
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), label="Mean LOSO balanced accuracy", shrink=0.8)
    _save(fig, Path(output))


def plot_specific_methods(results_root: str | Path, output: str | Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    for ax, dataset in zip(axes.ravel(), DATASET_ORDER, strict=True):
        frame = pd.read_csv(Path(results_root) / dataset / "classical_loso.csv")
        specific = frame[~frame["representation"].isin(COMMON_REPRESENTATIONS)].copy()
        means = specific.groupby(["representation", "classifier"], as_index=False)["balanced_accuracy"].mean()
        winners = means.loc[means.groupby("representation")["balanced_accuracy"].idxmax()].sort_values("balanced_accuracy")
        ax.barh(winners["representation"], winners["balanced_accuracy"])
        chance = 1.0 / len(get_spec(dataset).class_labels or get_spec(dataset).frequencies or ())
        ax.axvline(chance, linestyle="--", linewidth=1)
        ax.set_xlim(max(0.0, chance - 0.1), 1.0)
        ax.set_title(dataset.replace("_", " "))
        ax.set_xlabel("Best mean LOSO balanced accuracy")
        ax.tick_params(axis="y", labelsize=7)
        for y, row in enumerate(winners.itertuples()):
            ax.text(row.balanced_accuracy + 0.005, y, f"{row.balanced_accuracy:.3f} ({row.classifier})", va="center", fontsize=6)
    _save(fig, Path(output))


def plot_principal_distributions(principal_scores: pd.DataFrame, output: str | Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    for ax, dataset in zip(axes.ravel(), DATASET_ORDER, strict=True):
        group = principal_scores[principal_scores["dataset"] == dataset]
        values = [group[method].to_numpy() for method in METHOD_ORDER]
        ax.boxplot(values, tick_labels=["Best\ncommon", "Best\nspecific", "EEGNet", "Conformer", "TopoSeqNet"], showmeans=True)
        chance = 1.0 / len(get_spec(dataset).class_labels or get_spec(dataset).frequencies or ())
        ax.axhline(chance, linestyle="--", linewidth=1)
        ax.set_ylim(0.0, 1.02)
        ax.set_title(dataset.replace("_", " "))
        ax.set_ylabel("Balanced accuracy")
        ax.tick_params(axis="x", labelsize=7)
    _save(fig, Path(output))


def plot_corrected_accuracy(principal_summary: pd.DataFrame, output: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(principal_summary))
    for method in METHOD_ORDER:
        values = []
        for _, row in principal_summary.iterrows():
            spec = get_spec(str(row["dataset"]))
            n_classes = len(spec.class_labels or spec.frequencies or ())
            values.append(chance_corrected_balanced_accuracy(row[f"{method}_mean"], n_classes))
        ax.plot(x, values, marker="o", label=f"{method} (mean={np.mean(values):.3f})")
    ax.set_xticks(x, [name.replace("_", " ") for name in principal_summary["dataset"]], rotation=30, ha="right")
    ax.set_ylabel("Chance-corrected balanced accuracy")
    ax.legend(fontsize=8)
    _save(fig, Path(output))


def plot_method_ranks(principal_summary: pd.DataFrame, output: str | Path) -> None:
    values = principal_summary[[f"{method}_mean" for method in METHOD_ORDER]].copy()
    values.columns = METHOD_ORDER
    ranks = values.rank(axis=1, ascending=False, method="average")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = np.arange(len(METHOD_ORDER))
    for index, method in enumerate(METHOD_ORDER):
        method_ranks = ranks[method]
        ax.hlines(index, method_ranks.min(), method_ranks.max(), linewidth=3)
        ax.plot(method_ranks.mean(), index, marker="D")
        ax.text(method_ranks.max() + 0.08, index, f"mean={method_ranks.mean():.2f}; wins={(method_ranks == 1).sum()}", va="center", fontsize=8)
    ax.set_yticks(y, METHOD_ORDER)
    ax.set_xlim(0.8, 5.8)
    ax.invert_yaxis()
    ax.set_xlabel("Within-dataset rank (lower is better)")
    _save(fig, Path(output))


def plot_paired_differences(statistics: pd.DataFrame, output: str | Path) -> None:
    comparators = ("Best common", "Best specific/classical", "EEGNet", "EEG Conformer")
    fig, axes = plt.subplots(4, 1, figsize=(9, 10), constrained_layout=True)
    for ax, comparator in zip(axes, comparators, strict=True):
        subset = statistics[statistics["comparator"] == comparator].set_index("dataset").reindex(DATASET_ORDER)
        y = np.arange(len(DATASET_ORDER))
        mean = subset["mean_difference"].to_numpy()
        low = subset["ci_low"].to_numpy()
        high = subset["ci_high"].to_numpy()
        ax.errorbar(mean, y, xerr=np.vstack([mean - low, high - mean]), fmt="o", capsize=3)
        ax.axvline(0.0, linewidth=1)
        ax.set_yticks(y, [name.replace("_", " ") for name in DATASET_ORDER], fontsize=7)
        ax.set_title(comparator)
        ax.set_xlabel("Δ balanced accuracy (TopoSeqNet - comparator)")
        for yi, p in zip(y, subset["p_holm"], strict=True):
            ax.text(ax.get_xlim()[1], yi, f"pH={p:.3g}", ha="right", va="center", fontsize=7)
    _save(fig, Path(output))


def _nearest_topomap_frame(data, projector: TopomapProjector, requested_time: float) -> tuple[int, float]:
    """Return the 20-ms frame whose centre is closest to ``requested_time``."""
    n_frames = data.X.shape[-1] // projector.frame_samples
    starts = np.arange(n_frames) * projector.frame_samples
    centres = data.times[starts] + (projector.frame_samples - 1) / (2.0 * data.sfreq)
    index = int(np.argmin(np.abs(centres - requested_time)))
    return index, float(centres[index])


def plot_topomap_examples(cache_root: str | Path, output: str | Path, seed: int = 2026) -> None:
    """Generate the two-row, six-column representative-map figure."""
    display_times = {
        "Lee2019_MI": 1.5,
        "Cho2017": 1.5,
        "Lee2019_ERP": 0.35,
        "BI2014a": 0.35,
        "Lee2019_SSVEP": 2.0,
        "Wang2016": 2.0,
    }
    fig = plt.figure(figsize=(17.0, 6.0), constrained_layout=True)
    grid = fig.add_gridspec(3, 6, height_ratios=(1.0, 1.0, 0.07))
    rng = np.random.default_rng(seed)

    for column, dataset in enumerate(DATASET_ORDER):
        cached = list_cached_subjects(cache_root, dataset)
        if not cached:
            raise FileNotFoundError(f"No cached subjects for {dataset}.")
        data = load_cached_subject(cache_root, dataset, cached[0])
        projector = TopomapProjector(data.positions_3d)
        frame_index, actual_time = _nearest_topomap_frame(data, projector, display_times[dataset])
        if get_spec(dataset).paradigm == "erp":
            class_indices = (1, 0)  # target, non-target
        else:
            class_indices = (0, len(data.label_names) - 1)

        map_items: list[tuple[np.ndarray, int, str]] = []
        for row, class_index in enumerate(class_indices):
            indices = np.flatnonzero(np.asarray(data.y) == class_index)
            n_epochs = min(6 if dataset == "Wang2016" else 10, len(indices))
            selected = np.sort(rng.choice(indices, size=n_epochs, replace=False))
            maps_uv = np.stack(
                [projector.transform_epoch(np.asarray(data.X[index]))[frame_index, 0] * 1e6 for index in selected]
            )
            raw_label = str(data.label_names[class_index])
            if get_spec(dataset).paradigm == "mi":
                label = raw_label.replace("_", " ").title()
            elif get_spec(dataset).paradigm == "erp":
                label = raw_label.replace("NonTarget", "Non-target")
            else:
                label = f"{float(raw_label):g} Hz"
            map_items.append((maps_uv.mean(axis=0), n_epochs, label))

        limit = max(float(np.max(np.abs(item[0]))) for item in map_items)
        image = None
        for row, (mean_map, n_epochs, label) in enumerate(map_items):
            ax = fig.add_subplot(grid[row, column])
            image = ax.imshow(
                mean_map,
                origin="lower",
                extent=(-1, 1, -1, 1),
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
                interpolation="bilinear",
            )
            valid = np.isfinite(projector.positions_2d).all(axis=1)
            ax.scatter(
                projector.positions_2d[valid, 0],
                projector.positions_2d[valid, 1],
                s=5,
                c="black",
                linewidths=0,
            )
            circle = plt.Circle((0, 0), 1.0, fill=False, linewidth=0.8, color="black")
            ax.add_patch(circle)
            ax.set_xlim(-1.03, 1.03)
            ax.set_ylim(-1.03, 1.03)
            ax.set_aspect("equal")
            ax.axis("off")
            dataset_title = dataset.replace("_", " ") + "\n" if row == 0 else ""
            ax.set_title(
                f"{dataset_title}{label} | $t={actual_time:.3f}$ s | $n={n_epochs}$",
                fontsize=7.5,
                pad=4,
            )
        cax = fig.add_subplot(grid[2, column])
        if image is not None:
            cbar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=(-limit, 0.0, limit))
            cbar.ax.tick_params(labelsize=6, length=2, pad=1)
            cbar.set_label("Amplitude ($\\mu$V)", fontsize=6, labelpad=1)

    _save(fig, Path(output))

