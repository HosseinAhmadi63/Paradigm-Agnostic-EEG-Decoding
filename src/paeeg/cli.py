"""Command-line interface for the paradigm-agnostic EEG analysis pipeline."""

from __future__ import annotations

import argparse

import pandas as pd

from paeeg.config import load_config
from paeeg.data import cache_dataset
from paeeg.evaluation import (
    DEEP_MODELS,
    build_cross_dataset_summary,
    build_headline_statistics,
    build_principal_results,
    cache_deterministic_features,
    run_classical_loso,
    run_deep_loso,
)
from paeeg.plotting import (
    plot_common_heatmaps,
    plot_corrected_accuracy,
    plot_epoch_rejection,
    plot_method_ranks,
    plot_paired_differences,
    plot_principal_distributions,
    plot_specific_methods,
    plot_topomap_examples,
)
from paeeg.utils.io import ensure_dir
from paeeg.utils.logging import configure_logging
from paeeg.utils.provenance import write_provenance


def _subjects(value: str | None) -> list[int] | None:
    if not value:
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="paeeg", description="Paradigm-agnostic EEG decoding benchmark")
    parser.add_argument("--config", default="configs/paper.yaml", help="YAML experiment configuration")
    parser.add_argument("--verbose", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)

    cache = subparsers.add_parser("cache", help="Download/preprocess and cache subject-wise epochs")
    cache.add_argument("--dataset", required=True)
    cache.add_argument("--subjects", help="Comma-separated participant IDs")
    cache.add_argument("--overwrite", action="store_true")

    features = subparsers.add_parser("features", help="Extract deterministic feature blocks")
    features.add_argument("--dataset", required=True)
    features.add_argument("--subjects")
    features.add_argument("--overwrite", action="store_true")

    classical = subparsers.add_parser("classical", help="Run classical LOSO evaluation")
    classical.add_argument("--dataset", required=True)
    classical.add_argument("--subjects")
    classical.add_argument("--overwrite", action="store_true")

    deep = subparsers.add_parser("deep", help="Run deep-learning LOSO evaluation")
    deep.add_argument("--dataset", required=True)
    deep.add_argument("--model", required=True, choices=DEEP_MODELS)
    deep.add_argument("--subjects")
    deep.add_argument("--overwrite", action="store_true")

    aggregate = subparsers.add_parser("aggregate", help="Build principal tables and statistical comparisons")
    aggregate.add_argument("--datasets", help="Comma-separated names; defaults to configuration")

    figures = subparsers.add_parser("figures", help="Generate manuscript figures from results")
    figures.add_argument("--datasets", help="Comma-separated names; defaults to configuration")


    all_cmd = subparsers.add_parser("run-all", help="Run the complete paper pipeline (computationally expensive)")
    all_cmd.add_argument("--subjects", help="Optional comma-separated participant subset")
    return parser


def _aggregate(config, datasets):
    scores, summary = build_principal_results(config.paths.results_root, datasets)
    cross = build_cross_dataset_summary(summary)
    statistics = build_headline_statistics(
        scores,
        bootstrap_resamples=config.statistics.bootstrap_resamples,
        permutation_resamples=config.statistics.permutation_resamples,
        seed=config.statistics.random_seed,
    )
    summary_root = ensure_dir(config.paths.results_root / "summary")
    cross.to_csv(summary_root / "cross_dataset_summary.csv", index=False)
    statistics.to_csv(summary_root / "headline_statistics.csv", index=False)
    return scores, summary, statistics


def _figures(config, datasets):
    summary_root = config.paths.results_root / "summary"
    scores = pd.read_csv(summary_root / "principal_subject_scores.csv")
    summary = pd.read_csv(summary_root / "principal_summary.csv")
    statistics = pd.read_csv(summary_root / "headline_statistics.csv")
    figure_root = ensure_dir(config.paths.results_root / "figures")
    plot_epoch_rejection(config.paths.data_root, figure_root / "figure_2_epoch_rejection")
    plot_common_heatmaps(config.paths.results_root, figure_root / "figure_3_common_heatmaps")
    plot_specific_methods(config.paths.results_root, figure_root / "figure_4_specific_methods")
    plot_principal_distributions(scores, figure_root / "figure_5_principal_distributions")
    plot_corrected_accuracy(summary, figure_root / "figure_6_corrected_accuracy")
    plot_method_ranks(summary, figure_root / "figure_7_method_ranks")
    plot_paired_differences(statistics, figure_root / "figure_8_paired_differences")
    plot_topomap_examples(config.paths.data_root, figure_root / "figure_1_topomap_examples")


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    configure_logging(args.verbose)
    config = load_config(args.config)
    write_provenance(config, config.paths.results_root)

    if args.command == "cache":
        cache_dataset(config.paths.data_root, args.dataset, _subjects(args.subjects), overwrite=args.overwrite)
    elif args.command == "features":
        cache_deterministic_features(
            config.paths.data_root, args.dataset, _subjects(args.subjects), overwrite=args.overwrite
        )
    elif args.command == "classical":
        run_classical_loso(
            config.paths.data_root,
            config.paths.results_root,
            args.dataset,
            subjects=_subjects(args.subjects),
            select_k=config.classical.select_k,
            random_seed=config.classical.random_seed,
            n_jobs=config.classical.n_jobs,
            overwrite=args.overwrite,
        )
    elif args.command == "deep":
        run_deep_loso(
            config.paths.data_root,
            config.paths.results_root,
            args.dataset,
            args.model,
            config.deep,
            subjects=_subjects(args.subjects),
            split_seed=config.classical.random_seed,
            overwrite=args.overwrite,
        )
    elif args.command == "aggregate":
        datasets = tuple(args.datasets.split(",")) if args.datasets else config.datasets
        _aggregate(config, datasets)
    elif args.command == "figures":
        datasets = tuple(args.datasets.split(",")) if args.datasets else config.datasets
        _figures(config, datasets)
    elif args.command == "run-all":
        subjects = _subjects(args.subjects)
        for dataset in config.datasets:
            cache_dataset(config.paths.data_root, dataset, subjects)
            cache_deterministic_features(config.paths.data_root, dataset, subjects)
            run_classical_loso(
                config.paths.data_root,
                config.paths.results_root,
                dataset,
                subjects=subjects,
                select_k=config.classical.select_k,
                random_seed=config.classical.random_seed,
                n_jobs=config.classical.n_jobs,
            )
            for model in DEEP_MODELS:
                run_deep_loso(
                    config.paths.data_root,
                    config.paths.results_root,
                    dataset,
                    model,
                    config.deep,
                    subjects=subjects,
                    split_seed=config.classical.random_seed,
                )
        _aggregate(config, config.datasets)
        _figures(config, config.datasets)


if __name__ == "__main__":
    main()
