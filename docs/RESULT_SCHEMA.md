# Result files

## `classical_loso.csv`

One row per dataset, representation, classifier, and held-out participant:

- `dataset`
- `representation`
- `classifier`
- `test_subject`
- `balanced_accuracy`

## `deep/<model>/loso_scores.csv`

- `dataset`
- `model`
- `test_subject`
- `balanced_accuracy`

Each fold also stores averaged test probabilities and training histories.

## `summary/principal_subject_scores.csv`

Paired participant-level scores for the five headline methods.

## `summary/principal_summary.csv`

Dataset-level means and standard deviations, plus the selected common and specific/classical pipelines.

## `summary/cross_dataset_summary.csv`

Mean chance-corrected balanced accuracy, average rank, rank range, and wins.

## `summary/headline_statistics.csv`

Mean paired difference, BCa interval, raw and Holm-adjusted sign-flip p-values, rank-biserial effect size, and sample size.

## `provenance.json`

Resolved configuration, Python/platform information, Git commit, and installed scientific-package versions.
