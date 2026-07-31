# Paradigm-Agnostic EEG Decoding

This repository contains the code used for the experiments and results reported in the manuscript:

> **Toward Paradigm-Agnostic EEG Decoding: Benchmarking Handcrafted and Topographic Representations Across MI, P300, and SSVEP**  
> Hossein Ahmadi, Mahnaz Siahpoosh, and Luca Mesin.

The study benchmarks common handcrafted features, paradigm-specific representations, specialized classical methods, EEGNet, EEG Conformer, and the proposed TopoSeqNet model across six public EEG datasets under subject-independent leave-one-subject-out evaluation.

## Included pipelines

- Six MOABB datasets: `Lee2019_MI`, `Cho2017`, `Lee2019_ERP`, `BI2014a`, `Lee2019_SSVEP`, and `Wang2016`
- Common temporal, spectral, complexity, and hemispheric features
- MI-specific features, CSP, and FBCSP
- ERP/P300-specific features and xDAWN-based methods
- SSVEP-specific features, CCA, and FBCCA
- sLDA, Linear SVM, RBF-SVM, and XGBoost
- TopoSeqNet, EEGNet, and EEG Conformer
- Subject-independent LOSO evaluation
- Participant-level statistics and manuscript figures

## Repository structure

```text
configs/                    Experiment configuration
scripts/                    Entry scripts for the main stages
src/paeeg/
  data/                      MOABB loading, preprocessing, rejection, and caching
  features/                  Common, MI, ERP/P300, and SSVEP features
  models/                    Classical methods and neural architectures
  topomaps/                  Topographic EEG sequence construction
  evaluation/                LOSO evaluation, aggregation, and statistics
  plotting/                  Figure-generation utilities
data/                        Dataset instructions and local cache location
results/                     Generated experiment outputs
docs/                        Implementation and result-format documentation
```

## Installation

Python 3.11 is recommended.

```bash
git clone https://github.com/HosseinAhmadi63/Paradigm-Agnostic-EEG-Decoding.git
cd Paradigm-Agnostic-EEG-Decoding
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[full]"
```

### PyCharm

Open the repository root as a project, create a Python 3.11 virtual environment, and install:

```bash
pip install -e ".[full]"
```

The scripts in `scripts/` can then be used as PyCharm run configurations. Additional guidance is available in [`docs/PYCHARM.md`](docs/PYCHARM.md).

## Running the experiments

MOABB downloads the public datasets on first use. No EEG recordings are distributed with this repository.

The following example shows the workflow for `Lee2019_MI`:

```bash
# 1. Download, preprocess, reject artifacts, and cache the dataset
paeeg --config configs/paper.yaml cache --dataset Lee2019_MI

# 2. Extract deterministic feature representations
paeeg --config configs/paper.yaml features --dataset Lee2019_MI

# 3. Run conventional and specialized classical LOSO pipelines
paeeg --config configs/paper.yaml classical --dataset Lee2019_MI

# 4. Run the deep-learning models
paeeg --config configs/paper.yaml deep --dataset Lee2019_MI --model TopoSeqNet
paeeg --config configs/paper.yaml deep --dataset Lee2019_MI --model EEGNet
paeeg --config configs/paper.yaml deep --dataset Lee2019_MI --model "EEG Conformer"
```

Repeat these stages for the six datasets listed in `configs/paper.yaml`. After the dataset-level experiments are complete, generate the cross-dataset summaries and figures:

```bash
paeeg --config configs/paper.yaml aggregate
paeeg --config configs/paper.yaml figures
```

The wrapper scripts in `scripts/` provide the same commands for users who prefer to run individual Python files directly.

## Outputs

Generated files are written under `results/` and are excluded from Git by default. They include:

```text
results/<dataset>/classical_loso.csv    Participant-level classical scores
results/<dataset>/deep/...              Deep-model scores, predictions, and histories
results/summary/                         Aggregate tables and statistical comparisons
results/figures/                         Manuscript figures
```

The result schemas are described in [`docs/RESULT_SCHEMA.md`](docs/RESULT_SCHEMA.md), and the relationship between manuscript components and source files is summarized in [`docs/PAPER_TO_CODE.md`](docs/PAPER_TO_CODE.md).

## Data

All datasets used in the study are publicly available through MOABB and their original repositories. Dataset licenses and access conditions remain those of the respective data providers. Raw EEG data and generated caches are not included in this repository.

## Citation

Citation metadata are provided in [`CITATION.cff`](CITATION.cff). The final journal citation and DOI will be added after publication.

## License

The code is released under the MIT License. The public datasets are not included and remain governed by their original licenses and terms.
