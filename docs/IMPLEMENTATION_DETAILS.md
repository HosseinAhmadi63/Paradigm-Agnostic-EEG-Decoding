# Implementation details

This document records low-level choices used in the experiments reported in the manuscript. The main experiment settings are defined in `configs/paper.yaml` and `src/paeeg/constants.py`.

## PLV construction

Phase-locking value (PLV) features are computed for each valid component at `f`, `2f`, and `3f` not exceeding 45 Hz. The implementation applies a narrow fourth-order zero-phase Butterworth filter around each component, obtains instantaneous phase using the Hilbert transform, and computes the magnitude of the mean phase-difference vector. Channel-wise PLV values and posterior mean and maximum summaries are retained.

## xDAWN covariance representation

Four supervised xDAWN components are fitted within each training fold. Covariance matrices are calculated from the filtered epochs and represented by the upper triangular elements for use by the conventional classifiers.

## Topomap interpolation

Electrode positions obtained through MOABB/MNE are projected onto a two-dimensional scalp plane. Channel values are interpolated linearly onto a fixed `32 × 32` grid using Delaunay barycentric interpolation, and locations outside the scalp boundary are set to zero.

## MI relative power

For the separate mu- and beta-band representations, relative power is normalized by the combined mu-plus-beta power.

## xDAWN descriptors

The `xDAWN` representation extracts ERP window means together with P300 amplitude and latency descriptors after xDAWN filtering. The deterministic ERP concatenation is retained unchanged.

## Deep-learning random seeds

The three random seeds used for neural-network training are `11`, `29`, and `47`, as specified in `configs/paper.yaml`.

## Training-fold standardization

The global EEG mean and standard deviation are estimated using fitting participants only and then applied unchanged to the validation and held-out test participants.
