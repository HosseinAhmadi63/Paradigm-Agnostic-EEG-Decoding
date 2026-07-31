# Paper-to-code map

| Manuscript item | Implementation |
|---|---|
| Table 1: six datasets | `src/paeeg/data/registry.py` |
| Broad filtering, epoching, resampling | `src/paeeg/data/registry.py` |
| CAR and 500-µV rejection | `src/paeeg/data/cache.py` |
| Table 2: common features | `src/paeeg/features/common.py` |
| MI representations, CSP/FBCSP | `src/paeeg/features/mi.py` |
| ERP/P300 representations, xDAWN | `src/paeeg/features/erp.py` |
| SSVEP power, SNR, PLV, CCA/FBCCA | `src/paeeg/features/ssvep.py` |
| Table 4: fixed classifiers | `src/paeeg/models/classical.py` |
| Table 5: preprocessing constants | `src/paeeg/constants.py`, `src/paeeg/data/registry.py` |
| 20-ms, 32×32 topomap sequences | `src/paeeg/topomaps/projector.py` |
| Table 6: TopoSeqNet | `src/paeeg/models/toposeqnet.py` |
| Table 6: EEGNet / EEG Conformer | `src/paeeg/models/deep.py` |
| LOSO classical evaluation | `src/paeeg/evaluation/classical_loso.py` |
| LOSO neural evaluation | `src/paeeg/evaluation/deep_loso.py` |
| Chance-corrected accuracy | `src/paeeg/evaluation/metrics.py` |
| BCa CI, sign flipping, Holm, rank-biserial | `src/paeeg/evaluation/statistics.py` |
| Table 7 and cross-dataset summaries | `src/paeeg/evaluation/aggregate.py` |
| Figures 1–8 | `src/paeeg/plotting/figures.py` |
