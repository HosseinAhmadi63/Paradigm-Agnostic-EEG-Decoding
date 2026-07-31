"""Project-wide constants matching the manuscript."""

from __future__ import annotations

EPSILON = 1e-12
TARGET_SFREQ = 250.0
ARTIFACT_PTP_UV = 500.0
TOPOMAP_FRAME_SAMPLES = 5
TOPOMAP_GRID_SIZE = 32

COMMON_BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 40.0),
}

MOTOR_CHANNELS = [
    "FC1", "FC2", "FC3", "FC4", "FC5", "FC6", "FCz",
    "C1", "C2", "C3", "C4", "C5", "C6", "Cz",
    "CP1", "CP2", "CP3", "CP4", "CP5", "CP6", "CPz",
]

MOTOR_PAIRS = [
    ("FC1", "FC2"), ("FC3", "FC4"), ("FC5", "FC6"),
    ("C1", "C2"), ("C3", "C4"), ("C5", "C6"),
    ("CP1", "CP2"), ("CP3", "CP4"), ("CP5", "CP6"),
]

HEMISPHERIC_PAIRS = [
    ("Fp1", "Fp2"), ("AF3", "AF4"), ("F7", "F8"),
    ("F5", "F6"), ("F3", "F4"), ("F1", "F2"),
    ("FC5", "FC6"), ("FC3", "FC4"), ("FC1", "FC2"),
    ("C5", "C6"), ("C3", "C4"), ("C1", "C2"),
    ("CP5", "CP6"), ("CP3", "CP4"), ("CP1", "CP2"),
    ("P7", "P8"), ("P5", "P6"), ("P3", "P4"),
    ("P1", "P2"), ("PO7", "PO8"), ("PO3", "PO4"),
    ("O1", "O2"),
]

CENTROPARIETAL_CHANNELS = [
    "FC1", "FC2", "FCz", "C1", "C2", "C3", "C4", "Cz",
    "CP1", "CP2", "CP3", "CP4", "CPz", "P1", "P2", "P3",
    "P4", "Pz", "PO3", "PO4", "POz", "Oz",
]

POSTERIOR_CHANNELS = [
    "O1", "O2", "Oz", "PO3", "PO4", "PO5", "PO6", "PO7",
    "PO8", "POz", "P1", "P2", "P3", "P4", "P5", "P6",
    "P7", "P8", "Pz",
]

MI_BANDS = {"mu": (8.0, 13.0), "beta": (13.0, 30.0)}
FBCSP_BANDS = [(8.0, 12.0), (12.0, 16.0), (16.0, 20.0), (20.0, 24.0), (24.0, 30.0)]
FBCCA_BANKS = [(4.0, 45.0), (8.0, 45.0), (14.0, 45.0)]
ERP_WINDOWS = [(0.0, 0.1), (0.1, 0.18), (0.18, 0.28), (0.28, 0.45), (0.45, 0.65), (0.65, 0.8)]
P200_WINDOW = (0.15, 0.25)
N200_WINDOW = (0.15, 0.30)
P300_WINDOWS = [(0.25, 0.60), (0.30, 0.70)]
