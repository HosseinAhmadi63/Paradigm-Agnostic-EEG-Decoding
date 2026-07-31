"""Dataset and MOABB paradigm registry matching the manuscript."""

from __future__ import annotations

from .types import DatasetSpec


DATASETS: dict[str, DatasetSpec] = {
    "Lee2019_MI": DatasetSpec(
        name="Lee2019_MI",
        paradigm="mi",
        broad_band=(1.0, 40.0),
        epoch_tmin=0.0,
        epoch_tmax=3.0,
        analysis_tmin=0.0,
        analysis_tmax=3.0,
        class_labels=("left_hand", "right_hand"),
    ),
    "Cho2017": DatasetSpec(
        name="Cho2017",
        paradigm="mi",
        broad_band=(1.0, 40.0),
        epoch_tmin=0.0,
        epoch_tmax=3.0,
        analysis_tmin=0.0,
        analysis_tmax=3.0,
        class_labels=("left_hand", "right_hand"),
    ),
    "Lee2019_ERP": DatasetSpec(
        name="Lee2019_ERP",
        paradigm="erp",
        broad_band=(0.5, 40.0),
        epoch_tmin=-0.2,
        epoch_tmax=0.8,
        analysis_tmin=0.0,
        analysis_tmax=0.8,
        class_labels=("NonTarget", "Target"),
    ),
    "BI2014a": DatasetSpec(
        name="BI2014a",
        paradigm="erp",
        broad_band=(0.5, 40.0),
        epoch_tmin=-0.2,
        epoch_tmax=0.8,
        analysis_tmin=0.0,
        analysis_tmax=0.8,
        class_labels=("NonTarget", "Target"),
    ),
    "Lee2019_SSVEP": DatasetSpec(
        name="Lee2019_SSVEP",
        paradigm="ssvep",
        broad_band=(1.0, 45.0),
        epoch_tmin=0.0,
        epoch_tmax=4.0,
        analysis_tmin=0.0,
        analysis_tmax=4.0,
        frequencies=(5.45, 6.67, 8.57, 12.0),
    ),
    "Wang2016": DatasetSpec(
        name="Wang2016",
        paradigm="ssvep",
        broad_band=(1.0, 45.0),
        epoch_tmin=0.0,
        epoch_tmax=5.0,
        analysis_tmin=0.0,
        analysis_tmax=5.0,
        frequencies=tuple(round(8.0 + 0.2 * i, 1) for i in range(40)),
    ),
}


def get_spec(name: str) -> DatasetSpec:
    try:
        return DATASETS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown dataset {name!r}. Available: {sorted(DATASETS)}") from exc


def build_dataset(name: str):
    """Instantiate the MOABB dataset lazily."""
    try:
        from moabb.datasets import BI2014a, Cho2017, Lee2019_ERP, Lee2019_MI, Lee2019_SSVEP, Wang2016
    except ImportError as exc:
        raise ImportError("MOABB is required. Install the project dependencies first.") from exc

    factories = {
        "Lee2019_MI": lambda: Lee2019_MI(train_run=True, test_run=False),
        "Cho2017": Cho2017,
        "Lee2019_ERP": lambda: Lee2019_ERP(train_run=True, test_run=True),
        "BI2014a": BI2014a,
        "Lee2019_SSVEP": lambda: Lee2019_SSVEP(train_run=True, test_run=False),
        "Wang2016": Wang2016,
    }
    return factories[name]()


def build_paradigm(name: str):
    """Build the broad MOABB preprocessing/epoching paradigm."""
    try:
        from moabb.paradigms import MotorImagery, P300, SSVEP
    except ImportError as exc:
        raise ImportError("MOABB is required. Install the project dependencies first.") from exc

    spec = get_spec(name)
    common = dict(
        fmin=spec.broad_band[0],
        fmax=spec.broad_band[1],
        tmin=spec.epoch_tmin,
        tmax=spec.epoch_tmax,
        resample=250,
    )
    if spec.paradigm == "mi":
        return MotorImagery(
            n_classes=2,
            events=list(spec.class_labels or ()),
            baseline=None,
            **common,
        )
    if spec.paradigm == "erp":
        return P300(
            events=["Target", "NonTarget"],
            baseline=(-0.2, 0.0),
            **common,
        )
    if spec.paradigm == "ssvep":
        return SSVEP(
            events=None,
            baseline=None,
            **common,
        )
    raise ValueError(spec.paradigm)
