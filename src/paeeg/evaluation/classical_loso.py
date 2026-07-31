"""Subject-independent LOSO evaluation for handcrafted and classical pipelines."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from paeeg.constants import POSTERIOR_CHANNELS
from paeeg.data import get_spec, list_cached_subjects, load_cached_subject
from paeeg.features import CSPTransformer, DirectFrequencyRecognizer, FBCSPTransformer, XdawnTransformer
from paeeg.features.utils import butter_filter, channel_indices
from paeeg.models import CLASSIFIER_NAMES, build_classifier
from paeeg.utils.io import ensure_dir

from .feature_store import load_feature, representations_for_dataset
from .metrics import balanced_accuracy

LOGGER = logging.getLogger(__name__)

DIRECT_METHODS = {"CCA", "FBCCA"}
SUPERVISED_TRANSFORMERS = {"CSP", "FBCSP", "xDAWN covariance", "xDAWN"}


def _supervised_features(
    representation: str,
    train_data: list,
    test_data,
):
    reference = train_data[0]
    if representation in {"xDAWN covariance", "xDAWN"}:
        transformer = XdawnTransformer(
            mode="covariance" if representation == "xDAWN covariance" else "features"
        ).fit_subjects(
            [item.X for item in train_data],
            [np.asarray(item.y) for item in train_data],
            reference.sfreq,
            reference.times,
            reference.ch_names,
        )
        X_train = np.concatenate(
            [transformer.transform(np.asarray(item.X)) for item in train_data], axis=0
        )
        y_train = np.concatenate([np.asarray(item.y) for item in train_data], axis=0)
    else:
        X_train_raw = np.concatenate([np.asarray(item.X) for item in train_data], axis=0)
        y_train = np.concatenate([np.asarray(item.y) for item in train_data], axis=0)
        if representation == "CSP":
            transformer = CSPTransformer().fit(X_train_raw, y_train, reference.sfreq)
        elif representation == "FBCSP":
            transformer = FBCSPTransformer().fit(X_train_raw, y_train, reference.sfreq)
        else:
            raise KeyError(representation)
        X_train = transformer.transform(X_train_raw)
    X_test = transformer.transform(np.asarray(test_data.X))
    return X_train, y_train, X_test, np.asarray(test_data.y)


def _direct_score(cache_root: str | Path, dataset_name: str, subject: int, method: str) -> float:
    data = load_cached_subject(cache_root, dataset_name, subject)
    spec = get_spec(dataset_name)
    posterior_idx, _ = channel_indices(data.ch_names, POSTERIOR_CHANNELS)
    X = np.asarray(data.X)[:, posterior_idx]
    if method == "CCA":
        X = butter_filter(X, data.sfreq, (4.0, 45.0))
    recognizer = DirectFrequencyRecognizer(method, data.sfreq, tuple(spec.frequencies or ()))
    return balanced_accuracy(np.asarray(data.y), recognizer.predict(X))


def run_classical_loso(
    cache_root: str | Path,
    results_root: str | Path,
    dataset_name: str,
    subjects: list[int] | None = None,
    select_k: int = 1000,
    random_seed: int = 2026,
    n_jobs: int = -1,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Evaluate all common and paradigm-specific classical representations."""
    selected = subjects or list_cached_subjects(cache_root, dataset_name)
    if len(selected) < 2:
        raise ValueError("LOSO evaluation requires at least two cached subjects.")
    spec = get_spec(dataset_name)
    reference = load_cached_subject(cache_root, dataset_name, selected[0])
    n_classes = len(reference.label_names)
    output = ensure_dir(Path(results_root) / dataset_name) / "classical_loso.csv"
    if output.exists() and not overwrite:
        existing = pd.read_csv(output)
        rows: list[dict[str, object]] = existing.to_dict("records")
    else:
        rows = []
    completed = {
        (str(row["representation"]), str(row["classifier"]), int(row["test_subject"]))
        for row in rows
    }

    def checkpoint() -> None:
        frame = pd.DataFrame(rows).drop_duplicates(
            subset=["representation", "classifier", "test_subject"], keep="last"
        )
        frame.to_csv(output, index=False)

    for representation in representations_for_dataset(dataset_name):
        if representation in DIRECT_METHODS:
            for test_subject in selected:
                key = (representation, "direct", int(test_subject))
                if key in completed:
                    continue
                score = _direct_score(cache_root, dataset_name, test_subject, representation)
                rows.append(
                    dict(
                        dataset=dataset_name,
                        representation=representation,
                        classifier="direct",
                        test_subject=test_subject,
                        balanced_accuracy=score,
                    )
                )
                completed.add(key)
                checkpoint()
            continue

        for test_subject in selected:
            pending_classifiers = [
                name
                for name in CLASSIFIER_NAMES
                if (representation, name, int(test_subject)) not in completed
            ]
            if not pending_classifiers:
                continue
            train_subjects = [subject for subject in selected if subject != test_subject]
            LOGGER.info("%s | %s | test subject %s", dataset_name, representation, test_subject)
            if representation in SUPERVISED_TRANSFORMERS:
                train_data = [load_cached_subject(cache_root, dataset_name, subject) for subject in train_subjects]
                test_data = load_cached_subject(cache_root, dataset_name, test_subject)
                X_train, y_train, X_test, y_test = _supervised_features(
                    representation, train_data, test_data
                )
            else:
                X_train = np.concatenate(
                    [np.asarray(load_feature(cache_root, dataset_name, representation, subject)) for subject in train_subjects], axis=0
                )
                y_train = np.concatenate(
                    [np.asarray(load_cached_subject(cache_root, dataset_name, subject).y) for subject in train_subjects], axis=0
                )
                X_test = np.asarray(load_feature(cache_root, dataset_name, representation, test_subject))
                y_test = np.asarray(load_cached_subject(cache_root, dataset_name, test_subject).y)

            for classifier_name in pending_classifiers:
                classifier = build_classifier(
                    classifier_name,
                    n_features=X_train.shape[1],
                    n_classes=n_classes,
                    paradigm=spec.paradigm,
                    y_train=y_train,
                    select_k=select_k,
                    random_seed=random_seed,
                    n_jobs=n_jobs,
                )
                classifier.fit(X_train, y_train)
                score = balanced_accuracy(y_test, classifier.predict(X_test))
                rows.append(
                    dict(
                        dataset=dataset_name,
                        representation=representation,
                        classifier=classifier_name,
                        test_subject=test_subject,
                        balanced_accuracy=score,
                    )
                )
                completed.add((representation, classifier_name, int(test_subject)))
                checkpoint()

    checkpoint()
    return pd.read_csv(output)
