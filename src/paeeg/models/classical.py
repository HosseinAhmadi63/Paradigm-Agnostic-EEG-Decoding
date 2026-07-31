"""Fixed conventional classifiers from Table 4."""

from __future__ import annotations

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


CLASSIFIER_NAMES = ("sLDA", "Linear SVM", "RBF-SVM", "XGBoost")


def _preprocessing(scale: bool, n_features: int, select_k: int) -> list[tuple[str, object]]:
    steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("variance", VarianceThreshold()),
    ]
    if n_features > select_k:
        steps.append(("select", SelectKBest(score_func=f_classif, k=select_k)))
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps


def build_classifier(
    name: str,
    n_features: int,
    n_classes: int,
    paradigm: str,
    y_train: np.ndarray,
    select_k: int = 1000,
    random_seed: int = 2026,
    n_jobs: int = -1,
):
    """Build the exact fixed classifier configuration used in the paper."""
    if name == "sLDA":
        estimator = LinearDiscriminantAnalysis(
            solver="lsqr",
            shrinkage="auto",
            priors=np.full(n_classes, 1.0 / n_classes),
        )
        return Pipeline(_preprocessing(True, n_features, select_k) + [("classifier", estimator)])

    if name == "Linear SVM":
        estimator = SVC(
            kernel="linear",
            C=1.0,
            class_weight="balanced",
            probability=True,
            random_state=random_seed,
        )
        return Pipeline(_preprocessing(True, n_features, select_k) + [("classifier", estimator)])

    if name == "RBF-SVM":
        estimator = SVC(
            kernel="rbf",
            C=3.0,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=random_seed,
        )
        return Pipeline(_preprocessing(True, n_features, select_k) + [("classifier", estimator)])

    if name == "XGBoost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("xgboost is required for the XGBoost pipeline.") from exc

        params = dict(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            min_child_weight=1,
            gamma=0.0,
            reg_alpha=0.0,
            reg_lambda=1.0,
            random_state=random_seed,
            n_jobs=n_jobs,
            tree_method="hist",
            eval_metric="logloss" if n_classes == 2 else "mlogloss",
        )
        if n_classes == 2:
            params["objective"] = "binary:logistic"
            if paradigm == "erp":
                positives = max(1, int(np.sum(y_train == 1)))
                negatives = max(1, int(np.sum(y_train == 0)))
                params["scale_pos_weight"] = negatives / positives
        else:
            params.update(objective="multi:softprob", num_class=n_classes)
        estimator = XGBClassifier(**params)
        return Pipeline(_preprocessing(False, n_features, select_k) + [("classifier", estimator)])

    raise KeyError(f"Unknown classifier {name!r}. Expected one of {CLASSIFIER_NAMES}.")
