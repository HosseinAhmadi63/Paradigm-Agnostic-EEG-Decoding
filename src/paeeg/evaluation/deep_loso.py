"""LOSO training for TopoSeqNet, EEGNet, and EEG Conformer."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from paeeg.config import DeepConfig
from paeeg.data import list_cached_subjects, load_cached_subject
from paeeg.models import build_deep_model
from paeeg.topomaps import TopomapProjector
from paeeg.utils.io import ensure_dir
from paeeg.utils.seed import seed_everything

from .metrics import balanced_accuracy

LOGGER = logging.getLogger(__name__)
DEEP_MODELS = ("TopoSeqNet", "EEGNet", "EEG Conformer")


def _require_torch():
    try:
        import torch
        from torch.utils.data import ConcatDataset, DataLoader, Dataset
    except ImportError as exc:
        raise ImportError("PyTorch is required for deep-learning evaluation.") from exc
    return torch, ConcatDataset, DataLoader, Dataset


def _global_standardizer(cache_root: str | Path, dataset_name: str, subjects: list[int]) -> tuple[float, float]:
    total = 0
    value_sum = 0.0
    square_sum = 0.0
    for subject in subjects:
        X = load_cached_subject(cache_root, dataset_name, subject).X
        # Subject-wise chunks prevent temporary copies of the entire dataset.
        for start in range(0, len(X), 256):
            chunk = np.asarray(X[start : start + 256], dtype=np.float64)
            total += chunk.size
            value_sum += float(chunk.sum())
            square_sum += float(np.square(chunk).sum())
    mean = value_sum / max(total, 1)
    variance = max(square_sum / max(total, 1) - mean * mean, 1e-16)
    return mean, math.sqrt(variance)


def _participant_split(train_subjects: list[int], fraction: float, seed: int) -> tuple[list[int], list[int]]:
    n_validation = max(1, int(math.ceil(fraction * len(train_subjects))))
    if n_validation >= len(train_subjects):
        n_validation = len(train_subjects) - 1
    rng = np.random.default_rng(seed)
    validation = sorted(rng.choice(train_subjects, size=n_validation, replace=False).tolist())
    fitting = [subject for subject in train_subjects if subject not in validation]
    return fitting, validation


class CachedSubjectDataset:
    """Pickle-safe lazy dataset backed by one subject cache."""

    def __init__(
        self,
        cache_root: str | Path,
        dataset_name: str,
        subject: int,
        model_name: str,
        mean: float,
        std: float,
    ) -> None:
        data = load_cached_subject(cache_root, dataset_name, subject)
        self.X = data.X
        self.y = data.y
        self.mean = float(mean)
        self.std = float(std)
        self.projector = TopomapProjector(data.positions_3d) if model_name == "TopoSeqNet" else None

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        torch, *_ = _require_torch()
        epoch = (np.asarray(self.X[index], dtype=np.float32) - self.mean) / self.std
        if self.projector is not None:
            epoch = self.projector.transform_epoch(epoch)
        return torch.from_numpy(np.ascontiguousarray(epoch)), int(self.y[index])


def _make_subject_dataset(cache_root, dataset_name, subject, model_name, mean, std):
    return CachedSubjectDataset(cache_root, dataset_name, subject, model_name, mean, std)


def _make_loader(cache_root, dataset_name, subjects, model_name, mean, std, batch_size, shuffle, num_workers):
    _torch, ConcatDataset, DataLoader, _Dataset = _require_torch()
    datasets = [_make_subject_dataset(cache_root, dataset_name, subject, model_name, mean, std) for subject in subjects]
    combined = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    return DataLoader(
        combined,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=_torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def _class_weights(cache_root, dataset_name, subjects, n_classes):
    labels = np.concatenate([np.asarray(load_cached_subject(cache_root, dataset_name, s).y) for s in subjects])
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    weights = counts.sum() / np.maximum(counts * n_classes, 1.0)
    return weights.astype(np.float32)


def _predict(model, loader, device):
    torch, *_ = _require_torch()
    model.eval()
    probabilities = []
    labels = []
    with torch.no_grad():
        for X, y in loader:
            logits = model(X.to(device, non_blocking=True))
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(probabilities), np.concatenate(labels)


def _train_seed(
    cache_root,
    dataset_name,
    model_name,
    fitting_subjects,
    validation_subjects,
    test_subject,
    mean,
    std,
    config: DeepConfig,
    seed: int,
):
    torch, *_ = _require_torch()
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reference = load_cached_subject(cache_root, dataset_name, fitting_subjects[0])
    n_classes = len(reference.label_names)
    n_frames = reference.X.shape[-1] // 5
    model = build_deep_model(
        model_name,
        n_chans=reference.X.shape[1],
        n_times=reference.X.shape[2],
        n_outputs=n_classes,
        n_frames=n_frames,
    ).to(device)

    train_loader = _make_loader(
        cache_root, dataset_name, fitting_subjects, model_name, mean, std,
        config.batch_size, True, config.num_workers,
    )
    validation_loader = _make_loader(
        cache_root, dataset_name, validation_subjects, model_name, mean, std,
        config.batch_size, False, config.num_workers,
    )
    test_loader = _make_loader(
        cache_root, dataset_name, [test_subject], model_name, mean, std,
        config.batch_size, False, config.num_workers,
    )

    weights = torch.tensor(_class_weights(cache_root, dataset_name, fitting_subjects, n_classes), device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=config.lr_factor, patience=config.lr_patience, min_lr=config.min_lr
    )

    best_state = None
    best_score = -np.inf
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        running_loss = 0.0
        observations = 0
        for X, y in train_loader:
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            optimizer.step()
            running_loss += float(loss.item()) * len(y)
            observations += len(y)

        validation_probs, validation_y = _predict(model, validation_loader, device)
        validation_score = balanced_accuracy(validation_y, validation_probs.argmax(axis=1))
        scheduler.step(validation_score)
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / max(observations, 1),
                "validation_balanced_accuracy": validation_score,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )
        if validation_score > best_score + 1e-8:
            best_score = validation_score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= config.early_stopping_patience:
            break

    if best_state is None:
        raise RuntimeError("No model checkpoint was produced.")
    model.load_state_dict(best_state)
    test_probabilities, test_y = _predict(model, test_loader, device)
    return test_probabilities, test_y, history, best_score, best_state


def run_deep_loso(
    cache_root: str | Path,
    results_root: str | Path,
    dataset_name: str,
    model_name: str,
    config: DeepConfig,
    subjects: list[int] | None = None,
    split_seed: int = 2026,
    overwrite: bool = False,
) -> pd.DataFrame:
    if model_name not in DEEP_MODELS:
        raise KeyError(f"Unknown model {model_name!r}; expected {DEEP_MODELS}.")
    selected = subjects or list_cached_subjects(cache_root, dataset_name)
    if len(selected) < 3:
        raise ValueError("Deep LOSO requires at least three participants for fit/validation/test separation.")
    output_root = ensure_dir(Path(results_root) / dataset_name / "deep" / model_name.replace(" ", "_"))
    score_path = output_root / "loso_scores.csv"
    if score_path.exists() and not overwrite:
        rows = pd.read_csv(score_path).to_dict("records")
    else:
        rows = []
    completed_subjects = {int(row["test_subject"]) for row in rows}

    def checkpoint_scores() -> None:
        frame = pd.DataFrame(rows).drop_duplicates(subset=["test_subject"], keep="last")
        frame.to_csv(score_path, index=False)

    for fold_index, test_subject in enumerate(selected):
        existing_fold = output_root / f"subject_{test_subject:03d}"
        if (
            not overwrite
            and int(test_subject) in completed_subjects
            and (existing_fold / "predictions.npz").exists()
            and (existing_fold / "training.json").exists()
        ):
            continue
        train_subjects = [subject for subject in selected if subject != test_subject]
        fitting_subjects, validation_subjects = _participant_split(
            train_subjects, config.validation_fraction, split_seed + fold_index
        )
        mean, std = _global_standardizer(cache_root, dataset_name, fitting_subjects)
        seed_probabilities = []
        test_y = None
        fold_dir = ensure_dir(output_root / f"subject_{test_subject:03d}")
        fold_metadata = {
            "test_subject": test_subject,
            "fitting_subjects": fitting_subjects,
            "validation_subjects": validation_subjects,
            "standardization_mean": mean,
            "standardization_std": std,
            "config": asdict(config),
            "seeds": {},
        }
        for seed in config.seeds:
            LOGGER.info("%s | %s | test=%s | seed=%s", dataset_name, model_name, test_subject, seed)
            probabilities, labels, history, best_validation, best_state = _train_seed(
                cache_root,
                dataset_name,
                model_name,
                fitting_subjects,
                validation_subjects,
                test_subject,
                mean,
                std,
                config,
                seed,
            )
            seed_probabilities.append(probabilities)
            test_y = labels
            fold_metadata["seeds"][str(seed)] = {
                "best_validation_balanced_accuracy": best_validation,
                "history": history,
            }
            if config.save_checkpoints:
                torch, *_ = _require_torch()
                torch.save(best_state, fold_dir / f"seed_{seed}_best.pt")
        mean_probabilities = np.mean(seed_probabilities, axis=0)
        score = balanced_accuracy(test_y, mean_probabilities.argmax(axis=1))
        rows.append(
            dict(
                dataset=dataset_name,
                model=model_name,
                test_subject=test_subject,
                balanced_accuracy=score,
            )
        )
        np.savez_compressed(fold_dir / "predictions.npz", y_true=test_y, probabilities=mean_probabilities)
        with (fold_dir / "training.json").open("w", encoding="utf-8") as handle:
            json.dump(fold_metadata, handle, indent=2)
        completed_subjects.add(int(test_subject))
        checkpoint_scores()

    checkpoint_scores()
    return pd.read_csv(score_path)
