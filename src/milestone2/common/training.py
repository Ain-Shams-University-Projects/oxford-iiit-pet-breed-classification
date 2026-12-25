"""Run management. Only VAL can select an epoch."""

import csv
from src.common.paths import require_checkpoint
from dataclasses import asdict
import json
from pathlib import Path
import random

import numpy as np
import torch

from .data import PROJECT_ROOT, make_loader
from .engine import evaluate, resolve_device, seed_everything, train_epoch


def _rng_state(loaders, device):
    algorithm, keys, position, has_gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gaussian, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        "loaders": [loader.generator.get_state() for loader in loaders],
    }


def _restore_rng(state, loaders):
    random.setstate(state["python"])
    algorithm, keys, *rest = state["numpy"]
    np.random.set_state((algorithm, np.array(keys, dtype=np.uint32), *rest))
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    for loader, generator_state in zip(loaders, state["loaders"]):
        loader.generator.set_state(generator_state)


def _atomic(path, write):
    temporary = path.with_suffix(path.suffix + ".tmp")
    write(temporary)
    temporary.replace(path)


def _write_logs(directory, protocol, history, best_epoch, stopped):
    report = dict(protocol=protocol, epochs=history, best_epoch=best_epoch,
                  early_stopped=stopped)
    _atomic(directory / "history.json", lambda path: path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    ))

    def write_csv(path):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)

    _atomic(directory / "history.csv", write_csv)


def fit(model, optimizer, train_loader, val_loader, run_dir, *, epochs,
        patience=5, device="auto", num_classes=37, resume=False):
    """Train through at most epochs total, selecting strictly by VAL macro-F1.

    Resume uses the same output directory and caller-supplied model/optimizer
    classes. Construct both on the intended device before calling fit.
    """
    train = train_loader.dataset
    val = val_loader.dataset
    if (train.split, val.split) != ("train", "val") or train.tiny_size is not None:
        raise ValueError("Fit requires the full TRAIN and VAL loaders")
    if train.manifest_sha256 != val.manifest_sha256:
        raise ValueError("TRAIN and VAL must share a frozen manifest")
    if {row["image_id"] for row in train.records} & {row["image_id"] for row in val.records}:
        raise ValueError("TRAIN and VAL overlap")
    if epochs < 1 or patience < 1 or num_classes != len(train.class_map):
        raise ValueError("Invalid epochs, patience, or class count")

    device = resolve_device(device)
    model.to(device)
    loaders = (train_loader, val_loader)
    protocol = {
        "manifest_sha256": train.manifest_sha256,
        "class_map": train.class_map,
        "selection_metric": "val_macro_f1",
        "patience": patience,
        "device": str(device),
        "model": type(model).__qualname__,
        "optimizer": type(optimizer).__qualname__,
        "loaders": [
            {"batch_size": loader.batch_size, "workers": loader.num_workers,
             "seed": loader.generator.initial_seed()}
            for loader in loaders
        ],
    }
    directory = Path(run_dir)
    directory.mkdir(parents=True, exist_ok=True)
    latest = directory / "last.pt"
    history = []
    best_score, best_epoch, stale = -1.0, 0, 0
    if resume:
        state = torch.load(require_checkpoint(latest), map_location="cpu", weights_only=True)
        if state["protocol"] != protocol:
            raise ValueError("Checkpoint run settings differ")
        history = state["history"]
        if epochs < len(history):
            raise ValueError("epochs precedes the saved epoch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        best_score, best_epoch, stale = state["selection"]
        _restore_rng(state["rng"], loaders)
        _write_logs(directory, protocol, history, best_epoch, stale >= patience)
    elif any(directory.iterdir()):
        raise FileExistsError(f"Choose an empty run directory: {directory}")

    for epoch in range(len(history) + 1, epochs + 1):
        if stale >= patience:
            break
        row = {"epoch": epoch}
        for split, metrics in (
            ("train", train_epoch(model, train_loader, optimizer, device, num_classes)),
            ("val", evaluate(model, val_loader, device, num_classes)),
        ):
            row.update({f"{split}_{key}": value for key, value in asdict(metrics).items()})
        history.append(row)
        if row["val_macro_f1"] > best_score:
            best_score, best_epoch, stale = row["val_macro_f1"], epoch, 0
            best_path = directory / f"best-epoch-{epoch}.pt"
            _atomic(best_path, lambda path: torch.save({
                "model": model.state_dict(), "epoch": epoch, "val_macro_f1": best_score,
                "manifest_sha256": train.manifest_sha256,
            }, path))
        else:
            stale += 1

        state = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "selection": (best_score, best_epoch, stale), "protocol": protocol,
            "history": history, "rng": _rng_state(loaders, device),
        }
        _atomic(latest, lambda path: torch.save(state, path))
        _write_logs(directory, protocol, history, best_epoch, stale >= patience)

    best = directory / f"best-epoch-{best_epoch}.pt"
    return {"history": history, "best_checkpoint": best, "early_stopped": stale >= patience}


def tiny_subset_overfit(model_factory, *, project_root=PROJECT_ROOT, size=8, seed=480,
                        device="auto", epochs=30, learning_rate=0.01, target=1.0):
    """Create a fresh model and check memorization of a fixed TRAIN-only subset."""
    if epochs < 1 or not 0 < target <= 1:
        raise ValueError("Provide positive epochs and a target accuracy in (0, 1]")
    device = resolve_device(device)
    seed_everything(seed)
    loader = make_loader("train", project_root=project_root, tiny_size=size,
                         seed=seed, batch_size=size)
    model = model_factory().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    num_classes = len(loader.dataset.class_map)
    history = []
    for _ in range(epochs):
        train_epoch(model, loader, optimizer, device, num_classes)
        metrics = evaluate(model, loader, device, num_classes)
        history.append(metrics)
        if metrics.accuracy >= target:
            break
    return {
        "passed": history[-1].accuracy >= target,
        "history": history,
        "image_ids": [row["image_id"] for row in loader.dataset.records],
    }

