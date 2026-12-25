"""Validation-only learning-rate selection for the Stage 07 semantic protocol."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.milestone2.segmentation import run

RATES = (1e-4, 3e-5, 3e-4)
SEED = 480
EPOCHS = 10
BATCH_SIZE = 4
WEIGHT_DECAY = 1e-4


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def selection_key(record):
    score = record["val"]["mean_iou"]
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"Invalid validation mean IoU: {score}")
    return score, -record["epoch"], -record["trial"]


def search(output, dataset, build_model, device, provenance, *, epochs=EPOCHS, epoch_step=run.epoch):
    """Run candidates with equal budgets, a common seed and only TRAIN/VAL access."""
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        **provenance, "learning_rates": RATES, "epochs": epochs, "batch_size": BATCH_SIZE,
        "seed": SEED, "device": str(device), "weight_decay": WEIGHT_DECAY,
        "splits": ["train", "val"], "optimizer": "AdamW",
        "selection": "Maximum VAL aggregate mean IoU, earliest epoch, then candidate order",
    }
    write_json(output / "protocol.json", protocol)
    train, val = dataset("train"), dataset("val")
    candidates = []
    for trial, rate in enumerate(RATES, 1):
        folder = output / f"trial_{trial:02d}"
        folder.mkdir()
        run.seed_everything(SEED)
        loaders = [
            DataLoader(data, batch_size=BATCH_SIZE, shuffle=(split == "train"),
                       generator=torch.Generator().manual_seed(SEED), num_workers=0)
            for split, data in (("train", train), ("val", val))
        ]
        model = build_model().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=WEIGHT_DECAY)
        write_json(folder / "config.json", {**protocol, "trial": trial, "learning_rate": rate})
        print(f"Starting trial {trial}/{len(RATES)} at LR {rate:g}", flush=True)
        history, best = [], None
        for epoch in range(1, epochs + 1):
            train_metrics = epoch_step(model, loaders[0], device, optimizer)
            val_metrics = epoch_step(model, loaders[1], device)
            row = {"trial": trial, "learning_rate": rate, "epoch": epoch,
                   "train": train_metrics, "val": val_metrics}
            history.append(row)
            if best is None or selection_key(row) > selection_key(best):
                best = row
                torch.save({"model": model.state_dict(), **row}, folder / "best.tmp")
                (folder / "best.tmp").replace(folder / "best.pt")
            write_json(folder / "history.json", history)
            print(f"Trial {trial}, LR {rate:g}, epoch {epoch}: VAL mIoU {val_metrics['mean_iou']:.6f}", flush=True)
        path = folder / "best.pt"
        candidates.append({**best, "checkpoint": path.relative_to(output).as_posix(),
                           "checkpoint_sha256": digest(path)})
    selected = max(candidates, key=selection_key)
    write_json(output / "selection.json", {"selected": selected, "candidates": candidates})
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", help="Unique directory name under results/milestone2/semantic_lr")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Equal epoch budget for each candidate")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if not args.run_id or not args.run_id.isascii() or not args.run_id.replace("-", "").replace("_", "").isalnum():
        parser.error("run_id must contain only letters, digits, underscores or hyphens")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    root = run.PROJECT_ROOT
    weight = run.MobileNet_V3_Large_Weights.DEFAULT
    cache = root / "milestone2/torch_cache/hub"
    local = cache / "checkpoints" / weight.url.rsplit("/", 1)[-1]
    weight_hash = digest(local)
    if not weight_hash.startswith(local.stem.rsplit("-", 1)[-1]):
        raise ValueError(f"Cached MobileNet weights failed their torchvision hash check: {local}")
    torch.hub.set_dir(str(cache))
    torch.set_num_threads(4)

    def build():
        return run.deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=weight,
                                              num_classes=len(run.CLASSES))

    selected = search(
        root / "results/milestone2/semantic_lr" / args.run_id,
        run.Pets, build, torch.device(args.device),
        {"split_manifest_sha256": digest(root / "splits/split_manifest.json"),
         "pretrained_sha256": weight_hash, "pretrained_file": local.relative_to(root).as_posix(),
         "torch_version": str(torch.__version__), "threads": 4},
        epochs=args.epochs,
    )
    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
