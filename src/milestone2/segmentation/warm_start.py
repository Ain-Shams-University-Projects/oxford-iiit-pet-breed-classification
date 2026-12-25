"""CPU semantic warm-start, followed by resumable epochs 2 through 5."""

import argparse
import json
import math
import msvcrt
import os
import shutil
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from src.milestone2.common.training import _restore_rng, _rng_state
from src.milestone2.segmentation import run
from src.milestone2.segmentation.select_lr import digest, write_json

ROOT = run.PROJECT_ROOT
SOURCE = ROOT / "results/milestone2/semantic_lr/preliminary_one_epoch/trial_03"
OUTPUT = ROOT / "results/milestone2/semantic_lr/warm_start_lr3e-4"
SOURCE_SHA = "2943fd0de08eef543998ee2369de95901a8374a199e1cf1aebbfcc310badf5a7"


def read(path):
    return json.loads(path.read_bytes())


def atomic_checkpoint(path, payload):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def publish_checkpoint(source, target):
    temporary = target.with_suffix(".pt.tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Recover from this warm-start run's latest state")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "run.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise SystemExit("A runner already holds the warm-start lock.") from error
        latest = OUTPUT / "latest.pt"
        if args.resume != latest.is_file() or (not args.resume and (OUTPUT / "protocol.json").exists()):
            raise SystemExit("Existing run found or resume state missing. Refusing to restart.")
        def status(state, epoch=1, **details):
            write_json(OUTPUT / "status.json", {"state": state, "pid": os.getpid(),
                                              "completed_epoch": epoch, "target_epoch": 5, **details})
        completed = 1
        try:
            status("Starting")
            write_json(OUTPUT / "pid.json", {"training_pid": os.getpid()})
            completed = train(args.resume, status)
        except BaseException as error:
            if latest.is_file():
                completed = torch.load(latest, map_location="cpu", weights_only=True)["epoch"]
            status("Failed", completed, error=str(error))
            raise
        status("Completed", completed)


def train(resume, status):
    cfg = read(SOURCE / "config.json")
    original = SOURCE / "best.pt"
    manifest_hash = digest(ROOT / "splits/split_manifest.json")
    if digest(original) != SOURCE_SHA or manifest_hash != cfg["split_manifest_sha256"]:
        raise ValueError("Source checkpoint or frozen split manifest failed verification.")
    initial = torch.load(original, map_location="cpu", weights_only=True)
    if (initial["epoch"], initial["learning_rate"], cfg["learning_rate"], cfg["optimizer"],
        cfg["device"], cfg["splits"], cfg["torch_version"]) != (
            1, 3e-4, 3e-4, "AdamW", "cpu", ["train", "val"], str(torch.__version__)):
        raise ValueError("Unexpected source training protocol.")
    device = torch.device("cpu")
    torch.set_num_threads(cfg["threads"])
    run.seed_everything(cfg["seed"])
    model = run.deeplabv3_mobilenet_v3_large(
        weights=None, weights_backbone=None, num_classes=len(run.CLASSES),
        aux_loss=any(key.startswith("aux_classifier.") for key in initial["model"]),
    ).to(device)
    model.load_state_dict(initial["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    loaders = [
        DataLoader(run.Pets(split), batch_size=cfg["batch_size"], shuffle=split == "train",
                   generator=torch.Generator().manual_seed(cfg["seed"]), num_workers=0)
        for split in ("train", "val")
    ]
    if [len(loader.dataset) for loader in loaders] != [2944, 736]:
        raise ValueError("Unexpected frozen TRAIN/VAL counts.")
    protocol = {**cfg, "initial_epoch": 1, "additional_epochs": 4, "stop_after_epoch": 5,
                "source_checkpoint": original.relative_to(ROOT).as_posix(), "source_sha256": SOURCE_SHA,
                "scheduler": None, "num_workers": 0,
                "method": "One initial epoch followed by four warm-start epochs with fresh AdamW and reseeded generators"}
    history = [{k: initial[k] for k in ("epoch", "learning_rate", "train", "val")}]
    history[0].update(phase="initial", epoch_seconds=initial["train"]["seconds"] + initial["val"]["seconds"],
                      cumulative_train_seconds=initial["train"]["seconds"],
                      cumulative_train_val_seconds=initial["train"]["seconds"] + initial["val"]["seconds"])
    latest = OUTPUT / "latest.pt"
    if resume:
        if read(OUTPUT / "protocol.json") != protocol:
            raise ValueError("Warm-start protocol changed since the saved state.")
        state = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        _restore_rng(state["rng"], loaders)
    else:
        write_json(OUTPUT / "protocol.json", protocol)
        publish_checkpoint(original, OUTPUT / "best.pt")

    def publish_progress():
        best = max(history, key=lambda row: row["val"]["mean_iou"])
        best_source = original if best["epoch"] == 1 else OUTPUT / f"epoch_{best['epoch']:02d}.pt"
        publish_checkpoint(best_source, OUTPUT / "best.pt")
        write_json(OUTPUT / "history.json", history)
        status("Running", history[-1]["epoch"], best_epoch=best["epoch"], best_val_mean_iou=best["val"]["mean_iou"])
        return best

    status("Running", history[-1]["epoch"])
    print("Warm-start ready: TRAIN/VAL only; epoch-one candidate retained.", flush=True)
    for number in range(history[-1]["epoch"] + 1, 6):
        start = perf_counter()
        train_metrics = run.epoch(model, loaders[0], device, optimizer)
        val_metrics = run.epoch(model, loaders[1], device)
        if not math.isfinite(val_metrics["mean_iou"]) or not math.isfinite(train_metrics["loss"]) or not math.isfinite(val_metrics["loss"]):
            raise ValueError(f"Nonfinite metric in epoch {number}.")
        history.append({
            "epoch": number, "phase": "warm-start", "learning_rate": optimizer.param_groups[0]["lr"],
            "train": train_metrics, "val": val_metrics, "epoch_seconds": perf_counter() - start,
            "cumulative_train_seconds": history[-1]["cumulative_train_seconds"] + train_metrics["seconds"],
            "cumulative_train_val_seconds": history[-1]["cumulative_train_val_seconds"] + train_metrics["seconds"] + val_metrics["seconds"],
        })
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": None,
                 "rng": _rng_state(loaders, device), "epoch": number, "history": history}
        checkpoint = OUTPUT / f"epoch_{number:02d}.pt"
        atomic_checkpoint(checkpoint, state)
        publish_checkpoint(checkpoint, latest)
        publish_progress()
        print(f"Epoch {number}/5 complete; VAL mean IoU {val_metrics['mean_iou']:.6f}", flush=True)
    best = publish_progress()
    historical = max(read(ROOT / "milestone2/stage07/history.json"), key=lambda row: row["val"]["mean_iou"])
    historical_score = historical["val"]["mean_iou"]
    score = best["val"]["mean_iou"]
    write_json(OUTPUT / "validation_comparison.json", {
        "method": protocol["method"], "selection": "Best VAL mean IoU, earliest epoch on ties",
        "historical": {"learning_rate": 1e-4, "completed_epochs": 10, "best_epoch": historical["epoch"],
                       "val_mean_iou": historical_score, "checkpoint": "milestone2/stage07/best.pt"},
        "warm_start": {"learning_rate": 3e-4, "completed_epochs": 5, "best_epoch": best["epoch"],
                       "val_mean_iou": score, "checkpoint": "best.pt", "checkpoint_sha256": digest(OUTPUT / "best.pt")},
        "recommend_warm_start_checkpoint": score > historical_score,
        "interpretation": "Training budgets and optimizer histories differ. This comparison does not establish a universally superior rate.",
    })
    return history[-1]["epoch"]


if __name__ == "__main__":
    main()
