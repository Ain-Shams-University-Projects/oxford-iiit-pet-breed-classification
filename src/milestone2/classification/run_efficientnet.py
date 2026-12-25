"""Stage02 diagnostics and controlled run. Never constructs a TEST loader."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import platform
from pathlib import Path
import subprocess
from time import perf_counter

import torch
import torchvision

from .efficientnet import build_model, parameter_report
from ..common.data import PROJECT_ROOT, make_loader
from ..common.engine import evaluate, seed_everything, train_epoch
from ..common.training import fit, tiny_subset_overfit


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["checks", "train"])
    parser.add_argument("--run-id", default="efficientnet_b0_initial_seed480")
    args = parser.parse_args()
    config = json.loads((PROJECT_ROOT / "configs/milestone2/initial_classification.json").read_bytes())
    torch.set_num_threads(config["threads"])
    torch.hub.set_dir(str(PROJECT_ROOT / "checkpoints/milestone2/pretrained"))
    seed_everything(config["seed"])
    output = PROJECT_ROOT / "results/milestone2/runs" / args.run_id
    output.mkdir(parents=True, exist_ok=True)
    model = build_model()
    weights = Path(torch.hub.get_dir()) / "checkpoints/efficientnet_b0_rwightman-7f5810bc.pth"
    provenance = dict(config=config, architecture="efficientnet_b0", weights="EfficientNet_B0_Weights.IMAGENET1K_V1",
                      weight_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                      python=platform.python_version(), torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                      platform=platform.platform(), processor=platform.processor(), device="cpu", cuda_available=torch.cuda.is_available(),
                      source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
                      source_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=PROJECT_ROOT)),
                      parameters=parameter_report(model))
    provenance["source_sha256"] = {
        str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((PROJECT_ROOT / "src/milestone2").rglob("*.py"))
    }
    save(output / "config.json", provenance)
    if args.mode == "checks":
        loader = make_loader("train", batch_size=4, tiny_size=4)
        provenance["manifest_sha256"] = loader.dataset.manifest_sha256
        save(output / "config.json", provenance)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
        start = perf_counter()
        smoke = train_epoch(model, loader, optimizer, "cpu")
        step_seconds = perf_counter() - start
        evaluate(model, loader, "cpu")  # Warm up the inference path.
        inference = evaluate(model, loader, "cpu")
        del model, optimizer
        tiny = tiny_subset_overfit(build_model, size=4, device="cpu", epochs=40, learning_rate=0.001)
        save(output / "checks.json", dict(smoke=asdict(smoke), step_seconds=step_seconds,
             inference_smoke=asdict(inference),
             inference_ms_per_image=1000 * inference.seconds / inference.samples,
             inference_scope="four TRAIN images, warmed full evaluation including data and metrics; not full VAL benchmark",
             estimated_full_epoch_seconds=step_seconds * 2944 / 4,
             tiny_passed=tiny["passed"], tiny_image_ids=tiny["image_ids"],
             tiny_history=[asdict(m) for m in tiny["history"]]))
        print(json.dumps(dict(tiny_passed=tiny["passed"], step_seconds=step_seconds)), flush=True)
        return
    checks = json.loads((output / "checks.json").read_bytes())
    if not checks["tiny_passed"]:
        raise RuntimeError("Tiny overfit must pass before the initial experiment")
    train = make_loader("train", batch_size=config["batch_size"], seed=config["seed"])
    val = make_loader("val", batch_size=config["batch_size"], seed=config["seed"])
    provenance.update(manifest_sha256=train.dataset.manifest_sha256, class_map=train.dataset.class_map)
    save(output / "config.json", provenance)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    checkpoint_dir = PROJECT_ROOT / "checkpoints/milestone2/classification" / args.run_id
    start = perf_counter()
    result = fit(model, optimizer, train, val, checkpoint_dir, epochs=config["epochs"], patience=config["patience"], device="cpu")
    training_seconds = perf_counter() - start
    best = torch.load(result["best_checkpoint"], weights_only=True)
    model.load_state_dict(best["model"])
    metrics = evaluate(model, val, "cpu")
    with (output / "val_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "label", "prediction"])
        offset = 0
        with torch.inference_mode():
            for images, labels in val:
                predictions = model(images).argmax(1).tolist()
                for label, prediction in zip(labels.tolist(), predictions):
                    writer.writerow([val.dataset.records[offset]["image_id"], label, prediction])
                    offset += 1
    for name in ("history.json", "history.csv"):
        (output / name).write_bytes((checkpoint_dir / name).read_bytes())
    save(output / "metrics.json", dict(val=asdict(metrics), training_seconds=training_seconds,
         inference_ms_per_image=1000 * metrics.seconds / metrics.samples,
         inference_scope="full VAL evaluation including loading, preprocessing, forward, loss and metrics",
         best_epoch=best["epoch"], best_checkpoint=str(result["best_checkpoint"].relative_to(PROJECT_ROOT)),
         checkpoint_bytes=result["best_checkpoint"].stat().st_size, early_stopped=result["early_stopped"]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    history = result["history"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    for axis, key in zip(axes, ("loss", "accuracy", "macro_f1")):
        for split in ("train", "val"):
            axis.plot([r["epoch"] for r in history], [r[f"{split}_{key}"] for r in history], label=split)
        axis.set(xlabel="Epoch", title=key)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output / "curves.png", dpi=150)
    plt.close(fig)
    print(json.dumps(asdict(metrics)), flush=True)


if __name__ == "__main__":
    main()
