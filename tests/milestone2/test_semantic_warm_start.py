import json
from pathlib import Path

import pytest
import torch

from src.milestone2.segmentation import warm_start
from src.milestone2.segmentation.select_lr import digest


def test_warm_start_recovers_optimizer_and_retains_epoch_one_candidate(tmp_path, monkeypatch):
    source = tmp_path / "source"
    out = tmp_path / "output"
    source.mkdir()
    out.mkdir()
    manifest = tmp_path / "splits/split_manifest.json"
    manifest.parent.mkdir()
    manifest.write_text("{}")
    historical = tmp_path / "milestone2/stage07/history.json"
    historical.parent.mkdir(parents=True)
    historical.write_text('[{"epoch":10,"val":{"mean_iou":0.77}}]')
    config = dict(epoch=1, learning_rate=3e-4, optimizer="AdamW", device="cpu", splits=["train", "val"],
                  torch_version=str(torch.__version__), split_manifest_sha256=digest(manifest),
                  threads=torch.get_num_threads(), seed=480, weight_decay=1e-4, batch_size=4)
    (source / "config.json").write_text(json.dumps(config))
    original = source / "best.pt"
    torch.save(dict(model=torch.nn.Linear(1, 1).state_dict(), epoch=1, learning_rate=3e-4,
                    train=dict(loss=0.3, seconds=2), val=dict(mean_iou=0.75, loss=0.4, seconds=1)), original)
    monkeypatch.setattr(warm_start, "ROOT", tmp_path)
    monkeypatch.setattr(warm_start, "OUTPUT", out)
    monkeypatch.setattr(warm_start, "SOURCE", source)
    monkeypatch.setattr(warm_start, "SOURCE_SHA", digest(original))
    monkeypatch.setattr(warm_start.run, "deeplabv3_mobilenet_v3_large", lambda **kwargs: torch.nn.Linear(1, 1))
    used_splits = []
    steps = []
    interrupt = True

    def make_dataset(split):
        used_splits.append(split)
        return torch.zeros({"train": 2944, "val": 736}[split], 1)

    def fake_epoch(model, loader, device, optimizer=None):
        if optimizer is None:
            return dict(mean_iou=0.7, loss=0.5, seconds=1)
        saved = next(iter(optimizer.state.values()), {})
        steps.append(int(saved["step"]) if saved else 0)
        if interrupt and steps[-1] == 1:
            raise RuntimeError("simulated interruption")
        optimizer.zero_grad()
        model(torch.ones(1, 1)).sum().backward()
        optimizer.step()
        return dict(loss=0.3, seconds=2)

    monkeypatch.setattr(warm_start.run, "Pets", make_dataset)
    monkeypatch.setattr(warm_start.run, "epoch", fake_epoch)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        warm_start.train(False, lambda *args, **kwargs: None)
    state = torch.load(out / "latest.pt", weights_only=True)
    assert state["epoch"] == 2 and state["optimizer"]["state"]
    assert set(state["rng"]) == {"python", "numpy", "torch", "cuda", "loaders"}
    interrupt = False
    assert warm_start.train(True, lambda *args, **kwargs: None) == 5
    assert steps == [0, 1, 1, 2, 3]
    assert used_splits == ["train", "val"] * 2
    comparison = json.loads((out / "validation_comparison.json").read_text())
    assert comparison["warm_start"]["best_epoch"] == 1
    assert not comparison["recommend_warm_start_checkpoint"]
    assert digest(out / "best.pt") == digest(original)
