import json

import pytest
import torch

from src.milestone2.segmentation.select_lr import digest, search, selection_key


def test_validation_only_search_uses_equal_budgets_and_records_winner(tmp_path):
    used = []
    initializations = []
    baselines = {1e-4: 0.65, 3e-5: 0.70, 3e-4: 0.60}

    def dataset(split):
        used.append(split)
        return torch.utils.data.TensorDataset(torch.zeros(2, 1))

    def model():
        layer = torch.nn.Linear(1, 1)
        initializations.append(layer.weight.item())
        return layer

    def epoch_step(model, loader, device, optimizer=None):
        if optimizer is not None:
            model.rate = optimizer.param_groups[0]["lr"]
            return {"loss": 1.0}
        return {"mean_iou": baselines[model.rate]}

    output = tmp_path / "isolated-run"
    selected = search(output, dataset, model, torch.device("cpu"), {}, epochs=2, epoch_step=epoch_step)
    assert used == ["train", "val"]
    assert len(initializations) == 3 and len(set(initializations)) == 1
    assert (selected["learning_rate"], selected["epoch"]) == (3e-5, 1)
    assert selected["checkpoint_sha256"] == digest(output / selected["checkpoint"])
    assert json.loads((output / "selection.json").read_text())["selected"] == selected
    for trial in range(1, 4):
        assert len(json.loads((output / f"trial_{trial:02d}/history.json").read_text())) == 2
    with pytest.raises(FileExistsError):
        search(output, dataset, model, torch.device("cpu"), {}, epochs=2, epoch_step=epoch_step)


def test_reject_nonfinite_validation_score():
    with pytest.raises(ValueError, match="Invalid validation"):
        selection_key({"val": {"mean_iou": float("nan")}, "epoch": 1, "trial": 1})
