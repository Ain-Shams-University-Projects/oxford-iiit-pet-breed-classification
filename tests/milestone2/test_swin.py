import pytest
import torch
from src.milestone2.classification.swin import build_model, parameter_report


def test_output_parameters_training_step_checkpoint(tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(480)
        model = build_model(pretrained=False)
        report = parameter_report(model)
        assert report["total"] == 27547807
        assert report["trainable"] == report["total"] and report["frozen"] == 0
        images = torch.randn(2, 3, 224, 224)
        before = model.head.weight.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        logits = model(images)
        assert logits.shape == (2, 37) and torch.isfinite(logits).all()
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 36]))
        loss.backward()
        assert model.features[0][0].weight.grad is not None
        assert torch.isfinite(model.features[0][0].weight.grad).all()
        optimizer.step()
        assert not torch.equal(before, model.head.weight)
        model.eval()
        with torch.no_grad():
            expected = model(images)
        path = tmp_path / "model.pt"
        torch.save(model.state_dict(), path)
        restored = build_model(pretrained=False).eval()
        restored.load_state_dict(torch.load(path, weights_only=True))
        with torch.no_grad():
            torch.testing.assert_close(restored(images), expected, rtol=0, atol=0)
    finally:
        torch.set_num_threads(previous)


def test_official_weights_and_failure_are_explicit(monkeypatch):
    import pytest
    from torch import nn
    from src.milestone2.classification import swin
    calls = []

    def construct(*, weights):
        calls.append(weights)
        model = nn.Module()
        model.head = nn.Linear(768, 1000)
        return model

    monkeypatch.setattr(swin, 'swin_t', construct)
    assert swin.build_model().head.out_features == 37
    assert calls == [swin.Swin_T_Weights.IMAGENET1K_V1]

    def unavailable(**kwargs):
        raise OSError('weights unavailable')

    monkeypatch.setattr(swin, 'swin_t', unavailable)
    with pytest.raises(OSError, match='weights unavailable'):
        swin.build_model()


@pytest.mark.parametrize("architecture", ["swin_t", "convnext_tiny"])
def test_runner_artifacts_and_protection(tmp_path, monkeypatch, architecture):
    import json
    import sys
    import pytest
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from src.milestone2.classification import run_convnext, run_swin as runner

    entry = runner if architecture == "swin_t" else run_convnext
    weights_file = ("swin_t-704ceda3.pth" if architecture == "swin_t"
                    else run_convnext.WEIGHTS.url.rsplit("/", 1)[-1])

    config_path = tmp_path / 'configs/milestone2/initial_classification.json'
    config_path.parent.mkdir(parents=True)
    config = dict(seed=480, threads=1, learning_rate=0.0001, weight_decay=0.01,
                  batch_size=4, epochs=2, patience=5)
    config_path.write_text(json.dumps(config), encoding='utf-8')
    weights = tmp_path / 'checkpoints/milestone2/pretrained/checkpoints' / weights_file
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b'unit test fixture, not pretrained weights')
    monkeypatch.setattr(runner, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(entry, 'build_model', lambda: nn.Linear(2, 37))
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda *a, **kw: 'fixture' if kw.get('text') else b'')
    loaded = []

    def loader(split, **kwargs):
        assert split in ('train', 'val')
        loaded.append(split)
        dataset = TensorDataset(torch.eye(2).repeat(2, 1), torch.tensor([0, 1, 0, 1]))
        dataset.split = split
        dataset.tiny_size = kwargs.get('tiny_size')
        dataset.class_map = {str(i): {'label': i} for i in range(37)}
        dataset.manifest_sha256 = 'fixture'
        dataset.records = [{'image_id': f'{split}-{i}'} for i in range(4)]
        return DataLoader(dataset, batch_size=4, generator=torch.Generator().manual_seed(480))

    monkeypatch.setattr(runner, 'make_loader', loader)
    metric = runner.evaluate(nn.Linear(2, 37), loader('train'), 'cpu')
    monkeypatch.setattr(runner, 'tiny_subset_overfit', lambda *a, **kw:
                        dict(passed=True, image_ids=['train-0'], history=[metric]))
    previous_threads, previous_hub = torch.get_num_threads(), torch.hub.get_dir()
    try:
        monkeypatch.setattr(sys, 'argv', ['run_swin', 'checks'])
        entry.main()
        output = tmp_path / 'results/milestone2/runs' / f'{architecture}_initial_seed480'
        check_bytes = (output / 'checks.json').read_bytes()
        with pytest.raises(FileExistsError):
            entry.main()
        assert (output / 'checks.json').read_bytes() == check_bytes
        monkeypatch.setattr(sys, 'argv', ['run_swin', 'train'])
        entry.main()
        for name in ('config.json', 'checks.json', 'metrics.json', 'history.json',
                     'history.csv', 'val_predictions.csv', 'curves.png', 'status.json'):
            assert (output / name).stat().st_size > 0
        metrics = json.loads((output / 'metrics.json').read_bytes())
        assert metrics['val']['samples'] == 4
        assert (tmp_path / metrics['best_checkpoint']).is_file()
        assert (output / 'val_predictions.csv').read_text().splitlines()[1].startswith('val-0,')
        assert set(loaded) == {'train', 'val'}
        with pytest.raises(FileExistsError):
            entry.main()
        monkeypatch.setattr(sys, 'argv', ['run_swin', 'checks', '--run-id', '../escape'])
        with pytest.raises(SystemExit):
            entry.main()
    finally:
        torch.set_num_threads(previous_threads)
        torch.hub.set_dir(previous_hub)
