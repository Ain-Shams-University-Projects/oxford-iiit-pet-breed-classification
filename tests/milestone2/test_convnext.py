import torch
from src.milestone2.classification.convnext import build_model
from src.milestone2.classification.efficientnet import parameter_report


def test_output_parameters_training_step_checkpoint(tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(480)
        model = build_model(pretrained=False)
        report = parameter_report(model)
        assert report["total"] == 27848581
        assert report["trainable"] == report["total"] and report["frozen"] == 0
        images = torch.randn(2, 3, 224, 224)
        before = model.classifier[2].weight.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        logits = model(images)
        assert logits.shape == (2, 37) and torch.isfinite(logits).all()
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 36]))
        loss.backward()
        assert model.features[0][0].weight.grad is not None
        assert torch.isfinite(model.features[0][0].weight.grad).all()
        optimizer.step()
        assert not torch.equal(before, model.classifier[2].weight)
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
    from src.milestone2.classification import convnext
    calls = []

    def construct(*, weights):
        calls.append(weights)
        model = nn.Module()
        model.classifier = nn.Sequential(nn.Identity(), nn.Identity(), nn.Linear(768, 1000))
        return model

    monkeypatch.setattr(convnext, 'convnext_tiny', construct)
    assert convnext.build_model().classifier[2].out_features == 37
    assert calls == [convnext.WEIGHTS]

    def unavailable(**kwargs):
        raise OSError('weights unavailable')

    monkeypatch.setattr(convnext, 'convnext_tiny', unavailable)
    with pytest.raises(OSError, match='weights unavailable'):
        convnext.build_model()

