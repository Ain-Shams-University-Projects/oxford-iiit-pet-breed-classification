"""EfficientNet-B0 with a breed head; no silent random-weight fallback."""
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def build_model(*, pretrained=True):
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 37)
    return model


def parameter_report(model):
    return {
        "total": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "frozen": sum(p.numel() for p in model.parameters() if not p.requires_grad),
        "state_bytes": sum(t.numel() * t.element_size() for t in model.state_dict().values()),
        "trainable_names": [n for n, p in model.named_parameters() if p.requires_grad],
        "frozen_names": [n for n, p in model.named_parameters() if not p.requires_grad],
    }
