"""ImageNet-pretrained ConvNeXt-Tiny for 37 pet breeds."""

from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

WEIGHTS = ConvNeXt_Tiny_Weights.IMAGENET1K_V1


def build_model(*, pretrained=True):
    model = convnext_tiny(weights=WEIGHTS if pretrained else None)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, 37)
    return model
