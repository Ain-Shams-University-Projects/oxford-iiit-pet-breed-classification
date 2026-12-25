"""Fine-tuned Milestone 2 Swin-Tiny; independent of frozen feature extraction."""
from torch import nn
from torchvision.models import Swin_T_Weights, swin_t

from .efficientnet import parameter_report


def build_model(*, pretrained=True):
    """Load official ImageNet weights and replace the head with 37 raw logits.

    All backbone and head parameters remain trainable. Download failures raise;
    random initialization is available explicitly for offline mechanics tests only.
    """
    model = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1 if pretrained else None)
    model.head = nn.Linear(model.head.in_features, 37)
    return model
