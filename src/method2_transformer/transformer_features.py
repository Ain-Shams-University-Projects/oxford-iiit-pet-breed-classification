"""Frozen ImageNet Swin-Tiny feature extraction for Method 2."""

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import Swin_T_Weights, swin_t


BACKBONE_NAME = "torchvision.swin_t"
WEIGHTS_NAME = "Swin_T_Weights.IMAGENET1K_V1"
INPUT_SIZE = 224
FEATURE_DIM = 768
IMAGENET_MEAN = np.array(
    [0.485, 0.456, 0.406], dtype=np.float32
)
IMAGENET_STD = np.array(
    [0.229, 0.224, 0.225], dtype=np.float32
)


def preprocess_transformer_image(image):
    """Convert one RGB image in [0,255] to a normalized 1x3x224x224 tensor."""
    array = np.asarray(image)

    if (
        array.ndim != 3
        or array.shape[2] != 3
        or min(array.shape[:2]) == 0
        or array.dtype.kind not in "uif"
    ):
        raise ValueError("Expected a nonempty numeric RGB image")

    array = array.astype(np.float32, copy=False)

    if (
        not np.isfinite(array).all()
        or np.any((array < 0) | (array > 255))
    ):
        raise ValueError("RGB values must be finite and within [0,255]")

    resized = cv2.resize(
        array,
        (INPUT_SIZE, INPUT_SIZE),
        interpolation=cv2.INTER_AREA,
    )
    scaled = resized / 255.0
    normalized = (scaled - IMAGENET_MEAN) / IMAGENET_STD

    # NumPy/OpenCV use HWC; PyTorch image models expect NCHW.
    tensor = torch.from_numpy(
        np.ascontiguousarray(normalized.transpose(2, 0, 1))
    ).unsqueeze(0)

    return tensor


def build_frozen_swin_t(weights=Swin_T_Weights.IMAGENET1K_V1):
    """Build an evaluation-only Swin-Tiny returning its 768-D pooled embedding."""
    model = swin_t(weights=weights)
    model.head = nn.Identity()
    model.requires_grad_(False)
    model.eval()
    return model


def transformer_features(image, model, device="cpu"):
    """Return one finite float32 Swin-Tiny feature vector for an RGB image."""
    tensor = preprocess_transformer_image(image).to(device)
    model = model.to(device)
    model.eval()

    with torch.inference_mode():
        output = model(tensor)

    vector = output.detach().cpu().numpy().reshape(-1).astype(np.float32)

    if vector.shape != (FEATURE_DIM,) or not np.isfinite(vector).all():
        raise ValueError("Invalid transformer feature vector")

    return vector

def transformer_feature_batch(
    images,
    model,
    device="cpu",
):
    """Return one 768-D feature row for every RGB image."""
    images = list(images)

    if not images:
        raise ValueError(
            "Expected at least one image"
        )

    tensors = [
        preprocess_transformer_image(image)
        for image in images
    ]

    batch = torch.cat(
        tensors,
        dim=0,
    ).to(device)

    model = model.to(device)
    model.eval()

    with torch.inference_mode():
        output = model(batch)

    matrix = (
        output.detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    expected_shape = (
        len(images),
        FEATURE_DIM,
    )

    if (
        matrix.shape != expected_shape
        or not np.isfinite(matrix).all()
    ):
        raise ValueError(
            "Invalid transformer feature matrix"
        )

    return matrix
