import numpy as np
import pytest
import torch
from torch import nn

from src.method2_transformer.transformer_features import (
    FEATURE_DIM,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_SIZE,
    build_frozen_swin_t,
    preprocess_transformer_image,
    transformer_features,
    transformer_feature_batch,
)


def test_preprocessing_shape_dtype_and_channel_order():
    image = np.zeros((12, 20, 3), dtype=np.uint8)
    image[..., 0] = 255

    tensor = preprocess_transformer_image(image)

    assert tensor.shape == (1, 3, INPUT_SIZE, INPUT_SIZE)
    assert tensor.dtype == torch.float32
    np.testing.assert_allclose(
        tensor[0, :, 0, 0].numpy(),
        (np.array([1.0, 0.0, 0.0]) - IMAGENET_MEAN) / IMAGENET_STD,
        atol=1e-6,
    )


def test_build_model_is_frozen_and_has_no_classifier():
    model = build_frozen_swin_t(weights=None)

    assert isinstance(model.head, nn.Identity)
    assert not model.training
    assert all(not parameter.requires_grad for parameter in model.parameters())


def test_untrained_model_returns_one_768_vector():
    model = build_frozen_swin_t(weights=None)
    image = np.full((32, 48, 3), 127, dtype=np.uint8)

    vector = transformer_features(image, model)

    assert vector.shape == (FEATURE_DIM,) == (768,)
    assert vector.dtype == np.float32
    assert np.isfinite(vector).all()


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((2, 2)),
        np.zeros((2, 2, 4)),
        np.full((1, 1, 3), np.nan),
        np.full((1, 1, 3), -1),
        np.full((1, 1, 3), 256),
    ],
)
def test_invalid_images_are_rejected(image):
    with pytest.raises(ValueError):
        preprocess_transformer_image(image)

def test_batch_returns_one_vector_per_image():
    model = build_frozen_swin_t(
        weights=None
    )

    images = [
        np.zeros(
            (32, 48, 3),
            dtype=np.uint8,
        ),
        np.full(
            (40, 25, 3),
            255,
            dtype=np.uint8,
        ),
    ]

    matrix = transformer_feature_batch(
        images,
        model,
    )

    assert matrix.shape == (
        2,
        FEATURE_DIM,
    )
    assert matrix.dtype == np.float32
    assert np.isfinite(matrix).all()


def test_empty_batch_is_rejected():
    model = build_frozen_swin_t(
        weights=None
    )

    with pytest.raises(ValueError):
        transformer_feature_batch(
            [],
            model,
        )
