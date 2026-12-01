import numpy as np
import pytest

from src.method3_bovw.sift_features import (
    SIFT_DIMENSION,
    extract_sift_descriptors,
)


def test_sift_returns_correct_shape_and_dtype():
    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(300, 400, 3),
        dtype=np.uint8,
    )

    descriptors = extract_sift_descriptors(
        image,
        max_descriptors=20,
    )

    assert descriptors.ndim == 2
    assert descriptors.shape[1] == SIFT_DIMENSION
    assert descriptors.shape[0] <= 20
    assert descriptors.dtype == np.float32
    assert np.isfinite(descriptors).all()


def test_blank_image_returns_empty_descriptors():
    image = np.zeros(
        (224, 224, 3),
        dtype=np.uint8,
    )

    descriptors = extract_sift_descriptors(
        image
    )

    assert descriptors.shape == (
        0,
        SIFT_DIMENSION,
    )


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((224, 224), dtype=np.uint8),
        np.zeros((224, 224, 4), dtype=np.uint8),
        np.zeros((224, 224, 3), dtype=np.float32),
    ],
)
def test_invalid_images_are_rejected(image):
    with pytest.raises(ValueError):
        extract_sift_descriptors(image)


def test_invalid_max_descriptors_is_rejected():
    image = np.zeros(
        (224, 224, 3),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        extract_sift_descriptors(
            image,
            max_descriptors=0,
        )
