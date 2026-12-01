import numpy as np
import pytest

from src.preprocessing.contrast import (
    contrast_rgb,
    normalize_intensity,
)
from src.preprocessing.resizing import resize_image


def test_normalization_matches_hand_calculated_z_scores():
    image = np.array([[0.0, 2.0]])

    result = normalize_intensity(image)

    np.testing.assert_allclose(
        result, [[85.0, 170.0]]
    )
    np.testing.assert_allclose(
        result.mean(), 127.5
    )
    np.testing.assert_allclose(
        result.std(ddof=0), 42.5
    )
    assert result.dtype == np.float64


def test_normalization_is_invariant_to_positive_affine_changes():
    image = np.array(
        [[20.0, 30.0, 70.0, 100.0]]
    )
    original = image.copy()

    np.testing.assert_allclose(
        normalize_intensity(image),
        normalize_intensity(2 * image + 5),
    )
    np.testing.assert_array_equal(
        image, original
    )


@pytest.mark.parametrize(
    "value", [0.0, 73.25, 255.0]
)
def test_normalization_preserves_constant_planes(value):
    image = np.full((2, 3), value)

    result = normalize_intensity(image)

    np.testing.assert_array_equal(
        result, image
    )
    assert not np.shares_memory(result, image)


def test_normalization_preserves_near_constant_planes():
    image = np.array(
        [[40.0, 40.0 + 1e-10]]
    )

    np.testing.assert_array_equal(
        normalize_intensity(image),
        image,
    )


def test_normalization_clips_extreme_z_scores():
    image = np.zeros((10, 10))
    image[-1, -1] = 255

    result = normalize_intensity(image)

    np.testing.assert_allclose(
        result[-1, -1], 255.0
    )

    expected_background = (
        127.5 - 42.5 / np.sqrt(99)
    )
    np.testing.assert_allclose(
        result.ravel()[:-1],
        expected_background,
    )


def test_rgb_normalization_preserves_nonblack_channel_ratios():
    image = np.array(
        [[[20, 10, 5], [100, 50, 25]]],
        dtype=np.uint8,
    )
    original = image.copy()

    red = np.array([[85.0, 170.0]])
    expected = np.stack(
        [red, red / 2, red / 4],
        axis=-1,
    )

    result = contrast_rgb(
        image, "normalize"
    )

    np.testing.assert_allclose(
        result, expected, atol=1e-3
    )
    np.testing.assert_array_equal(
        image, original
    )


@pytest.mark.parametrize(
    "image",
    [
        np.array([[-1.0]]),
        np.array([[256.0]]),
        np.array([[np.nan]]),
        np.zeros((2, 2, 3)),
    ],
)
def test_normalization_rejects_invalid_planes(image):
    with pytest.raises(ValueError):
        normalize_intensity(image)


def test_area_resize_matches_block_averages():
    image = np.arange(
        16, dtype=np.uint8
    ).reshape(4, 4)

    expected = [
        [2.5, 4.5],
        [10.5, 12.5],
    ]

    np.testing.assert_allclose(
        resize_image(image, 2),
        expected,
    )


def test_rgb_area_resize_keeps_channels_separate():
    plane = np.arange(
        16, dtype=np.uint8
    ).reshape(4, 4)

    image = np.stack(
        [plane, plane + 20, plane + 40],
        axis=-1,
    )
    expected_plane = np.array(
        [[2.5, 4.5], [10.5, 12.5]]
    )
    expected = np.stack(
        [
            expected_plane,
            expected_plane + 20,
            expected_plane + 40,
        ],
        axis=-1,
    )

    np.testing.assert_allclose(
        resize_image(image, 2),
        expected,
    )


def test_linear_upsize_matches_hand_calculated_values():
    image = np.array(
        [[0.0, 10.0], [20.0, 30.0]]
    )
    expected = [
        [0.0, 5.0, 10.0],
        [10.0, 15.0, 20.0],
        [20.0, 25.0, 30.0],
    ]

    np.testing.assert_allclose(
        resize_image(image, 3),
        expected,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "size", [64, 96, 128]
)
def test_required_resolutions_preserve_constant_rgb(size):
    image = np.tile(
        np.array([10, 100, 250], dtype=np.uint8),
        (5, 7, 1),
    )
    original = image.copy()

    result = resize_image(image, size)

    assert result.shape == (size, size, 3)
    assert result.dtype == np.float64

    np.testing.assert_allclose(
        result,
        np.broadcast_to(
            [10, 100, 250], result.shape
        ),
        atol=1e-10,
    )
    np.testing.assert_array_equal(
        image, original
    )


def test_same_size_returns_independent_output():
    image = np.arange(
        12, dtype=np.uint8
    ).reshape(2, 2, 3)

    result = resize_image(image, 2)

    np.testing.assert_allclose(
        result, image
    )
    assert not np.shares_memory(result, image)


@pytest.mark.parametrize(
    "size", [0, -1, 2.5, True]
)
def test_invalid_resize_sizes_are_rejected(size):
    with pytest.raises(ValueError):
        resize_image(
            np.zeros((2, 2)), size
        )


@pytest.mark.parametrize(
    "image",
    [
        np.array([[np.nan]]),
        np.zeros((2, 2, 4)),
        np.empty((2, 0)),
        np.array([[-1.0]]),
        np.array([[256.0]]),
    ],
)
def test_resize_rejects_invalid_images(image):
    with pytest.raises(ValueError):
        resize_image(image, 64)
