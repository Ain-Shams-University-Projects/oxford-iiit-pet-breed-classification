import numpy as np
import pytest

from src.preprocessing.contrast import (
    contrast_rgb,
    contrast_stretch,
    equalize_histogram,
    histogram256,
)


def test_histogram_counts_repeated_values_and_endpoints():
    image = np.array(
        [[0, 0, 1], [127, 255, 255]],
        dtype=np.uint8,
    )
    expected = np.zeros(256, dtype=np.int64)
    expected[[0, 1, 127, 255]] = [2, 1, 1, 2]

    actual = histogram256(image)

    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.int64
    assert actual.sum() == image.size


def test_histogram_rounds_half_up():
    image = np.array(
        [[0.49, 0.5, 254.49, 254.5, 255.0]]
    )
    expected = np.zeros(256, dtype=np.int64)
    expected[[0, 1, 254, 255]] = [1, 1, 1, 2]

    np.testing.assert_array_equal(
        histogram256(image), expected
    )


def test_equalization_matches_hand_calculated_cdf():
    image = np.array(
        [[10, 10, 20, 30]], dtype=np.uint8
    )
    expected = np.array(
        [[0.0, 0.0, 127.5, 255.0]]
    )

    np.testing.assert_allclose(
        equalize_histogram(image), expected
    )


def test_stretch_matches_hand_calculated_values():
    image = np.array(
        [[40.0, 60.0, 120.0]]
    )

    np.testing.assert_allclose(
        contrast_stretch(image),
        [[0.0, 63.75, 255.0]],
    )


@pytest.mark.parametrize(
    "function,value",
    [
        (function, value)
        for function in (
            equalize_histogram, contrast_stretch
        )
        for value in (0.0, 73.25, 255.0)
    ],
)
def test_constant_planes_are_preserved(function, value):
    image = np.full((2, 3), value)

    result = function(image)

    assert result.dtype == np.float64
    assert not np.shares_memory(image, result)
    np.testing.assert_array_equal(result, image)


def test_single_histogram_bin_preserves_sublevel_variation():
    image = np.array(
        [[10.1, 10.2, 10.3]]
    )

    np.testing.assert_array_equal(
        equalize_histogram(image), image
    )


def test_equalization_is_monotonic():
    image = np.arange(
        256, dtype=np.uint8
    ).reshape(16, 16)

    result = equalize_histogram(image)

    assert np.all(np.diff(result.ravel()) >= 0)
    np.testing.assert_allclose(
        result, image, atol=1e-12
    )


@pytest.mark.parametrize(
    "method,expected_values",
    [
        ("equalize", [0.0, 0.0, 127.5, 255.0]),
        ("stretch", [0.0, 0.0, 63.75, 255.0]),
    ],
)
def test_rgb_changes_value_and_preserves_channel_ratios(
    method, expected_values
):
    image = np.array(
        [[
            [40, 20, 10],
            [40, 20, 10],
            [60, 30, 15],
            [120, 60, 30],
        ]],
        dtype=np.uint8,
    )
    original = image.copy()

    result = contrast_rgb(image, method)

    red = np.array([expected_values])
    expected = np.stack(
        [red, red / 2, red / 4],
        axis=-1,
    )

    assert result.shape == image.shape
    assert result.dtype == np.float64
    assert result.min() >= 0
    assert result.max() <= 255

    np.testing.assert_allclose(
        result, expected, atol=1e-3
    )
    np.testing.assert_array_equal(
        image, original
    )


def test_rgb_none_is_exact_and_independent():
    image = np.array(
        [[[10, 80, 240]]],
        dtype=np.uint8,
    )

    result = contrast_rgb(image, "none")

    assert result.dtype == np.float64
    assert not np.shares_memory(image, result)
    np.testing.assert_array_equal(result, image)


@pytest.mark.parametrize(
    "function,image",
    [
        (function, image)
        for function in (
            histogram256,
            equalize_histogram,
            contrast_stretch,
        )
        for image in (
            np.empty((0, 2)),
            np.array([[-1.0]]),
            np.array([[256.0]]),
            np.array([[np.nan]]),
            np.zeros((2, 2, 3)),
        )
    ],
)
def test_invalid_planes_are_rejected(function, image):
    with pytest.raises(ValueError):
        function(image)


def test_unknown_rgb_method_is_rejected():
    with pytest.raises(ValueError):
        contrast_rgb(
            np.zeros((2, 2, 3)), "automatic"
        )
