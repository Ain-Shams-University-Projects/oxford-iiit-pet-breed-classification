import numpy as np
import pytest

from src.preprocessing.filters import (
    gaussian_filter,
    gaussian_kernel,
    mean_filter,
    median_filter,
)


FILTERS = (
    mean_filter,
    gaussian_filter,
    median_filter,
)


def test_mean_has_hand_calculated_reflect_boundaries():
    image = np.array(
        [[1, 2], [3, 4]],
        dtype=np.uint8,
    )
    expected = np.array(
        [[3, 8 / 3], [7 / 3, 2]]
    )

    np.testing.assert_allclose(
        mean_filter(image),
        expected,
        atol=1e-12,
    )


def test_median_has_hand_calculated_reflect_boundaries():
    image = np.array(
        [[1, 2], [3, 4]],
        dtype=np.uint8,
    )

    np.testing.assert_array_equal(
        median_filter(image),
        [[3, 3], [2, 2]],
    )


def test_gaussian_kernel_matches_analytic_example():
    sigma = 1.0 / np.sqrt(2.0 * np.log(2.0))
    expected = np.array(
        [[1, 2, 1], [2, 4, 2], [1, 2, 1]]
    ) / 16

    actual = gaussian_kernel(3, sigma)

    np.testing.assert_allclose(
        actual, expected, atol=1e-14
    )
    np.testing.assert_allclose(
        actual.sum(), 1.0, atol=1e-14
    )


def test_mean_impulse_response():
    image = np.zeros(
        (5, 5), dtype=np.uint8
    )
    image[2, 2] = 9

    expected = np.zeros((5, 5))
    expected[1:4, 1:4] = 1

    np.testing.assert_allclose(
        mean_filter(image),
        expected,
        atol=1e-12,
    )


def test_gaussian_impulse_response():
    image = np.zeros(
        (5, 5), dtype=np.uint8
    )
    image[2, 2] = 16
    sigma = 1.0 / np.sqrt(2.0 * np.log(2.0))

    expected = np.zeros((5, 5))
    expected[1:4, 1:4] = [
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1],
    ]

    np.testing.assert_allclose(
        gaussian_filter(image, sigma=sigma),
        expected,
        atol=1e-12,
    )


def test_median_removes_isolated_impulse():
    image = np.zeros(
        (5, 5), dtype=np.uint8
    )
    image[2, 2] = 255

    np.testing.assert_array_equal(
        median_filter(image),
        np.zeros((5, 5)),
    )


@pytest.mark.parametrize("function", FILTERS)
def test_constant_rgb_preserves_channels_and_input(function):
    image = np.tile(
        np.array([10, 80, 240], dtype=np.uint8),
        (4, 5, 1),
    )
    original = image.copy()

    actual = function(image)

    assert actual.shape == image.shape
    assert actual.dtype == np.float64
    assert np.all(np.isfinite(actual))
    assert actual.min() >= 0
    assert actual.max() <= 255

    np.testing.assert_allclose(
        actual, original, atol=1e-12
    )
    np.testing.assert_array_equal(
        image, original
    )


@pytest.mark.parametrize(
    "function,value",
    [
        (function, value)
        for function in FILTERS
        for value in (0, 255)
    ],
)
def test_single_pixel_constant_image(function, value):
    image = np.array(
        [[value]], dtype=np.uint8
    )

    np.testing.assert_allclose(
        function(image),
        image,
        atol=1e-12,
    )


@pytest.mark.parametrize("function", FILTERS)
def test_linear_ramp_interior_is_preserved(function):
    image = np.arange(
        25, dtype=np.uint8
    ).reshape(5, 5)

    np.testing.assert_allclose(
        function(image)[1:-1, 1:-1],
        image[1:-1, 1:-1],
        atol=1e-12,
    )


@pytest.mark.parametrize("function", FILTERS)
def test_size_one_is_identity_with_independent_output(function):
    image = np.array(
        [[0, 120, 255]], dtype=np.uint8
    )

    result = function(image, kernel_size=1)

    np.testing.assert_allclose(
        result, image, atol=1e-12
    )
    assert result.dtype == np.float64
    assert not np.shares_memory(result, image)


@pytest.mark.parametrize(
    "function,kwargs",
    [
        (mean_filter, {"kernel_size": 2}),
        (median_filter, {"kernel_size": 0}),
        (gaussian_filter, {"sigma": 0}),
        (gaussian_filter, {"sigma": np.nan}),
    ],
)
def test_invalid_parameters_are_rejected(function, kwargs):
    with pytest.raises(ValueError):
        function(
            np.zeros((3, 3), dtype=np.uint8),
            **kwargs,
        )


@pytest.mark.parametrize(
    "function,image",
    [
        (function, image)
        for function in FILTERS
        for image in (
            np.array([[np.nan]]),
            np.zeros((2, 2, 4)),
        )
    ],
)
def test_invalid_images_are_rejected(function, image):
    with pytest.raises(ValueError):
        function(image)
