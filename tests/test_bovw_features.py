import numpy as np
import pytest

from src.method3_bovw.bovw_features import bovw_histogram


def test_histogram_assigns_nearest_words():
    vocabulary = np.stack([
        np.zeros(128, dtype=np.float32),
        np.full(128, 10, dtype=np.float32),
        np.full(128, 20, dtype=np.float32),
    ])

    descriptors = np.stack([
        np.full(128, 1, dtype=np.float32),
        np.full(128, 2, dtype=np.float32),
        np.full(128, 11, dtype=np.float32),
        np.full(128, 19, dtype=np.float32),
    ])

    histogram = bovw_histogram(
        descriptors,
        vocabulary,
    )

    np.testing.assert_allclose(
        histogram,
        [0.5, 0.25, 0.25],
    )


def test_histogram_is_l1_normalised():
    rng = np.random.default_rng(42)

    descriptors = rng.random(
        (20, 128),
        dtype=np.float32,
    )

    vocabulary = rng.random(
        (5, 128),
        dtype=np.float32,
    )

    histogram = bovw_histogram(
        descriptors,
        vocabulary,
    )

    np.testing.assert_allclose(
        histogram.sum(),
        1.0,
    )


def test_empty_descriptors_return_zeros():
    descriptors = np.empty(
        (0, 128),
        dtype=np.float32,
    )

    vocabulary = np.zeros(
        (10, 128),
        dtype=np.float32,
    )

    histogram = bovw_histogram(
        descriptors,
        vocabulary,
    )

    assert histogram.shape == (10,)
    assert np.all(histogram == 0)


def test_histogram_shape_and_dtype():
    descriptors = np.zeros(
        (3, 128),
        dtype=np.float32,
    )

    vocabulary = np.zeros(
        (7, 128),
        dtype=np.float32,
    )

    histogram = bovw_histogram(
        descriptors,
        vocabulary,
    )

    assert histogram.shape == (7,)
    assert histogram.dtype == np.float32


@pytest.mark.parametrize(
    "descriptors",
    [
        np.zeros((128,), dtype=np.float32),
        np.zeros((10, 127), dtype=np.float32),
        np.full((10, 128), np.nan, dtype=np.float32),
    ],
)
def test_invalid_descriptors_are_rejected(
    descriptors,
):
    vocabulary = np.zeros(
        (10, 128),
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        bovw_histogram(
            descriptors,
            vocabulary,
        )
