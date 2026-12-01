from pathlib import Path

import numpy as np
import pytest

from src.method1_handcrafted.colour_features import (
    colour_feature_names,
    colour_features,
)
from src.method1_handcrafted.glcm_features import (
    glcm_feature_names,
    glcm_features,
)
from src.method1_handcrafted.handcrafted_features import (
    handcrafted_feature_names,
    handcrafted_feature_slices,
    handcrafted_features,
)
from src.method1_handcrafted.hog_dictionary import hog_feature_names
from src.method1_handcrafted.hog_features import (
    hog_features,
    pooled_hog_features,
)
from src.method1_handcrafted.lbp_features import (
    lbp_feature_names,
    lbp_features,
)
from src.preprocessing.pipeline import (
    load_experiments,
    preprocess_image,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "size, expected_dimension",
    [
        (64, 2640),
        (96, 5232),
        (128, 8976),
    ],
)
def test_combined_features_preserve_subgroups(
    size, expected_dimension
):
    image = np.random.default_rng(480).uniform(
        0.0,
        255.0,
        size=(size, size, 3),
    )

    before = image.copy()

    vector = handcrafted_features(image)
    ranges = handcrafted_feature_slices(size)
    names = handcrafted_feature_names(size)

    assert vector.shape == (expected_dimension,)
    assert vector.dtype == np.float64
    assert np.isfinite(vector).all()

    assert len(names) == expected_dimension
    assert len(set(names)) == expected_dimension

    expected = {
        "colour": (
            colour_features(image),
            colour_feature_names(),
        ),
        "lbp": (
            lbp_features(image),
            lbp_feature_names(),
        ),
        "glcm": (
            glcm_features(image),
            glcm_feature_names(),
        ),
        "hog": (
            hog_features(image),
            hog_feature_names(size, pooled=False),
        ),
        "pooled_hog": (
            pooled_hog_features(image),
            hog_feature_names(size, pooled=True),
        ),
    }

    for subgroup, (values, subgroup_names) in expected.items():
        start, stop = ranges[subgroup]

        np.testing.assert_array_equal(
            vector[start:stop],
            values,
        )

        assert names[start:stop] == subgroup_names

    np.testing.assert_array_equal(
        image,
        before,
    )


def test_known_128_column_ranges():
    assert handcrafted_feature_slices(128) == {
        "colour": [0, 90],
        "lbp": [90, 260],
        "glcm": [260, 300],
        "hog": [300, 8400],
        "pooled_hog": [8400, 8976],
    }


@pytest.mark.parametrize(
    "size",
    [64, 96, 128],
)
def test_ranges_are_contiguous_and_cover_vector(size):
    ranges = handcrafted_feature_slices(size)

    previous_stop = 0

    for start, stop in ranges.values():
        assert start == previous_stop
        assert stop > start

        previous_stop = stop

    assert previous_stop == len(
        handcrafted_feature_names(size)
    )


def test_all_preprocessing_configurations_are_compatible():
    # A deterministic synthetic RGB image.
    image = (
        np.arange(128 * 160 * 3)
        .reshape(128, 160, 3)
        % 256
    ).astype(np.uint8)

    before = image.copy()

    configurations = load_experiments(
        PROJECT_ROOT / "configs" / "preprocessing.json"
    )

    for config in configurations:
        processed = preprocess_image(image, config)
        processed_before = processed.copy()

        vector = handcrafted_features(processed)

        expected_dimension = (
            handcrafted_feature_slices(config["size"])
            ["pooled_hog"][1]
        )

        assert vector.shape == (expected_dimension,)
        assert np.isfinite(vector).all()

        np.testing.assert_array_equal(
            processed,
            processed_before,
        )

    np.testing.assert_array_equal(image, before)


def test_extraction_is_repeatable():
    image = np.random.default_rng(480).integers(
        0,
        256,
        size=(64, 64, 3),
        dtype=np.uint8,
    )

    np.testing.assert_array_equal(
        handcrafted_features(image),
        handcrafted_features(image),
    )


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((64, 64)),
        np.zeros((64, 96, 3)),
        np.zeros((65, 65, 3)),
        np.zeros((64, 64, 4)),
        np.full((64, 64, 3), np.nan),
        np.full((64, 64, 3), -1.0),
    ],
)
def test_invalid_images_are_rejected(image):
    with pytest.raises(ValueError):
        handcrafted_features(image)
