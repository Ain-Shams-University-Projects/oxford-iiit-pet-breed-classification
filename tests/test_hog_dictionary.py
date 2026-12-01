import json

import numpy as np
import pytest

from src.method1_handcrafted.hog_dictionary import (
    hog_feature_dictionary,
    hog_feature_names,
)
from src.method1_handcrafted.hog_features import (
    hog_blocks,
    hog_features,
    pooled_hog_features,
)


def baseline_config(size):
    return {
        "name": f"baseline_{size}",
        "size": size,
        "filter": "none",
        "contrast": "none",
        "normalize": False,
    }


@pytest.mark.parametrize(
    "size, full_dimension",
    [
        (64, 1764),
        (96, 4356),
        (128, 8100),
    ],
)
@pytest.mark.parametrize(
    "pooled",
    [False, True],
)
def test_dictionary_matches_extractor(
    size, full_dimension, pooled
):
    image = np.random.default_rng(480).uniform(
        0.0,
        255.0,
        size=(size, size, 3),
    )

    dictionary = hog_feature_dictionary(
        baseline_config(size),
        pooled=pooled,
    )

    vector = (
        pooled_hog_features(image)
        if pooled
        else hog_features(image)
    )

    expected_dimension = (
        576 if pooled else full_dimension
    )

    columns = dictionary["columns"]

    assert dictionary["feature_count"] == expected_dimension
    assert len(columns) == len(vector)

    assert [
        entry["index"] for entry in columns
    ] == list(range(expected_dimension))

    names = [
        entry["name"] for entry in columns
    ]

    assert names == hog_feature_names(
        size,
        pooled=pooled,
    )

    assert len(set(names)) == expected_dimension

    blocks = hog_blocks(image)

    # Check selected entries across the vector,
    # including its final coordinate.
    selected = columns[::max(1, len(columns) // 13)]
    selected = selected + [columns[-1]]

    for entry in selected:
        cell_row, cell_column = (
            entry["local_cell_row_col"]
        )

        coordinate = (
            (cell_row * 2 + cell_column) * 9
            + entry["orientation_bin"]
        )

        if pooled:
            r0, r1, c0, c1 = (
                entry["block_grid_bounds"]
            )

            expected = blocks[
                r0:r1,
                c0:c1,
                coordinate,
            ].mean()
        else:
            row, column = entry["block_row_col"]

            expected = blocks[
                row,
                column,
                coordinate,
            ]

        np.testing.assert_allclose(
            vector[entry["index"]],
            expected,
            rtol=1e-12,
            atol=1e-14,
        )


def test_known_full_hog_names():
    names = hog_feature_names(128)

    assert names[0] == (
        "hog.br00.bc00.cr0.cc0.bin_00"
    )

    assert names[9] == (
        "hog.br00.bc00.cr0.cc1.bin_00"
    )

    assert names[36] == (
        "hog.br00.bc01.cr0.cc0.bin_00"
    )

    assert names[-1] == (
        "hog.br14.bc14.cr1.cc1.bin_08"
    )


def test_known_pooled_region_bounds():
    dictionary = hog_feature_dictionary(
        baseline_config(128),
        pooled=True,
    )

    columns = dictionary["columns"]

    # A 15-block axis partitions into 4,4,4,3.
    assert columns[0]["block_grid_bounds"] == [
        0, 4, 0, 4
    ]

    assert columns[-1]["block_grid_bounds"] == [
        12, 15, 12, 15
    ]

    assert columns[-1]["name"] == (
        "pooled_hog.pr03.pc03.cr1.cc1.bin_08"
    )


def test_dictionary_is_json_serializable(tmp_path):
    dictionary = hog_feature_dictionary(
        baseline_config(64),
        pooled=True,
    )

    path = tmp_path / "dictionary.json"

    path.write_text(
        json.dumps(dictionary, indent=2),
        encoding="utf-8",
    )

    restored = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert restored == dictionary


def test_preprocessing_configuration_is_preserved():
    config = {
        "name": "gaussian_96",
        "size": 96,
        "filter": "gaussian",
        "contrast": "none",
        "normalize": False,
    }

    dictionary = hog_feature_dictionary(config)

    definition = dictionary[
        "preprocessing_definitions"
    ]["gaussian_96"]

    assert definition["settings"] == config

    assert all(
        entry["preprocessing"] == "gaussian_96"
        and entry["resolution"] == [96, 96]
        for entry in dictionary["columns"]
    )


@pytest.mark.parametrize(
    "size",
    [True, 0, 65, 128.0],
)
def test_invalid_sizes_are_rejected(size):
    with pytest.raises(ValueError):
        hog_feature_names(size)


@pytest.mark.parametrize(
    "pooled",
    [0, "yes"],
)
def test_invalid_pooled_flags_are_rejected(pooled):
    with pytest.raises(ValueError):
        hog_feature_names(128, pooled=pooled)
