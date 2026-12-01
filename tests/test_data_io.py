import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.common.data_io import (
    load_rgb,
    load_sample,
    load_split,
    load_trimap,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_rgb_order_and_fresh_arrays(tmp_path):
    expected = np.array(
        [[[255, 0, 0], [0, 0, 255]]],
        dtype=np.uint8,
    )

    # PNG bytes inside a .jpg file also occur in this dataset.
    path = tmp_path / "colour.jpg"
    Image.fromarray(expected).save(path, format="PNG")

    first = load_rgb(path)
    second = load_rgb(path)

    assert first.dtype == np.uint8
    assert first.shape == (1, 2, 3)
    assert np.array_equal(first, expected)

    first[:] = 0

    assert np.array_equal(second, expected)
    assert np.array_equal(load_rgb(path), expected)


@pytest.mark.parametrize(
    "source, expected",
    [
        (
            np.array([[0, 255]], dtype=np.uint8),
            np.array(
                [[[0, 0, 0], [255, 255, 255]]],
                dtype=np.uint8,
            ),
        ),
        (
            np.array(
                [[[1, 2, 3, 0]]],
                dtype=np.uint8,
            ),
            np.array(
                [[[1, 2, 3]]],
                dtype=np.uint8,
            ),
        ),
    ],
)
def test_grayscale_and_rgba_conversion(
    tmp_path, source, expected
):
    path = tmp_path / "source.png"
    Image.fromarray(source).save(path)

    actual = load_rgb(path)

    assert actual.dtype == np.uint8
    assert np.array_equal(actual, expected)


def test_palette_trimap_preserves_ids(tmp_path):
    expected = np.array(
        [[1, 2], [3, 2]],
        dtype=np.uint8,
    )

    mask = Image.frombytes(
        "P", (2, 2), expected.tobytes()
    )
    mask.putpalette([0] * 768)

    path = tmp_path / "palette_mask.png"
    mask.save(path)

    actual = load_trimap(path)

    assert actual.dtype == np.uint8
    assert np.array_equal(actual, expected)


def test_background_only_trimap_is_retained(tmp_path):
    expected = np.full(
        (2, 3), 2, dtype=np.uint8
    )
    path = tmp_path / "background.png"
    Image.fromarray(expected).save(path)

    assert np.array_equal(
        load_trimap(path), expected
    )


def test_invalid_trimap_labels_are_rejected(tmp_path):
    values = np.array(
        [[0, 255]], dtype=np.uint8
    )
    path = tmp_path / "invalid.png"
    Image.fromarray(values).save(path)

    with pytest.raises(ValueError, match="Invalid raw trimap"):
        load_trimap(path)


def test_image_trimap_size_mismatch_is_rejected(tmp_path):
    image_path = tmp_path / "image.png"
    mask_path = tmp_path / "mask.png"

    Image.fromarray(
        np.zeros((2, 3, 3), dtype=np.uint8)
    ).save(image_path)
    Image.fromarray(
        np.full((3, 2), 2, dtype=np.uint8)
    ).save(mask_path)

    record = {
        "image_id": "synthetic",
        "image_path": image_path,
        "trimap_path": mask_path,
    }

    with pytest.raises(ValueError, match="size mismatch"):
        load_sample(record, with_trimap=True)


@pytest.mark.parametrize(
    "split, expected_count",
    [
        ("train", 2944),
        ("val", 736),
        ("test", 3669),
    ],
)
def test_saved_order_and_real_sample(split, expected_count):
    records = load_split(PROJECT_ROOT, split)

    saved_ids = json.loads(
        (
            PROJECT_ROOT / "splits" / f"{split}_ids.json"
        ).read_text(encoding="utf-8")
    )

    assert len(records) == expected_count
    assert [
        record["image_id"] for record in records
    ] == saved_ids

    sample = load_sample(
        records[0], with_trimap=True
    )

    assert sample["image_id"] == saved_ids[0]
    assert isinstance(sample["label"], int)
    assert 0 <= sample["label"] < 37
    assert sample["image"].dtype == np.uint8
    assert sample["image"].shape[2] == 3
    assert sample["trimap"].dtype == np.uint8
    assert (
        sample["image"].shape[:2]
        == sample["trimap"].shape
    )


def test_unknown_split_is_rejected():
    with pytest.raises(ValueError, match="split must"):
        load_split(PROJECT_ROOT, "validation")
