import json
from pathlib import Path

import numpy as np
import pytest

from src.preprocessing import pipeline as pp
from src.preprocessing.resizing import resize_image


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "preprocessing.json"
EXPERIMENTS = pp.load_experiments(CONFIG_PATH)


def test_required_experiments_are_present():
    expected = {
        "baseline_128", "mean_128", "gaussian_128",
        "median_128", "equalize_128", "stretch_128",
        "normalize_128", "baseline_96", "baseline_64",
    }

    assert {
        config["name"] for config in EXPERIMENTS
    } == expected
    assert len(EXPERIMENTS) == 9

    assert EXPERIMENTS[0] == {
        "name": "baseline_128",
        "size": 128,
        "filter": "none",
        "contrast": "none",
        "normalize": False,
    }


@pytest.mark.parametrize(
    "config",
    EXPERIMENTS,
    ids=lambda config: config["name"],
)
def test_all_experiments_have_valid_deterministic_outputs(config):
    values = np.arange(
        6 * 8 * 3, dtype=np.uint8
    ).reshape(6, 8, 3)
    original = values.copy()
    config_before = dict(config)

    first = pp.preprocess_image(values, config)
    second = pp.preprocess_image(values, config)

    assert first.shape == (
        config["size"], config["size"], 3
    )
    assert first.dtype == np.float64
    assert np.isfinite(first).all()
    assert first.min() >= 0
    assert first.max() <= 255
    assert not np.shares_memory(first, values)

    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(values, original)
    assert config == config_before


def test_baseline_only_resizes():
    image = np.arange(
        6 * 8 * 3, dtype=np.uint8
    ).reshape(6, 8, 3)

    np.testing.assert_array_equal(
        pp.preprocess_image(image, EXPERIMENTS[0]),
        resize_image(image, 128),
    )


def test_composed_pipeline_uses_declared_order(monkeypatch):
    calls = []

    def fake_resize(image, size):
        calls.append(("resize", size))
        return np.zeros(
            (size, size, 3), dtype=np.float64
        )

    def fake_gaussian(image, kernel_size, sigma):
        calls.append(
            ("gaussian", kernel_size, sigma)
        )
        return image + 1

    def fake_contrast(image, method):
        calls.append((method,))
        return image + 1

    monkeypatch.setattr(
        pp, "resize_image", fake_resize
    )
    monkeypatch.setattr(
        pp, "gaussian_filter", fake_gaussian
    )
    monkeypatch.setattr(
        pp, "contrast_rgb", fake_contrast
    )

    config = dict(
        EXPERIMENTS[0],
        filter="gaussian",
        contrast="equalize",
        normalize=True,
    )

    result = pp.preprocess_image(
        np.zeros((2, 2, 3)), config
    )

    assert calls == [
        ("resize", 128),
        ("gaussian", 3, 1.0),
        ("equalize",),
        ("normalize",),
    ]
    np.testing.assert_array_equal(
        result,
        np.full((128, 128, 3), 3.0),
    )


@pytest.mark.parametrize(
    "change",
    [
        {"size": 224},
        {"filter": "unknown"},
        {"contrast": "normalize"},
        {"normalize": "false"},
        {"unused_option": 1},
    ],
)
def test_invalid_configuration_is_rejected(change):
    config = dict(EXPERIMENTS[0], **change)

    with pytest.raises(ValueError):
        pp.preprocess_image(
            np.zeros((2, 2, 3)), config
        )


def test_grayscale_pipeline_input_is_rejected():
    with pytest.raises(ValueError, match="RGB"):
        pp.preprocess_image(
            np.zeros((4, 4)), EXPERIMENTS[0]
        )


def test_experiment_loader_rejects_multiple_changed_factors(
    monkeypatch,
):
    configs = [
        EXPERIMENTS[0],
        dict(
            EXPERIMENTS[0],
            name="confounded",
            filter="mean",
            contrast="equalize",
        ),
    ]

    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, **kwargs: json.dumps(configs),
    )

    with pytest.raises(
        ValueError, match="exactly one factor"
    ):
        pp.load_experiments("synthetic.json")
