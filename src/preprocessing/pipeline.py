import json
from pathlib import Path

import numpy as np

from src.preprocessing.contrast import contrast_rgb
from src.preprocessing.filters import gaussian_filter, mean_filter, median_filter
from src.preprocessing.resizing import resize_image


PIPELINE_ORDER = ["resize", "filter", "contrast", "normalization"]
KERNEL_SIZE = 3
GAUSSIAN_SIGMA = 1.0
FACTOR_KEYS = ("size", "filter", "contrast", "normalize")


def validate_config(config):
    keys = {"name", *FACTOR_KEYS}

    if not isinstance(config, dict) or set(config) != keys:
        raise ValueError(
            f"Configuration must contain exactly {sorted(keys)}"
        )

    if (
        not isinstance(config["name"], str)
        or not config["name"].isidentifier()
    ):
        raise ValueError(
            "Configuration name must be a valid identifier"
        )

    if (
        type(config["size"]) is not int
        or config["size"] not in (64, 96, 128)
    ):
        raise ValueError("size must be 64, 96, or 128")

    if (
        not isinstance(config["filter"], str)
        or config["filter"] not in {
            "none", "mean", "gaussian", "median"
        }
    ):
        raise ValueError("Unknown filter")

    if (
        not isinstance(config["contrast"], str)
        or config["contrast"] not in {
            "none", "equalize", "stretch"
        }
    ):
        raise ValueError("Unknown contrast operation")

    if type(config["normalize"]) is not bool:
        raise ValueError(
            "normalize must be a JSON/Python boolean"
        )

    return dict(config)


def load_experiments(path):
    experiments = json.loads(
        Path(path).read_text(encoding="utf-8")
    )

    if not isinstance(experiments, list) or not experiments:
        raise ValueError(
            "Expected a nonempty list of experiments"
        )

    experiments = [
        validate_config(config)
        for config in experiments
    ]

    names = [
        config["name"] for config in experiments
    ]
    if len(names) != len(set(names)):
        raise ValueError(
            "Experiment names must be unique"
        )

    baseline = experiments[0]

    for config in experiments[1:]:
        changed = [
            key for key in FACTOR_KEYS
            if config[key] != baseline[key]
        ]

        if len(changed) != 1:
            raise ValueError(
                f"{config['name']}: change exactly one "
                "factor from the first baseline"
            )

    return experiments


def preprocess_image(image, config):
    """Fresh float64 RGB output; no fitting or random transformations."""
    config = validate_config(config)
    array = np.asarray(image)

    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(
            "The preprocessing pipeline expects RGB input"
        )

    result = resize_image(array, config["size"])

    if config["filter"] == "mean":
        result = mean_filter(result, KERNEL_SIZE)
    elif config["filter"] == "gaussian":
        result = gaussian_filter(
            result, KERNEL_SIZE, GAUSSIAN_SIGMA
        )
    elif config["filter"] == "median":
        result = median_filter(result, KERNEL_SIZE)

    if config["contrast"] != "none":
        result = contrast_rgb(
            result, config["contrast"]
        )

    if config["normalize"]:
        result = contrast_rgb(
            result, "normalize"
        )

    return result
