from src.method1_handcrafted.colour_features import (
    CHANNEL_NAMES,
    COLOUR_DIM,
    HUE_BINS,
    MOMENT_EPS,
    RGB_BINS,
    colour_feature_names,
)
from src.preprocessing.pipeline import (
    GAUSSIAN_SIGMA,
    KERNEL_SIZE,
    PIPELINE_ORDER,
    validate_config,
)


def colour_feature_dictionary(config):
    config = validate_config(config)

    formulas = {
        "mean": "mean(x)",
        "std": "sqrt(mean((x-mean(x))**2))",
        "skewness": "mean(((x-mean(x))/std(x))**3)",
        "kurtosis_raw": (
            "mean(((x-mean(x))/std(x))**4); "
            "no subtraction of 3"
        ),
    }

    columns = []

    for index, name in enumerate(colour_feature_names()):
        _, space, channel, statistic = name.split(".")

        entry = {
            "index": index,
            "name": name,
            "method": "handcrafted",
            "subgroup": "colour",
            "channel": f"{space}.{channel}",
            "preprocessing": config["name"],
            "resolution": [
                config["size"], config["size"]
            ],
            "dtype": "float64",
        }

        if statistic.startswith("hist_"):
            bin_index = int(statistic[5:])
            bins = (
                RGB_BINS if space == "rgb"
                else HUE_BINS
            )

            entry.update({
                "computation": (
                    "Fraction of pixels in this "
                    "equal-width bin on [0,1]"
                ),
                "units": "pixel_fraction",
                "bin_index": bin_index,
                "bin_count": bins,
                "bin_lower": bin_index / bins,
                "bin_upper": (bin_index + 1) / bins,
                "upper_inclusive": (
                    bin_index == bins - 1
                ),
            })
        else:
            entry.update({
                "computation": formulas[statistic],
                "units": (
                    "normalized_channel_value"
                    if statistic in {"mean", "std"}
                    else "dimensionless"
                ),
            })

        columns.append(entry)

    if len(columns) != COLOUR_DIM:
        raise ValueError(
            "Dictionary length does not match the extractor"
        )

    return {
        "schema_version": 1,
        "feature_set": "colour",
        "status": (
            "Provisional configuration; no VAL selection yet"
        ),
        "feature_count": COLOUR_DIM,
        "conventions": {
            "channels": list(CHANNEL_NAMES),
            "rgb_scaling": "R,G,B divided by 255",
            "hsv_scaling": (
                "H modulo 360 divided by 360; "
                "S,V on 0-1 scale"
            ),
            "moments": (
                "Population moments without "
                "small-sample bias correction"
            ),
            "higher_moment_policy": (
                "Skewness and kurtosis are zero "
                f"when std<={MOMENT_EPS}"
            ),
            "hue_policy": (
                "Linear hue moments; "
                "achromatic hue zero is included"
            ),
            "histogram_policy": (
                "min(floor(x*bins), bins-1); "
                "count divided by pixel count"
            ),
        },
        "preprocessing_definitions": {
            config["name"]: {
                "settings": config,
                "order": list(PIPELINE_ORDER),
                "resize_policy": (
                    "Square; area if neither dimension "
                    "grows, otherwise bilinear"
                ),
                "kernel_size": KERNEL_SIZE,
                "gaussian_sigma": GAUSSIAN_SIGMA,
                "padding": "numpy reflect",
                "intensity_channel": "HSV V",
                "normalization": (
                    "clip(127.5+42.5*z,0,255); "
                    "population std; "
                    "std<=1e-8 unchanged"
                ),
            }
        },
        "columns": columns,
    }
