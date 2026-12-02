import copy
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_ROOT = PROJECT_ROOT / "features"

HANDCRAFTED_PATH = (
    FEATURE_ROOT
    / "handcrafted_final_64"
    / "dictionary.json"
)

TRANSFORMER_PATH = (
    FEATURE_ROOT
    / "transformer_dictionary.json"
)

BOVW_DICTIONARY_PATH = (
    FEATURE_ROOT
    / "bovw"
    / "dictionary_200.json"
)

ALL_DICTIONARY_PATH = (
    FEATURE_ROOT
    / "all_features"
    / "dictionary.json"
)

BOVW_SIZE = 200


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(path, value):
    path.write_text(
        json.dumps(
            value,
            indent=2,
        ),
        encoding="utf-8",
    )


def build_bovw_dictionary():
    columns = []

    for index in range(BOVW_SIZE):
        columns.append({
            "index": index,
            "name": (
                f"bovw.sift.word_{index:03d}"
            ),
            "method": "bag_of_visual_words",
            "subgroup": "sift_word_histogram",
            "computation": (
                "Fraction of all image SIFT "
                "descriptors assigned to this "
                "nearest visual word using "
                "squared Euclidean distance"
            ),
            "preprocessing": "resize_224",
            "resolution": [224, 224],
            "dtype": "float32",
            "units": (
                "l1_normalized_descriptor_fraction"
            ),
            "visual_word_index": index,
        })

    dictionary = {
        "schema_version": 1,
        "feature_set": "bovw",
        "feature_count": BOVW_SIZE,
        "local_descriptor": "OpenCV SIFT",
        "local_descriptor_dimension": 128,
        "image_resolution": [224, 224],
        "vocabulary_algorithm": (
            "sklearn.cluster.MiniBatchKMeans"
        ),
        "vocabulary_fit_split": "TRAIN",
        "maximum_training_descriptors_per_image": 200,
        "vocabulary_size": BOVW_SIZE,
        "assignment": (
            "nearest centre using squared "
            "Euclidean distance"
        ),
        "histogram_normalisation": "L1",
        "columns": columns,
    }

    write_json(
        BOVW_DICTIONARY_PATH,
        dictionary,
    )

    return dictionary


def shifted_columns(
    columns,
    offset,
    source_name,
):
    shifted = []

    for column in columns:
        result = copy.deepcopy(column)

        result["source_index"] = (
            result["index"]
        )

        result["source_feature_set"] = (
            source_name
        )

        result["index"] = (
            offset + result["index"]
        )

        shifted.append(result)

    return shifted


def main():
    handcrafted = read_json(
        HANDCRAFTED_PATH
    )

    transformer = read_json(
        TRANSFORMER_PATH
    )

    bovw = build_bovw_dictionary()

    handcrafted_count = handcrafted[
        "feature_count"
    ]

    transformer_count = transformer[
        "feature_count"
    ]

    bovw_count = bovw["feature_count"]

    transformer_start = handcrafted_count

    bovw_start = (
        handcrafted_count
        + transformer_count
    )

    total_count = (
        handcrafted_count
        + transformer_count
        + bovw_count
    )

    columns = (
        shifted_columns(
            handcrafted["columns"],
            0,
            "handcrafted",
        )
        + shifted_columns(
            transformer["columns"],
            transformer_start,
            "transformer",
        )
        + shifted_columns(
            bovw["columns"],
            bovw_start,
            "bovw",
        )
    )

    if len(columns) != total_count:
        raise ValueError(
            "Incorrect dictionary length"
        )

    if [
        column["index"]
        for column in columns
    ] != list(range(total_count)):
        raise ValueError(
            "Dictionary indices are not contiguous"
        )

    names = [
        column["name"]
        for column in columns
    ]

    if len(names) != len(set(names)):
        raise ValueError(
            "Feature names are not unique"
        )

    dictionary = {
        "schema_version": 1,
        "feature_set": "ALL",
        "feature_count": total_count,
        "method_order": [
            "handcrafted",
            "transformer",
            "bovw",
        ],
        "column_ranges": {
            "handcrafted": [
                0,
                handcrafted_count,
            ],
            "transformer": [
                transformer_start,
                bovw_start,
            ],
            "bovw": [
                bovw_start,
                total_count,
            ],
        },
        "range_convention": (
            "Zero-based half-open [start, stop)"
        ),
        "matrix_dtype": "float64",
        "original_value_policy": (
            "Original cached feature values; "
            "no scaling stored in the matrix"
        ),
        "source_dictionaries": {
            "handcrafted": str(
                HANDCRAFTED_PATH.relative_to(
                    PROJECT_ROOT
                )
            ),
            "transformer": str(
                TRANSFORMER_PATH.relative_to(
                    PROJECT_ROOT
                )
            ),
            "bovw": str(
                BOVW_DICTIONARY_PATH.relative_to(
                    PROJECT_ROOT
                )
            ),
        },
        "columns": columns,
    }

    write_json(
        ALL_DICTIONARY_PATH,
        dictionary,
    )

    print(
        "BoVW dictionary:",
        len(bovw["columns"]),
        "columns",
    )

    print(
        "ALL dictionary:",
        len(columns),
        "columns",
    )

    print(
        "First feature:",
        columns[0]["name"],
    )

    print(
        "Last feature:",
        columns[-1]["name"],
    )

    print(
        "Saved:",
        ALL_DICTIONARY_PATH,
    )


if __name__ == "__main__":
    main()