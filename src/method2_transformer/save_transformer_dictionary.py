import json
from pathlib import Path

from src.method2_transformer.transformer_dictionary import (
    transformer_feature_dictionary,
)


OUTPUT_PATH = Path(
    "features/transformer_dictionary.json"
)


def main():
    dictionary = transformer_feature_dictionary()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            dictionary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "Saved transformer dictionary:",
        OUTPUT_PATH,
    )
    print(
        "Feature count:",
        dictionary["feature_count"],
    )


if __name__ == "__main__":
    main()
