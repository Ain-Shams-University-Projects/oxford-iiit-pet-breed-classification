"""Run stage 04 using the shared controlled classification protocol."""

from .convnext import WEIGHTS, build_model
from .run_swin import main as run_classification


def main():
    run_classification(
        architecture="convnext_tiny",
        stage="04",
        model_builder=build_model,
        weights_file=WEIGHTS.url.rsplit("/", 1)[-1],
        weights_id=str(WEIGHTS),
        transfer={
            "pretrained_and_fine_tuned": "All original ConvNeXt layers except the ImageNet linear head",
            "frozen": "None",
            "new_and_trained": "Linear classifier with 768 inputs and 37 outputs",
        },
    )


if __name__ == "__main__":
    main()
