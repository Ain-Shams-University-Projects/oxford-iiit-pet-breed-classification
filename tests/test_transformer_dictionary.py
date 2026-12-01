from src.method2_transformer.transformer_dictionary import (
    transformer_feature_dictionary,
    transformer_feature_names,
)
from src.method2_transformer.transformer_features import (
    FEATURE_DIM,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_SIZE,
)


def test_transformer_feature_names():
    names = transformer_feature_names()

    assert len(names) == FEATURE_DIM == 768
    assert len(set(names)) == FEATURE_DIM

    assert names[0] == (
        "backbone.swin_t.feature_000"
    )
    assert names[-1] == (
        "backbone.swin_t.feature_767"
    )


def test_transformer_dictionary_configuration():
    dictionary = transformer_feature_dictionary()

    assert dictionary["feature_count"] == 768
    assert dictionary["frozen"] is True
    assert dictionary["training"] is False
    assert dictionary["fine_tuning"] is False
    assert dictionary["classification_head"] == "removed"

    assert dictionary["input"]["size"] == [
        INPUT_SIZE,
        INPUT_SIZE,
    ]

    assert dictionary["input"]["layout"] == "NCHW"

    assert dictionary["input"]["mean"] == (
        IMAGENET_MEAN.tolist()
    )

    assert dictionary["input"]["std"] == (
        IMAGENET_STD.tolist()
    )


def test_dictionary_columns_match_names():
    dictionary = transformer_feature_dictionary()
    names = transformer_feature_names()

    columns = dictionary["columns"]

    assert len(columns) == FEATURE_DIM

    for index, column in enumerate(columns):
        assert column["index"] == index
        assert column["name"] == names[index]
        assert column["dtype"] == "float32"
