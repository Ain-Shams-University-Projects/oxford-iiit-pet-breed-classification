import numpy as np

from src.common.nearest_neighbors import (
    apply_standardizer,
    fit_standardizer,
    predict_1nn_euclidean,
    predict_knn,
)


def test_standardization_uses_train_statistics():
    train = np.array([
        [1.0, 10.0],
        [3.0, 20.0],
        [5.0, 30.0],
    ])

    mean, std = fit_standardizer(train)

    standardized = apply_standardizer(
        train,
        mean,
        std,
    )

    np.testing.assert_allclose(
        standardized.mean(axis=0),
        [0.0, 0.0],
        atol=1e-12,
    )

    np.testing.assert_allclose(
        standardized.std(axis=0),
        [1.0, 1.0],
    )


def test_1nn_selects_closest_label():
    train = np.array([
        [0.0, 0.0],
        [5.0, 5.0],
        [10.0, 10.0],
    ])

    labels = np.array([0, 1, 2])

    query = np.array([
        [1.0, 1.0],
        [9.0, 8.0],
    ])

    predictions = predict_1nn_euclidean(
        train,
        labels,
        query,
    )

    np.testing.assert_array_equal(
        predictions,
        [0, 2],
    )


def test_exact_tie_uses_first_train_row():
    train = np.array([
        [-1.0, 0.0],
        [1.0, 0.0],
    ])

    labels = np.array([7, 9])
    query = np.array([[0.0, 0.0]])

    predictions = predict_1nn_euclidean(
        train,
        labels,
        query,
    )

    np.testing.assert_array_equal(
        predictions,
        [7],
    )


def test_knn_majority_vote():
    train = np.array([
        [0.0],
        [1.0],
        [10.0],
    ])

    labels = np.array([0, 0, 1])
    query = np.array([[2.0]])

    prediction = predict_knn(
        train,
        labels,
        query,
        k=3,
    )

    np.testing.assert_array_equal(
        prediction,
        [0],
    )


def test_knn_cosine_distance():
    train = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
    ])

    labels = np.array([3, 4, 5])
    query = np.array([[0.9, 0.1]])

    prediction = predict_knn(
        train,
        labels,
        query,
        k=3,
        distance="cosine",
    )

    assert prediction.shape == (1,)
