"""Small metric functions shared by every project method."""

import numpy as np


def macro_f1_score(true_labels, predictions):
    """Return unweighted F1 averaged over the labels in the truth set."""
    true_labels = np.asarray(true_labels)
    predictions = np.asarray(predictions)
    scores = []

    for class_label in np.unique(true_labels):
        true_positive = np.sum(
            (true_labels == class_label)
            & (predictions == class_label)
        )
        false_positive = np.sum(
            (true_labels != class_label)
            & (predictions == class_label)
        )
        false_negative = np.sum(
            (true_labels == class_label)
            & (predictions != class_label)
        )
        denominator = (
            2 * true_positive
            + false_positive
            + false_negative
        )
        scores.append(
            0.0
            if denominator == 0
            else 2 * true_positive / denominator
        )

    return float(np.mean(scores))

