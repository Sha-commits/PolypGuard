import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


def binary_metrics(labels, predictions, positive_probabilities=None):
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)

    metrics = {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]),
    }

    if positive_probabilities is not None:
        probabilities = np.asarray(positive_probabilities)
        try:
            metrics["auc"] = roc_auc_score(labels, probabilities)
        except ValueError:
            metrics["auc"] = float("nan")
    else:
        metrics["auc"] = float("nan")

    return metrics
