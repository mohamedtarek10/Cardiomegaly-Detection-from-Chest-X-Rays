import numpy as np
from sklearn.metrics import roc_auc_score

# y_true --> array of labels, 0 = normal and 1 = cardiomegaly
# y_pred --> array of predicted probabilities of cardiomegaly


def auc(y_true, y_pred):
    """Area under the ROC curve.
    How well the model ranks cardiomegaly above normal, does not depend on a threshold.
    """
    return float(roc_auc_score(y_true, y_pred))


def precision(y_true, y_pred, threshold=0.5):
    """Fraction of the images predicted as cardiomegaly that really have it.
    Gives 0 when no image is predicted as cardiomegaly.
    """
    predicted = y_pred >= threshold
    return float(np.mean(y_true[predicted] == 1)) if predicted.any() else 0.0


def recall(y_true, y_pred, threshold=0.5):
    """Fraction of the cardiomegaly images that are detected (also called sensitivity)."""
    return float(np.mean(y_pred[y_true == 1] >= threshold))


def specificity(y_true, y_pred, threshold=0.5):
    """Fraction of the normal images that are predicted as normal."""
    return float(np.mean(y_pred[y_true == 0] < threshold))


def f1(y_true, y_pred, threshold=0.5):
    """F1 = 2*TP / (2*TP + FP + FN)"""
    actual = y_true == 1
    predicted = y_pred >= threshold

    true_positives = np.sum(actual & predicted)
    errors = np.sum(actual != predicted)  # FP + FN
    return float(2 * true_positives / (2 * true_positives + errors))
