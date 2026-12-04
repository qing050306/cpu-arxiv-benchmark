"""Classification, regression and deterministic prediction comparisons."""
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, r2_score, mean_absolute_error


def class_weights(y, mode):
    labels, counts = np.unique(y, return_counts=True)
    if mode == "none":
        return None
    balanced = len(y) / (len(labels) * counts.astype(float))
    if mode == "balanced":
        values = balanced
    elif mode == "sqrt":
        values = np.sqrt(balanced)
        values /= np.dot(counts, values) / len(y)
    else:
        raise ValueError("Unknown weighting mode.")
    return {int(c): float(w) for c, w in zip(labels, values)}


def classification_metrics(y, pred, n_classes):
    labels = np.arange(n_classes)
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    table = pd.DataFrame({"label": labels, "precision": precision, "recall": recall, "f1": f1, "support": support})
    return {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1.mean()),
            "weighted_f1": float(np.average(f1, weights=support)), "zero_recall_classes": int((recall == 0).sum())}, table


def regression_metrics(y, pred):
    return {"r2": float(r2_score(y, pred)), "mae": float(mean_absolute_error(y, pred))}


def prediction_hash(node_ids, truth, predicted):
    order = np.argsort(node_ids, kind="stable")
    h = hashlib.sha256()
    for array in [node_ids, truth, predicted]:
        h.update(np.asarray(np.asarray(array)[order], dtype="<i8").tobytes())
    return h.hexdigest()
