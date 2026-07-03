from dataclasses import dataclass

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


@dataclass
class Evaluation:
    metrics: dict
    confusion: np.ndarray
    calibration: dict


def optimize_thresholds(y_true, probabilities, classes, points=99):
    """Tối ưu F1 bằng xác suất out-of-fold."""
    candidates = np.linspace(0.01, 0.99, points)

    if len(classes) == 2:
        scores = [
            f1_score(y_true, probabilities[:, 1] >= threshold, zero_division=0)
            for threshold in candidates
        ]
        best_index = int(np.argmax(scores))
        return {
            "thresholds": [float(candidates[best_index])],
            "curve_thresholds": candidates,
            "curve_scores": np.asarray(scores),
            "optimization_metric": "f1_binary",
            "oof_score": float(scores[best_index]),
        }

    thresholds = []
    all_scores = []
    best_scores = []
    y_binary = label_binarize(y_true, classes=classes)
    for class_index in range(len(classes)):
        scores = [
            f1_score(
                y_binary[:, class_index],
                probabilities[:, class_index] >= threshold,
                zero_division=0,
            )
            for threshold in candidates
        ]
        best_index = int(np.argmax(scores))
        thresholds.append(float(candidates[best_index]))
        best_scores.append(float(scores[best_index]))
        all_scores.append(scores)

    return {
        "thresholds": thresholds,
        "curve_thresholds": candidates,
        "curve_scores": np.asarray(all_scores),
        "optimization_metric": "f1_ovr_per_class",
        "oof_score": best_scores,
    }


def predict_with_thresholds(probabilities, thresholds):
    if probabilities.shape[1] == 2:
        return (probabilities[:, 1] >= thresholds[0]).astype(int)

    # Ngưỡng riêng từng lớp; lớp có tỉ số probability/threshold lớn nhất thắng.
    safe_thresholds = np.maximum(np.asarray(thresholds), 1e-12)
    return np.argmax(probabilities / safe_thresholds, axis=1)


def evaluate(y_true, probabilities, predictions, classes, n_bins=10):
    if len(classes) == 2:
        named_f1 = {
            "f1_binary": float(
                f1_score(y_true, predictions, zero_division=0)
            )
        }
        roc_auc = roc_auc_score(y_true, probabilities[:, 1])
        brier = brier_score_loss(y_true, probabilities[:, 1])
        fraction, mean_probability = calibration_curve(
            y_true, probabilities[:, 1], n_bins=n_bins, strategy="quantile"
        )
        calibration = {
            str(classes[1]): (fraction, mean_probability),
        }
    else:
        named_f1 = {
            "f1_weighted": float(
                f1_score(
                    y_true,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            )
        }
        y_binary = label_binarize(y_true, classes=classes)
        roc_auc = roc_auc_score(
            y_binary, probabilities, average="macro", multi_class="ovr"
        )
        brier = float(np.mean(np.sum((probabilities - y_binary) ** 2, axis=1)))
        calibration = {}
        for index, label in enumerate(classes):
            fraction, mean_probability = calibration_curve(
                y_binary[:, index],
                probabilities[:, index],
                n_bins=n_bins,
                strategy="quantile",
            )
            calibration[str(label)] = (fraction, mean_probability)

    metrics = {
        **named_f1,
        "f1_macro": float(
            f1_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "roc_auc": float(roc_auc),
        "brier_score": float(brier),
        "log_loss": float(log_loss(y_true, probabilities, labels=classes)),
    }
    return Evaluation(
        metrics=metrics,
        confusion=confusion_matrix(y_true, predictions, labels=classes),
        calibration=calibration,
    )
