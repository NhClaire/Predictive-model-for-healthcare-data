import numpy as np
from sklearn.linear_model import LogisticRegression

from src.evaluation import evaluate, optimize_thresholds, predict_with_thresholds
from src.experiment import _pipeline


def test_binary_threshold_and_metrics():
    y = np.array([0, 0, 1, 1])
    probabilities = np.array(
        [[0.9, 0.1], [0.7, 0.3], [0.4, 0.6], [0.1, 0.9]]
    )
    choice = optimize_thresholds(y, probabilities, np.array([0, 1]))
    predictions = predict_with_thresholds(probabilities, choice["thresholds"])
    result = evaluate(y, probabilities, predictions, np.array([0, 1]), n_bins=2)

    assert result.confusion.shape == (2, 2)
    assert set(result.metrics) == {
        "f1_binary",
        "f1_macro",
        "roc_auc",
        "brier_score",
        "log_loss",
    }


def test_multiclass_thresholds():
    y = np.array([0, 1, 2, 0, 1, 2])
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.7, 0.2, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.2, 0.7],
        ]
    )
    choice = optimize_thresholds(y, probabilities, np.array([0, 1, 2]))
    predictions = predict_with_thresholds(probabilities, choice["thresholds"])
    result = evaluate(
        y,
        probabilities,
        predictions,
        np.array([0, 1, 2]),
        n_bins=2,
    )

    assert len(choice["thresholds"]) == 3
    assert np.array_equal(predictions, y)
    assert "f1_weighted" in result.metrics
    assert "f1_binary" not in result.metrics


def test_breast_pipeline_uses_only_anova_100():
    pipeline = _pipeline(
        LogisticRegression(),
        task="multiclass",
        variant="baseline",
    )

    assert list(pipeline.named_steps) == ["imputer", "anova", "scaler", "model"]
    assert pipeline.named_steps["anova"].k == 100
