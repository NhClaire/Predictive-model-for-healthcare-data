"""Render the six-class BCGE SHAP beeswarm as a spacious A4 page."""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
from sklearn.model_selection import train_test_split

from src.config import BREAST_CANCER_FILE, CONFIG, OUTPUT_DIR
from src.data import load_breast_cancer
from src.shap_analysis import (
    _calculate_shap,
    _sample_rows,
    _separate_outputs,
    _transform_features,
)


PNG = Path("outputs/report/bcge_shap_a4.png")
PDF = Path("outputs/report/bcge_shap_a4.pdf")
ROOT_COPY = Path("SHAP_BCGE.png")


def normalized_feature_values(values: np.ndarray) -> np.ndarray:
    low, high = np.nanpercentile(values, [5, 95])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.full(values.shape, 0.5)
    return np.clip((values - low) / (high - low), 0, 1)


def main() -> None:
    if "bool" not in np.__dict__:
        np.bool = bool  # type: ignore[attr-defined]

    X, y, encoder = load_breast_cancer(BREAST_CANCER_FILE)
    X_train, X_test, _, _ = train_test_split(
        X,
        y,
        test_size=CONFIG.test_size,
        stratify=y,
        random_state=CONFIG.random_state,
    )
    pipeline = joblib.load(
        OUTPUT_DIR
        / "breast_cancer"
        / "baseline"
        / "logistic_regression"
        / "model.joblib"
    )
    background, feature_names = _transform_features(
        pipeline, _sample_rows(X_train, 50, CONFIG.random_state)
    )
    observations, _ = _transform_features(
        pipeline, _sample_rows(X_test, 50, CONFIG.random_state + 1)
    )
    raw = _calculate_shap(
        pipeline.named_steps["model"], background, observations
    )
    outputs = _separate_outputs(raw, len(observations), len(feature_names))

    # Exact A4 portrait dimensions; 300 dpi gives 2481 × 3507 pixels.
    figure, axes = plt.subplots(3, 2, figsize=(8.27, 11.69))
    random = np.random.RandomState(CONFIG.random_state)
    color_map = plt.get_cmap("cool")

    for class_index, (axis, shap_values) in enumerate(
        zip(axes.ravel(), outputs[:6])
    ):
        importance = np.abs(shap_values).mean(axis=0)
        top_indices = np.argsort(importance)[-10:]

        for row, feature_index in enumerate(top_indices):
            feature_values = observations[:, feature_index]
            colors = normalized_feature_values(feature_values)
            jitter = random.normal(0, 0.075, size=len(observations))
            axis.scatter(
                shap_values[:, feature_index],
                row + jitter,
                c=colors,
                cmap=color_map,
                vmin=0,
                vmax=1,
                s=8,
                alpha=0.82,
                linewidths=0,
                rasterized=True,
            )

        axis.axvline(0, color="#555555", linewidth=0.7, linestyle="--")
        axis.set_yticks(range(len(top_indices)))
        axis.set_yticklabels(feature_names[top_indices], fontsize=5.4)
        axis.tick_params(axis="x", labelsize=5.3, length=2)
        axis.tick_params(axis="y", length=0, pad=2)
        axis.set_title(
            f"Lớp {class_index} — {encoder.classes_[class_index]}",
            fontsize=7.2,
            fontweight="semibold",
            pad=7,
        )
        axis.set_xlabel(
            "Giá trị SHAP (mức ảnh hưởng đến dự đoán)",
            fontsize=5.8,
            labelpad=4,
        )
        axis.grid(axis="x", color="#dddddd", linewidth=0.45, alpha=0.8)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_color("#b8b8b8")
            spine.set_linewidth(0.55)

    figure.suptitle(
        "Diễn giải SHAP theo từng lớp — Logistic Regression (BCGE)",
        fontsize=10.5,
        fontweight="bold",
        y=0.975,
    )
    figure.subplots_adjust(
        left=0.12,
        right=0.87,
        top=0.94,
        bottom=0.055,
        wspace=0.48,
        hspace=0.58,
    )

    color_bar = figure.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=color_map),
        ax=axes,
        location="right",
        fraction=0.025,
        pad=0.035,
        shrink=0.55,
        aspect=32,
    )
    color_bar.set_label("Giá trị đặc trưng", fontsize=6.5, labelpad=5)
    color_bar.set_ticks([0, 1])
    color_bar.set_ticklabels(["Thấp", "Cao"])
    color_bar.ax.tick_params(labelsize=5.8, length=2)
    color_bar.outline.set_linewidth(0.5)

    PNG.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(PNG, dpi=300, facecolor="white")
    figure.savefig(PDF, facecolor="white")
    figure.savefig(ROOT_COPY, dpi=300, facecolor="white")
    plt.close(figure)
    print(PNG)
    print(PDF)


if __name__ == "__main__":
    main()
