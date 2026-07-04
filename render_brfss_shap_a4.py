"""Render the selected BRFSS MLP SHAP beeswarm as a Vietnamese A4 page."""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
from sklearn.model_selection import train_test_split

from src.config import CONFIG, DIABETES_FILE, OUTPUT_DIR
from src.data import load_diabetes
from src.shap_analysis import (
    _calculate_shap,
    _sample_rows,
    _separate_outputs,
    _transform_features,
)


PNG = Path("outputs/report/brfss_shap_a4.png")
PDF = Path("outputs/report/brfss_shap_a4.pdf")
ROOT_COPY = Path("SHAP_BRFSS_2015.png")


def normalized_feature_values(values: np.ndarray) -> np.ndarray:
    low, high = np.nanpercentile(values, [5, 95])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.full(values.shape, 0.5)
    return np.clip((values - low) / (high - low), 0, 1)


def main() -> None:
    if "bool" not in np.__dict__:
        np.bool = bool  # type: ignore[attr-defined]

    X, y = load_diabetes(DIABETES_FILE)
    X_train, X_test, _, _ = train_test_split(
        X,
        y,
        test_size=CONFIG.test_size,
        stratify=y,
        random_state=CONFIG.random_state,
    )
    pipeline = joblib.load(
        OUTPUT_DIR / "diabetes" / "baseline" / "mlp" / "model.joblib"
    )
    background, feature_names = _transform_features(
        pipeline, _sample_rows(X_train, 25, CONFIG.random_state)
    )
    observations, _ = _transform_features(
        pipeline, _sample_rows(X_test, 30, CONFIG.random_state + 1)
    )
    raw = _calculate_shap(
        pipeline.named_steps["model"], background, observations
    )
    outputs = _separate_outputs(raw, len(observations), len(feature_names))
    positive_values = outputs[1] if len(outputs) > 1 else outputs[0]

    importance = np.abs(positive_values).mean(axis=0)
    top_indices = np.argsort(importance)[-20:]
    random = np.random.RandomState(CONFIG.random_state)
    color_map = plt.get_cmap("cool")

    # Exact A4 portrait dimensions: 2481 × 3507 pixels at 300 dpi.
    figure, axis = plt.subplots(figsize=(8.27, 11.69))
    for row, feature_index in enumerate(top_indices):
        colors = normalized_feature_values(observations[:, feature_index])
        jitter = random.normal(0, 0.095, size=len(observations))
        axis.scatter(
            positive_values[:, feature_index],
            row + jitter,
            c=colors,
            cmap=color_map,
            vmin=0,
            vmax=1,
            s=16,
            alpha=0.82,
            linewidths=0,
            rasterized=True,
        )

    axis.axvline(0, color="#555555", linewidth=0.9, linestyle="--")
    axis.set_yticks(range(len(top_indices)))
    axis.set_yticklabels(feature_names[top_indices], fontsize=8)
    axis.tick_params(axis="x", labelsize=7.5, length=3)
    axis.tick_params(axis="y", length=0, pad=5)
    axis.set(
        title="Diễn giải SHAP — Baseline MLP trên BRFSS 2015\n"
        "Đầu ra: lớp tiểu đường",
        xlabel="Giá trị SHAP (mức ảnh hưởng đến xác suất dự đoán tiểu đường)",
        ylabel="Đặc trưng",
    )
    axis.title.set_fontsize(12)
    axis.title.set_fontweight("bold")
    axis.xaxis.label.set_fontsize(9)
    axis.yaxis.label.set_fontsize(9)
    axis.grid(axis="x", color="#dddddd", linewidth=0.55, alpha=0.85)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_color("#b8b8b8")
        spine.set_linewidth(0.7)

    figure.subplots_adjust(
        left=0.20,
        right=0.86,
        top=0.91,
        bottom=0.09,
    )
    color_bar = figure.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=color_map),
        ax=axis,
        location="right",
        fraction=0.035,
        pad=0.055,
        shrink=0.58,
        aspect=32,
    )
    color_bar.set_label("Giá trị đặc trưng", fontsize=8, labelpad=7)
    color_bar.set_ticks([0, 1])
    color_bar.set_ticklabels(["Thấp", "Cao"])
    color_bar.ax.tick_params(labelsize=7, length=2)
    color_bar.outline.set_linewidth(0.6)

    PNG.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(PNG, dpi=300, facecolor="white")
    figure.savefig(PDF, facecolor="white")
    figure.savefig(ROOT_COPY, dpi=300, facecolor="white")
    plt.close(figure)
    print(PNG)
    print(PDF)


if __name__ == "__main__":
    main()
