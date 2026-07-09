from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    BREAST_CANCER_FILE,
    CONFIG,
    DIABETES_FILE,
    OUTPUT_DIR,
    PROJECT_DIR,
    SHAP_CONFIG,
)
from .data import load_breast_cancer, load_diabetes


def _resolve_model_path() -> Path:
    if SHAP_CONFIG.model_path:
        path = Path(SHAP_CONFIG.model_path)
        return path if path.is_absolute() else PROJECT_DIR / path

    return (
        OUTPUT_DIR
        / SHAP_CONFIG.dataset
        / SHAP_CONFIG.variant
        / SHAP_CONFIG.model_name
        / "model.joblib"
    )


def _load_dataset():
    if SHAP_CONFIG.dataset == "breast_cancer":
        X, y, encoder = load_breast_cancer(BREAST_CANCER_FILE)
        class_names = list(encoder.classes_)
    elif SHAP_CONFIG.dataset == "diabetes":
        X, y = load_diabetes(DIABETES_FILE)
        class_names = ["Không tiểu đường", "Tiểu đường"]
    else:
        raise ValueError(
            "SHAP_CONFIG.dataset phải là 'breast_cancer' hoặc 'diabetes'."
        )
    return X, y, class_names


def _sample_rows(X, maximum: int, seed: int):
    if len(X) <= maximum:
        return X
    random = np.random.RandomState(seed)
    indices = random.choice(len(X), size=maximum, replace=False)
    return X.iloc[indices] if hasattr(X, "iloc") else X[indices]


def _transform_features(pipeline, X):
    """Áp dụng preprocessing đã fit, bỏ qua sampler và model."""
    transformed = X
    feature_names = np.asarray(X.columns, dtype=str)

    for name, step in pipeline.steps:
        if name == "model":
            break
        if not hasattr(step, "transform"):
            # SMOTE/SMOTEENN chỉ dùng khi fit, không dùng lúc inference.
            continue

        transformed = step.transform(transformed)
        if name == "anova":
            feature_names = feature_names[step.get_support()]

    return np.asarray(transformed), feature_names


def _calculate_shap(model, background, observations):
    import shap

    model_type = type(model).__name__
    if model_type in {"RandomForestClassifier", "XGBClassifier"}:
        explainer = shap.TreeExplainer(model)
        return explainer.shap_values(observations)

    if model_type == "LogisticRegression":
        explainer = shap.LinearExplainer(model, background)
        return explainer.shap_values(observations)

    # SVM-RBF và MLP không có explainer chuyên biệt đủ tổng quát.
    # KernelExplainer chậm hơn nhưng dùng được cho mọi model có predict_proba.
    explainer = shap.KernelExplainer(model.predict_proba, background)
    return explainer.shap_values(
        observations,
        nsamples=SHAP_CONFIG.kernel_nsamples,
    )


def _separate_outputs(raw_values, n_samples: int, n_features: int):
    """Chuẩn hóa output giữa các phiên bản SHAP cũ/mới."""
    if isinstance(raw_values, list):
        return [np.asarray(values) for values in raw_values]

    values = np.asarray(raw_values)
    if values.ndim == 2:
        return [values]
    if values.ndim == 3 and values.shape[:2] == (n_samples, n_features):
        return [values[:, :, index] for index in range(values.shape[2])]
    if values.ndim == 3 and values.shape[1:] == (n_samples, n_features):
        return [values[index] for index in range(values.shape[0])]

    raise ValueError(f"Không nhận diện được SHAP output shape: {values.shape}")


def _output_label(index: int, output_count: int, class_names):
    if output_count == 1:
        return class_names[-1]
    if index < len(class_names):
        return class_names[index]
    return f"class_{index}"


def _safe_name(value) -> str:
    text = str(value).strip().replace(" ", "_")
    return "".join(character for character in text if character.isalnum() or character in "_-")


def _normalized_feature_values(values: np.ndarray) -> np.ndarray:
    low, high = np.nanpercentile(values, [5, 95])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.full(values.shape, 0.5)
    return np.clip((values - low) / (high - low), 0, 1)


def _render_bcge_a4(observations, feature_names, outputs, class_names) -> None:
    """Vẽ lưới 3x2 SHAP beeswarm A4 cho Breast Cancer (đa lớp)."""
    png_path = OUTPUT_DIR / "report" / "bcge_shap_a4.png"
    pdf_path = OUTPUT_DIR / "report" / "bcge_shap_a4.pdf"
    root_copy = PROJECT_DIR / "SHAP_BCGE.png"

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
            colors = _normalized_feature_values(feature_values)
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
            f"Lớp {class_index} — {class_names[class_index]}",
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

    png_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(png_path, dpi=300, facecolor="white")
    figure.savefig(pdf_path, facecolor="white")
    figure.savefig(root_copy, dpi=300, facecolor="white")
    plt.close(figure)


def _render_brfss_a4(observations, feature_names, outputs) -> None:
    """Vẽ SHAP beeswarm A4 một panel cho Diabetes (nhị phân, lớp tiểu đường)."""
    png_path = OUTPUT_DIR / "report" / "brfss_shap_a4.png"
    pdf_path = OUTPUT_DIR / "report" / "brfss_shap_a4.pdf"
    root_copy = PROJECT_DIR / "SHAP_BRFSS_2015.png"

    positive_values = outputs[1] if len(outputs) > 1 else outputs[0]
    importance = np.abs(positive_values).mean(axis=0)
    top_indices = np.argsort(importance)[-20:]
    random = np.random.RandomState(CONFIG.random_state)
    color_map = plt.get_cmap("cool")

    figure, axis = plt.subplots(figsize=(8.27, 11.69))
    for row, feature_index in enumerate(top_indices):
        colors = _normalized_feature_values(observations[:, feature_index])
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

    png_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(png_path, dpi=300, facecolor="white")
    figure.savefig(pdf_path, facecolor="white")
    figure.savefig(root_copy, dpi=300, facecolor="white")
    plt.close(figure)


def run_shap_analysis():
    import shap

    model_path = _resolve_model_path()
    if not model_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy model: {model_path}\n"
            "Hãy chạy run.py trước hoặc điền SHAP_CONFIG.model_path trong src/config.py."
        )

    X, y, class_names = _load_dataset()
    X_train, X_test, _, _ = train_test_split(
        X,
        y,
        test_size=CONFIG.test_size,
        stratify=y,
        random_state=CONFIG.random_state,
    )

    pipeline = joblib.load(model_path)
    if not hasattr(pipeline, "steps") or "model" not in pipeline.named_steps:
        raise ValueError("File joblib phải chứa pipeline đã lưu bởi run.py.")

    is_bcge_logreg = (
        SHAP_CONFIG.dataset == "breast_cancer"
        and SHAP_CONFIG.model_name == "logistic_regression"
    )
    is_brfss_mlp = (
        SHAP_CONFIG.dataset == "diabetes" and SHAP_CONFIG.model_name == "mlp"
    )

    # Hai tổ hợp mặc định của luận văn dùng đúng số mẫu nền/giải thích như
    # bản gốc để tái lập chính xác SHAP_BCGE.png / SHAP_BRFSS_2015.png.
    if is_bcge_logreg:
        background_samples, explain_samples = 50, 50
    elif is_brfss_mlp:
        background_samples, explain_samples = 25, 30
    else:
        background_samples = SHAP_CONFIG.background_samples
        explain_samples = SHAP_CONFIG.explain_samples

    background_raw = _sample_rows(X_train, background_samples, CONFIG.random_state)
    explain_raw = _sample_rows(X_test, explain_samples, CONFIG.random_state + 1)
    background, feature_names = _transform_features(pipeline, background_raw)
    observations, _ = _transform_features(pipeline, explain_raw)
    model = pipeline.named_steps["model"]

    raw_values = _calculate_shap(model, background, observations)
    outputs = _separate_outputs(
        raw_values,
        n_samples=len(observations),
        n_features=len(feature_names),
    )

    if is_bcge_logreg:
        _render_bcge_a4(observations, feature_names, outputs, class_names)
    elif is_brfss_mlp:
        _render_brfss_a4(observations, feature_names, outputs)

    if SHAP_CONFIG.class_index is None:
        selected_outputs = range(len(outputs))
    else:
        requested = SHAP_CONFIG.class_index
        if len(outputs) == 1 and requested in {0, 1}:
            selected_outputs = [0]
        elif 0 <= requested < len(outputs):
            selected_outputs = [requested]
        else:
            raise ValueError(
                f"class_index={requested} không hợp lệ; model có {len(outputs)} SHAP output."
            )

    output_dir = (
        OUTPUT_DIR
        / "shap"
        / SHAP_CONFIG.dataset
        / SHAP_CONFIG.variant
        / SHAP_CONFIG.model_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    importance_tables = []

    for output_index in selected_outputs:
        label = _output_label(output_index, len(outputs), class_names)
        filename = _safe_name(label)
        values = outputs[output_index]

        if not (is_bcge_logreg or is_brfss_mlp):
            shap.summary_plot(
                values,
                observations,
                feature_names=feature_names,
                max_display=SHAP_CONFIG.top_features,
                show=False,
            )
            plt.title(f"SHAP summary — {label}")
            plt.tight_layout()
            plt.savefig(output_dir / f"summary_{filename}.png", dpi=160)
            plt.close()

            shap.summary_plot(
                values,
                observations,
                feature_names=feature_names,
                max_display=SHAP_CONFIG.top_features,
                plot_type="bar",
                show=False,
            )
            plt.title(f"Mean |SHAP| — {label}")
            plt.tight_layout()
            plt.savefig(output_dir / f"importance_{filename}.png", dpi=160)
            plt.close()

        importance_tables.append(
            pd.DataFrame(
                {
                    "class": str(label),
                    "feature": feature_names,
                    "mean_abs_shap": np.abs(values).mean(axis=0),
                }
            )
        )

    (
        pd.concat(importance_tables, ignore_index=True)
        .sort_values(["class", "mean_abs_shap"], ascending=[True, False])
        .to_csv(output_dir / "shap_importance.csv", index=False)
    )
    print(f"Đã lưu kết quả SHAP tại: {output_dir}")


if __name__ == "__main__":
    run_shap_analysis()
