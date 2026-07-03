from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

    background_raw = _sample_rows(
        X_train,
        SHAP_CONFIG.background_samples,
        CONFIG.random_state,
    )
    explain_raw = _sample_rows(
        X_test,
        SHAP_CONFIG.explain_samples,
        CONFIG.random_state + 1,
    )
    background, feature_names = _transform_features(pipeline, background_raw)
    observations, _ = _transform_features(pipeline, explain_raw)
    model = pipeline.named_steps["model"]

    raw_values = _calculate_shap(model, background, observations)
    outputs = _separate_outputs(
        raw_values,
        n_samples=len(observations),
        n_features=len(feature_names),
    )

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
