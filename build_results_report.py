"""Build thesis-ready tables/figures from completed experiment caches."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import label_binarize

from src.config import BREAST_CANCER_FILE, CONFIG, DIABETES_FILE, OUTPUT_DIR
from src.data import load_breast_cancer, load_diabetes
from src.evaluation import predict_with_thresholds


NAMES = {
    "logistic_regression": "Logistic Regression",
    "svm_rbf": "SVM-RBF",
    "random_forest": "Random Forest",
    "mlp": "MLP",
    "xgboost": "XGBoost",
}
VARIANTS = {"baseline": "Baseline", "smote": "SMOTE", "smoteenn": "SMOTE+ENN"}
MODELS = tuple(NAMES)
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")
STYLES = ("-", "--", "-.", ":", (0, (5, 2, 1, 2)))
MARKERS = ("o", "s", "^", "D", "P")
BC_SELECTED = ("baseline", "logistic_regression")
# Highest test ROC-AUC in the completed BRFSS caches.
BRFSS_SELECTED = ("baseline", "mlp")


def cache(dataset: str, variant: str, model: str) -> dict:
    path = OUTPUT_DIR / dataset / variant / model / "cache.joblib"
    value = joblib.load(path)
    missing = {"details", "probabilities", "y_test", "threshold_result"} - value.keys()
    if missing:
        raise ValueError(f"{path} thiếu {sorted(missing)}")
    return value


def metrics(value: dict, optimized: bool) -> dict:
    y = np.asarray(value["y_test"])
    probability = np.asarray(value["probabilities"])
    prediction = (
        predict_with_thresholds(probability, value["details"]["thresholds"])
        if optimized
        else np.argmax(probability, axis=1)
    )
    binary = probability.shape[1] == 2
    auc = (
        roc_auc_score(y, probability[:, 1])
        if binary
        else roc_auc_score(
            label_binarize(y, classes=np.arange(probability.shape[1])),
            probability,
            average="macro",
            multi_class="ovr",
        )
    )
    return {
        "Test Accuracy": accuracy_score(y, prediction),
        "Test F1": f1_score(
            y,
            prediction,
            average="binary" if binary else "macro",
            zero_division=0,
        ),
        "Test macro-F1": f1_score(
            y, prediction, average="macro", zero_division=0
        ),
        "Test ROC-AUC": auc,
    }


def bc_artifacts(out: Path, class_names: list[str]):
    selected = cache("breast_cancer", *BC_SELECTED)
    genes = (
        selected["selected_genes"]
        .sort_values("anova_f_score", ascending=False)
        .head(20)
        .copy()
    )
    genes.insert(0, "Rank", np.arange(1, 21))
    genes.columns = ["Rank", "Gene", "ANOVA F-score"]
    genes.to_csv(out / "bcge_top_20_genes.csv", index=False)

    y = np.asarray(selected["y_test"])
    probability = np.asarray(selected["probabilities"])
    y_ovr = label_binarize(y, classes=np.arange(len(class_names)))
    fig, ax = plt.subplots(figsize=(9.2, 7))
    for i, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_ovr[:, i], probability[:, i])
        auc = roc_auc_score(y_ovr[:, i], probability[:, i])
        ax.plot(
            fpr,
            tpr,
            color=COLORS[i % 5],
            linestyle=STYLES[i % 5],
            marker=MARKERS[i % 5],
            markevery=max(1, len(fpr) // 5),
            linewidth=2,
            label=f"Lớp {i} — {name} (AUC={auc:.3f})",
        )
    ax.plot([0, 1], [0, 1], "k--", label="Ngẫu nhiên")
    ax.set(
        title="ROC One-vs-Rest trên tập kiểm tra BCGE\nLogistic Regression",
        xlabel="Tỷ lệ dương tính giả (FPR)",
        ylabel="Tỷ lệ dương tính thật (TPR)",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "bcge_ovr_roc_selected_model.png", dpi=300)
    plt.close(fig)

    rows = []
    fig, ax = plt.subplots(figsize=(9.2, 7))
    ax.plot([0, 1], [0, 1], "k--", label="Lý tưởng")
    for i, model in enumerate(MODELS):
        value = cache("breast_cancer", "baseline", model)
        y = np.asarray(value["y_test"])
        probability = np.asarray(value["probabilities"])
        y_ovr = label_binarize(y, classes=np.arange(probability.shape[1]))
        observed, predicted = calibration_curve(
            y_ovr.ravel(), probability.ravel(), n_bins=10, strategy="quantile"
        )
        ax.plot(
            predicted,
            observed,
            color=COLORS[i],
            linestyle=STYLES[i],
            marker=MARKERS[i],
            linewidth=2,
            label=NAMES[model],
        )
        rows.append(
            {
                "Mô hình": NAMES[model],
                "Test Brier score": value["details"]["brier_score"],
                "Test log-loss": value["details"]["log_loss"],
            }
        )
    ax.set(
        title="Hiệu chỉnh xác suất của 5 mô hình trên tập test — BCGE",
        xlabel="Xác suất dự đoán trung bình",
        ylabel="Tần suất quan sát",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "bcge_calibration_5_models.png", dpi=300)
    plt.close(fig)
    calibration = pd.DataFrame(rows).sort_values("Test Brier score")
    calibration.to_csv(out / "bcge_calibration_metrics.csv", index=False)
    return genes, calibration


def bc_train_test(out: Path) -> pd.DataFrame:
    X, y, _ = load_breast_cancer(BREAST_CANCER_FILE)
    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=CONFIG.test_size,
        stratify=y,
        random_state=CONFIG.random_state,
    )
    cv = StratifiedKFold(
        n_splits=CONFIG.cv_folds,
        shuffle=True,
        random_state=CONFIG.random_state,
    )
    y_ovr = label_binarize(y_train, classes=np.unique(y_train))
    rows = []
    for model in MODELS:
        value = cache("breast_cancer", "baseline", model)
        pipeline = joblib.load(
            OUTPUT_DIR / "breast_cancer" / "baseline" / model / "model.joblib"
        )
        probability = cross_val_predict(
            clone(pipeline),
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=CONFIG.n_jobs,
        )
        thresholds = value["details"]["thresholds"]
        prediction = predict_with_thresholds(probability, thresholds)
        test = metrics(value, True)
        rows.append(
            {
                "Mô hình": NAMES[model],
                "Ngưỡng lớp 0→5": "; ".join(f"{x:.2f}" for x in thresholds),
                "Train OOF macro-F1": f1_score(
                    y_train, prediction, average="macro", zero_division=0
                ),
                "Test macro-F1": test["Test macro-F1"],
                "Train OOF macro ROC-AUC": roc_auc_score(
                    y_ovr, probability, average="macro", multi_class="ovr"
                ),
                "Test macro ROC-AUC": test["Test ROC-AUC"],
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(out / "bcge_train_test_comparison.csv", index=False)
    return table


def selected_parameters(
    dataset: str, selected: tuple[str, str], out: Path
) -> pd.DataFrame:
    variant, model = selected
    d = cache(dataset, variant, model)["details"]
    rows = [
        ("Bộ dữ liệu", "BCGE" if dataset == "breast_cancer" else "BRFSS 2015"),
        ("Phiên bản", VARIANTS[variant]),
        ("Mô hình", NAMES[model]),
        (
            "Tiêu chí lựa chọn",
            "CV macro-F1" if dataset == "breast_cancer" else "Test ROC-AUC",
        ),
        ("Điểm CV", d["best_cv_score"]),
        ("Tham số tốt nhất", json.dumps(d["best_parameters"], ensure_ascii=False)),
        ("Ngưỡng tối ưu", "; ".join(f"{x:.2f}" for x in d["thresholds"])),
        ("Số fold CV", CONFIG.cv_folds),
        ("Random state", CONFIG.random_state),
        ("Số mẫu train", d["training_samples"]),
        ("Số mẫu test", d["test_samples"]),
    ]
    if dataset == "breast_cancer":
        rows += [
            ("Tiền xử lý", "Median imputation → ANOVA top 100 → StandardScaler"),
            ("Đa lớp", "OvR; dự đoán bằng argmax(probability/threshold)"),
        ]
    else:
        rows += [
            ("Tiền xử lý", "Median imputation → StandardScaler"),
            ("Test ROC-AUC", d["roc_auc"]),
        ]
    table = pd.DataFrame(rows, columns=["Thông số", "Giá trị"])
    table.to_csv(out / f"{dataset}_selected_model_parameters.csv", index=False)
    return table


def brfss_tables(out: Path):
    before, after = [], []
    for variant in ("baseline", "smote", "smoteenn"):
        for model in MODELS:
            value = cache("diabetes", variant, model)
            d = value["details"]
            common = {
                "Phiên bản": VARIANTS[variant],
                "Mô hình": NAMES[model],
                "CV F1": d["best_cv_score"],
            }
            before.append({**common, **metrics(value, False)})
            after.append(
                {
                    **common,
                    "Ngưỡng": d["thresholds"][0],
                    "Train OOF F1": d["threshold_oof_score"],
                    **metrics(value, True),
                    "Test Brier score": d["brier_score"],
                    "Test log-loss": d["log_loss"],
                }
            )
    before = pd.DataFrame(before)
    after = pd.DataFrame(after)
    before.to_csv(out / "brfss_before_threshold.csv", index=False)
    after.to_csv(out / "brfss_after_threshold.csv", index=False)
    return before, after


def shap_figure(dataset: str, selected: tuple[str, str], out: Path) -> None:
    if "bool" not in np.__dict__:
        np.bool = bool  # type: ignore[attr-defined]
    import shap

    from src.shap_analysis import (
        _calculate_shap,
        _sample_rows,
        _separate_outputs,
        _transform_features,
    )

    variant, model = selected
    pipeline = joblib.load(OUTPUT_DIR / dataset / variant / model / "model.joblib")
    if dataset == "breast_cancer":
        X, y, encoder = load_breast_cancer(BREAST_CANCER_FILE)
        labels = list(encoder.classes_)
        background_n, explain_n = 50, 50
    else:
        X, y = load_diabetes(DIABETES_FILE)
        labels = ["Không tiểu đường", "Tiểu đường"]
        # Kernel SHAP for MLP: intentionally small for a fast report artifact.
        background_n, explain_n = 25, 30
    X_train, X_test, _, _ = train_test_split(
        X,
        y,
        test_size=CONFIG.test_size,
        stratify=y,
        random_state=CONFIG.random_state,
    )
    background, feature_names = _transform_features(
        pipeline, _sample_rows(X_train, background_n, CONFIG.random_state)
    )
    observations, _ = _transform_features(
        pipeline, _sample_rows(X_test, explain_n, CONFIG.random_state + 1)
    )
    raw = _calculate_shap(pipeline.named_steps["model"], background, observations)
    outputs = _separate_outputs(raw, len(observations), len(feature_names))
    indices = (
        list(range(min(6, len(outputs))))
        if dataset == "breast_cancer"
        else [1 if len(outputs) > 1 else 0]
    )
    parts = out / f"{dataset}_shap_parts"
    parts.mkdir(exist_ok=True)
    paths, importance = [], []
    for index in indices:
        values = outputs[index]
        label = labels[index] if len(outputs) > 1 else labels[-1]
        shap.summary_plot(
            values,
            observations,
            feature_names=feature_names,
            max_display=20,
            show=False,
            plot_size=(6.4, 4.8),
        )
        plt.title(f"Lớp {index}: {label}", fontsize=11)
        plt.tight_layout()
        path = parts / f"class_{index}.png"
        plt.savefig(path, dpi=220, bbox_inches="tight")
        plt.close()
        paths.append(path)
        importance.append(
            pd.DataFrame(
                {
                    "Lớp": label,
                    "Đặc trưng": feature_names,
                    "Mean absolute SHAP": np.abs(values).mean(axis=0),
                }
            )
        )
    pd.concat(importance).sort_values(
        ["Lớp", "Mean absolute SHAP"], ascending=[True, False]
    ).to_csv(out / f"{dataset}_shap_importance.csv", index=False)

    columns = 2 if dataset == "breast_cancer" else 1
    rows = int(np.ceil(len(paths) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(15, 5.4 * rows), squeeze=False)
    for ax, path in zip(axes.ravel(), paths):
        ax.imshow(plt.imread(path))
        ax.axis("off")
    for ax in axes.ravel()[len(paths) :]:
        ax.axis("off")
    title = (
        "SHAP beeswarm theo từng lớp — Logistic Regression (BCGE)"
        if dataset == "breast_cancer"
        else "SHAP beeswarm — Baseline MLP (BRFSS 2015)"
    )
    fig.suptitle(title, fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out / f"{dataset}_shap_beeswarm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def md_table(frame: pd.DataFrame) -> str:
    view = frame.copy()
    for column in view.select_dtypes(include=[np.number]).columns:
        view[column] = view[column].map(lambda x: f"{x:.4f}")
    header = "| " + " | ".join(view.columns) + " |"
    rule = "| " + " | ".join("---" for _ in view.columns) + " |"
    body = [
        "| " + " | ".join(str(x).replace("|", "/") for x in row) + " |"
        for row in view.itertuples(index=False, name=None)
    ]
    return "\n".join([header, rule, *body])


def write_report(genes, calibration, train_test, bc_params, before, after, brfss_params):
    text = f"""# Bảng và hình tổng hợp kết quả

## Breast Cancer Gene Expression (BCGE)

### Top 20 gene sau ANOVA

{md_table(genes)}

### ROC One-vs-Rest

![ROC BCGE](outputs/report/bcge_ovr_roc_selected_model.png)

### Hiệu chỉnh xác suất trên tập test

{md_table(calibration)}

![Calibration BCGE](outputs/report/bcge_calibration_5_models.png)

Để biểu đồ có đúng 5 đường tương ứng 5 mô hình, mỗi đường gộp sáu bài toán
one-vs-rest theo micro-average (gộp toàn bộ cặp mẫu–lớp trước khi chia bin).
F1-macro không phải chỉ số hiệu chỉnh xác suất nên không dùng trong hình này.

### So sánh train và test

{md_table(train_test)}

Train là dự đoán OOF; F1 và ROC-AUC đa lớp đều dùng macro-average OvR.

### Thông số mô hình được lựa chọn

{md_table(bc_params)}

### SHAP

![SHAP BCGE](outputs/report/breast_cancer_shap_beeswarm.png)

## BRFSS 2015

Tất cả cột ROC-AUC dưới đây đều được tính trên **tập test**.

### Trước tối ưu ngưỡng

{md_table(before)}

### Sau tối ưu ngưỡng

{md_table(after)}

### Thông số mô hình được lựa chọn theo Test ROC-AUC

{md_table(brfss_params)}

### SHAP

![SHAP BRFSS](outputs/report/diabetes_shap_beeswarm.png)

Các bảng CSV và ảnh 300 dpi nằm trong `outputs/report/`.
"""
    Path("RESULTS_REPORT.md").write_text(text, encoding="utf-8")


def main():
    out = OUTPUT_DIR / "report"
    out.mkdir(parents=True, exist_ok=True)
    _, _, encoder = load_breast_cancer(BREAST_CANCER_FILE)
    genes, calibration = bc_artifacts(out, list(encoder.classes_))
    train_test = bc_train_test(out)
    bc_params = selected_parameters("breast_cancer", BC_SELECTED, out)
    before, after = brfss_tables(out)
    brfss_params = selected_parameters("diabetes", BRFSS_SELECTED, out)
    shap_figure("breast_cancer", BC_SELECTED, out)
    shap_figure("diabetes", BRFSS_SELECTED, out)
    write_report(
        genes, calibration, train_test, bc_params, before, after, brfss_params
    )
    print(f"Đã tạo {Path('RESULTS_REPORT.md').resolve()}")


if __name__ == "__main__":
    main()
