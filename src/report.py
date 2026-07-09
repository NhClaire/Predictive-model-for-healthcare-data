"""Sinh bảng/hình tổng hợp cho báo cáo khóa luận từ cache thí nghiệm đã có sẵn."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import label_binarize

from src.config import BREAST_CANCER_FILE, CONFIG, DIABETES_FILE, OUTPUT_DIR, PROJECT_DIR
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
# BRFSS_SELECTED là cặp (variant, model) có test ROC-AUC cao nhất trong các cache đã hoàn thành.
BRFSS_SELECTED = ("baseline", "mlp")


def _cache(dataset: str, variant: str, model: str) -> dict:
    path = OUTPUT_DIR / dataset / variant / model / "cache.joblib"
    value = joblib.load(path)
    missing = {"details", "probabilities", "y_test", "threshold_result"} - value.keys()
    if missing:
        raise ValueError(f"{path} thiếu {sorted(missing)}")
    return value


def _metrics(value: dict, optimized: bool) -> dict:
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


def _bc_artifacts(out: Path, class_names: list[str]):
    selected = _cache("breast_cancer", *BC_SELECTED)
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
        value = _cache("breast_cancer", "baseline", model)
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


def _bc_train_test(out: Path) -> pd.DataFrame:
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
        value = _cache("breast_cancer", "baseline", model)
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
        test = _metrics(value, True)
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


def _selected_parameters(
    dataset: str, selected: tuple[str, str], out: Path
) -> pd.DataFrame:
    variant, model = selected
    d = _cache(dataset, variant, model)["details"]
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


def _brfss_tables(out: Path):
    before, after = [], []
    for variant in ("baseline", "smote", "smoteenn"):
        for model in MODELS:
            value = _cache("diabetes", variant, model)
            d = value["details"]
            common = {
                "Phiên bản": VARIANTS[variant],
                "Mô hình": NAMES[model],
                "CV F1": d["best_cv_score"],
            }
            before.append({**common, **_metrics(value, False)})
            after.append(
                {
                    **common,
                    "Ngưỡng": d["thresholds"][0],
                    "Train OOF F1": d["threshold_oof_score"],
                    **_metrics(value, True),
                    "Test Brier score": d["brier_score"],
                    "Test log-loss": d["log_loss"],
                }
            )
    before = pd.DataFrame(before)
    after = pd.DataFrame(after)
    before.to_csv(out / "brfss_before_threshold.csv", index=False)
    after.to_csv(out / "brfss_after_threshold.csv", index=False)
    return before, after


def _shap_figure(dataset: str, selected: tuple[str, str], out: Path) -> None:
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
        # KernelExplainer cho MLP: chủ ý dùng mẫu nhỏ để dựng hình báo cáo nhanh.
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


def _md_table(frame: pd.DataFrame) -> str:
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


def _write_report(genes, calibration, train_test, bc_params, before, after, brfss_params):
    text = f"""# Bảng và hình tổng hợp kết quả

## Breast Cancer Gene Expression (BCGE)

### Top 20 gene sau ANOVA

{_md_table(genes)}

### ROC One-vs-Rest

![ROC BCGE](outputs/report/bcge_ovr_roc_selected_model.png)

### Hiệu chỉnh xác suất trên tập test

{_md_table(calibration)}

![Calibration BCGE](outputs/report/bcge_calibration_5_models.png)

Để biểu đồ có đúng 5 đường tương ứng 5 mô hình, mỗi đường gộp sáu bài toán
one-vs-rest theo micro-average (gộp toàn bộ cặp mẫu–lớp trước khi chia bin).
F1-macro không phải chỉ số hiệu chỉnh xác suất nên không dùng trong hình này.

### So sánh train và test

{_md_table(train_test)}

Train là dự đoán OOF; F1 và ROC-AUC đa lớp đều dùng macro-average OvR.

### Thông số mô hình được lựa chọn

{_md_table(bc_params)}

### SHAP

![SHAP BCGE](outputs/report/breast_cancer_shap_beeswarm.png)

## BRFSS 2015

Tất cả cột ROC-AUC dưới đây đều được tính trên **tập test**.

### Trước tối ưu ngưỡng

{_md_table(before)}

### Sau tối ưu ngưỡng

{_md_table(after)}

### Thông số mô hình được lựa chọn theo Test ROC-AUC

{_md_table(brfss_params)}

### SHAP

![SHAP BRFSS](outputs/report/diabetes_shap_beeswarm.png)

Các bảng CSV và ảnh 300 dpi nằm trong `outputs/report/`.
"""
    (PROJECT_DIR / "RESULTS_REPORT.md").write_text(text, encoding="utf-8")


def build_results_report() -> None:
    """Dựng bảng/hình tổng hợp khóa luận từ cache thí nghiệm đã hoàn tất."""
    out = OUTPUT_DIR / "report"
    out.mkdir(parents=True, exist_ok=True)
    _, _, encoder = load_breast_cancer(BREAST_CANCER_FILE)
    genes, calibration = _bc_artifacts(out, list(encoder.classes_))
    train_test = _bc_train_test(out)
    bc_params = _selected_parameters("breast_cancer", BC_SELECTED, out)
    before, after = _brfss_tables(out)
    brfss_params = _selected_parameters("diabetes", BRFSS_SELECTED, out)
    _shap_figure("breast_cancer", BC_SELECTED, out)
    _shap_figure("diabetes", BRFSS_SELECTED, out)
    _write_report(
        genes, calibration, train_test, bc_params, before, after, brfss_params
    )
    print(f"Đã tạo {(PROJECT_DIR / 'RESULTS_REPORT.md').resolve()}")


def _normalized_feature_values(values: np.ndarray) -> np.ndarray:
    low, high = np.nanpercentile(values, [5, 95])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.full(values.shape, 0.5)
    return np.clip((values - low) / (high - low), 0, 1)


def render_bcge_shap_a4() -> None:
    """Vẽ SHAP beeswarm 6 lớp của BCGE thành một trang A4."""
    if "bool" not in np.__dict__:
        np.bool = bool  # type: ignore[attr-defined]

    from src.shap_analysis import (
        _calculate_shap,
        _sample_rows,
        _separate_outputs,
        _transform_features,
    )

    png = OUTPUT_DIR / "report" / "bcge_shap_a4.png"
    pdf = OUTPUT_DIR / "report" / "bcge_shap_a4.pdf"
    root_copy = PROJECT_DIR / "SHAP_BCGE.png"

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

    # Kích thước A4 dạng đứng chuẩn; 300 dpi cho ảnh 2481 × 3507 pixel.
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

    png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(png, dpi=300, facecolor="white")
    figure.savefig(pdf, facecolor="white")
    figure.savefig(root_copy, dpi=300, facecolor="white")
    plt.close(figure)
    print(png)
    print(pdf)


def render_brfss_shap_a4() -> None:
    """Vẽ SHAP beeswarm của mô hình MLP được chọn cho BRFSS thành một trang A4."""
    if "bool" not in np.__dict__:
        np.bool = bool  # type: ignore[attr-defined]

    from src.shap_analysis import (
        _calculate_shap,
        _sample_rows,
        _separate_outputs,
        _transform_features,
    )

    png = OUTPUT_DIR / "report" / "brfss_shap_a4.png"
    pdf = OUTPUT_DIR / "report" / "brfss_shap_a4.pdf"
    root_copy = PROJECT_DIR / "SHAP_BRFSS_2015.png"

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

    # Kích thước A4 dạng đứng chuẩn: 2481 × 3507 pixel ở 300 dpi.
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

    png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(png, dpi=300, facecolor="white")
    figure.savefig(pdf, facecolor="white")
    figure.savefig(root_copy, dpi=300, facecolor="white")
    plt.close(figure)
    print(png)
    print(pdf)


def render_top20_genes() -> None:
    """Vẽ top 20 gene được ANOVA chọn cho BCGE thành hình phù hợp để in."""
    input_path = OUTPUT_DIR / "report" / "bcge_top_20_genes.csv"
    output_path = OUTPUT_DIR / "report" / "bcge_top_20_genes.png"

    genes = pd.read_csv(input_path).sort_values("ANOVA F-score", ascending=True)

    figure, axis = plt.subplots(figsize=(10, 8))
    colors = plt.cm.Blues(
        0.35 + 0.60 * genes["ANOVA F-score"] / genes["ANOVA F-score"].max()
    )
    bars = axis.barh(
        genes["Gene"],
        genes["ANOVA F-score"],
        color=colors,
        edgecolor="black",
        linewidth=0.7,
    )

    for bar, score in zip(bars, genes["ANOVA F-score"]):
        axis.text(
            bar.get_width() + 4,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.1f}",
            va="center",
            fontsize=9,
        )

    axis.set(
        title="Top 20 gene được lựa chọn bằng ANOVA — BCGE",
        xlabel="ANOVA F-score",
        ylabel="Gene/probe set",
    )
    axis.set_xlim(0, genes["ANOVA F-score"].max() * 1.16)
    axis.grid(axis="x", linestyle="--", alpha=0.35)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(output_path)


_TASKS = {
    "build_results_report": build_results_report,
    "render_bcge_shap_a4": render_bcge_shap_a4,
    "render_brfss_shap_a4": render_brfss_shap_a4,
    "render_top20_genes": render_top20_genes,
}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Dựng bảng/hình báo cáo khóa luận.")
    parser.add_argument("task", choices=sorted(_TASKS))
    _TASKS[parser.parse_args().task]()
