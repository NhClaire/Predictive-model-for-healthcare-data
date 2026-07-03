from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.metrics import RocCurveDisplay, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import label_binarize


def save_confusion_matrix(matrix, labels, path: Path):
    figure, axis = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=axis,
    )
    axis.set(xlabel="Nhãn dự đoán", ylabel="Nhãn thật", title="Confusion matrix")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_calibration_curve(calibration, path: Path):
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.plot([0, 1], [0, 1], "--", color="gray", label="Hiệu chỉnh lý tưởng")
    for label, (fraction, mean_probability) in calibration.items():
        axis.plot(mean_probability, fraction, marker="o", label=f"Lớp {label}")
    axis.set(
        xlabel="Xác suất dự đoán trung bình",
        ylabel="Tỷ lệ dương tính quan sát",
        title="Calibration curve",
    )
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_roc_curve(y_true, probabilities, classes, path: Path):
    figure, axis = plt.subplots(figsize=(7, 6))
    if len(classes) == 2:
        RocCurveDisplay.from_predictions(y_true, probabilities[:, 1], ax=axis)
    else:
        y_binary = label_binarize(y_true, classes=classes)
        for index, label in enumerate(classes):
            RocCurveDisplay.from_predictions(
                y_binary[:, index],
                probabilities[:, index],
                name=f"Lớp {label}",
                ax=axis,
            )
    axis.plot([0, 1], [0, 1], "--", color="gray")
    axis.set_title("ROC curve")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_threshold_curve(threshold_result, path: Path, labels=None):
    figure, axis = plt.subplots(figsize=(7, 5))
    scores = np.asarray(threshold_result["curve_scores"])
    if scores.ndim == 1:
        scores = scores.reshape(1, -1)

    for index, class_scores in enumerate(scores):
        best = threshold_result["thresholds"][index]
        if len(scores) == 1:
            label = "F1-score"
        elif labels is not None:
            label = f"Lớp {labels[index]}"
        else:
            label = f"Lớp {index}"
        axis.plot(
            threshold_result["curve_thresholds"],
            class_scores,
            label=f"{label} (ngưỡng {best:.2f})",
        )
        axis.axvline(best, color="gray", alpha=0.25, linestyle="--")
    axis.set(xlabel="Ngưỡng", ylabel="F1-score", title="Tối ưu ngưỡng phân loại")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _experiment_label(record):
    model = record["model"].replace("_", " ").upper()
    return f"{record['variant']} / {model}"


def save_all_roc_curves(records, labels, classes, path: Path):
    """Vẽ ROC của mọi model/variant trên cùng một hệ trục."""
    if not records:
        return

    figure, axis = plt.subplots(figsize=(12, 8))
    for record in records:
        prefix = _experiment_label(record)
        probabilities = record["probabilities"]
        y_true = record["y_true"]
        if len(classes) == 2:
            false_positive, true_positive, _ = roc_curve(
                y_true, probabilities[:, 1]
            )
            axis.plot(false_positive, true_positive, label=prefix)
        else:
            y_binary = label_binarize(y_true, classes=classes)
            for index, class_name in enumerate(labels):
                false_positive, true_positive, _ = roc_curve(
                    y_binary[:, index],
                    probabilities[:, index],
                )
                axis.plot(
                    false_positive,
                    true_positive,
                    label=f"{prefix} / {class_name}",
                    alpha=0.8,
                )

    axis.plot([0, 1], [0, 1], "--", color="black", label="Ngẫu nhiên")
    axis.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="ROC curves — tất cả thí nghiệm",
    )
    axis.grid(alpha=0.25)
    axis.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_all_calibration_curves(records, labels, classes, path: Path):
    """Vẽ calibration của mọi model/variant trên cùng một hệ trục."""
    if not records:
        return

    figure, axis = plt.subplots(figsize=(12, 8))
    axis.plot([0, 1], [0, 1], "--", color="black", label="Hiệu chỉnh lý tưởng")
    for record in records:
        prefix = _experiment_label(record)
        for index, (_, values) in enumerate(record["calibration"].items()):
            fraction, mean_probability = values
            if len(classes) == 2:
                curve_label = prefix
            else:
                curve_label = f"{prefix} / {labels[index]}"
            axis.plot(
                mean_probability,
                fraction,
                marker="o",
                markersize=3,
                label=curve_label,
                alpha=0.8,
            )

    axis.set(
        xlabel="Xác suất dự đoán trung bình",
        ylabel="Tỷ lệ dương tính quan sát",
        title="Calibration curves — tất cả thí nghiệm",
    )
    axis.grid(alpha=0.25)
    axis.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_all_threshold_curves(records, labels, path: Path):
    """Vẽ F1 theo threshold của mọi model/variant trên cùng một hệ trục."""
    if not records:
        return

    figure, axis = plt.subplots(figsize=(12, 8))
    for record in records:
        prefix = _experiment_label(record)
        threshold_result = record["threshold_result"]
        scores = np.asarray(threshold_result["curve_scores"])
        if scores.ndim == 1:
            scores = scores.reshape(1, -1)

        for index, class_scores in enumerate(scores):
            best = threshold_result["thresholds"][index]
            if len(scores) == 1:
                curve_label = f"{prefix} ({best:.2f})"
            else:
                curve_label = f"{prefix} / {labels[index]} ({best:.2f})"
            axis.plot(
                threshold_result["curve_thresholds"],
                class_scores,
                label=curve_label,
                alpha=0.8,
                marker="o" if len(class_scores) == 1 else None,
            )

    axis.set(
        xlabel="Ngưỡng",
        ylabel="F1-score",
        title="Threshold curves — tất cả thí nghiệm",
    )
    axis.grid(alpha=0.25)
    axis.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_tsne_plot(
    X,
    y,
    labels,
    path: Path,
    random_state: int,
    max_samples: int,
    max_features: int,
    perplexity: float,
):
    """Tạo t-SNE mô tả; lấy mẫu và giảm feature để kiểm soát RAM/thời gian."""
    if len(y) < 4:
        raise ValueError("t-SNE cần ít nhất 4 quan sát.")

    if len(y) > max_samples:
        X_view, _, y_view, _ = train_test_split(
            X,
            y,
            train_size=max_samples,
            stratify=y,
            random_state=random_state,
        )
    else:
        X_view, y_view = X, y

    # Giữ các feature có phương sai lớn nhất trước khi chạy PCA/t-SNE.
    if X_view.shape[1] > max_features:
        variances = X_view.var(axis=0, skipna=True).fillna(0)
        feature_names = variances.nlargest(max_features).index
        X_view = X_view.loc[:, feature_names]

    values = SimpleImputer(strategy="median").fit_transform(X_view)
    values = StandardScaler().fit_transform(values)

    effective_perplexity = min(
        perplexity,
        max(1.0, (len(y_view) - 1) / 3),
    )
    embedding = TSNE(
        n_components=2,
        perplexity=effective_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=random_state,
    ).fit_transform(values)

    label_values = np.asarray(labels)
    plot_frame = pd.DataFrame(
        {
            "t-SNE 1": embedding[:, 0],
            "t-SNE 2": embedding[:, 1],
            "class": label_values[np.asarray(y_view, dtype=int)],
        }
    )
    figure, axis = plt.subplots(figsize=(10, 7))
    sns.scatterplot(
        data=plot_frame,
        x="t-SNE 1",
        y="t-SNE 2",
        hue="class",
        palette="tab10",
        s=45,
        alpha=0.75,
        ax=axis,
    )
    axis.set_title(f"t-SNE visualization (n={len(plot_frame)})")
    axis.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
