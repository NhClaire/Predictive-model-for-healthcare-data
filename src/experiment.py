import gc
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler

from .config import CONFIG, TSNE_CONFIG
from .evaluation import evaluate, optimize_thresholds, predict_with_thresholds
from .models import get_models
from .plots import (
    save_all_calibration_curves,
    save_all_roc_curves,
    save_all_threshold_curves,
    save_calibration_curve,
    save_confusion_matrix,
    save_roc_curve,
    save_tsne_plot,
    save_threshold_curve,
)


def _pipeline(estimator, task: str, variant: str):
    
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if task == "multiclass":
        steps.append(("anova", SelectKBest(score_func=f_classif, k=CONFIG.anova_genes)))
    steps.append(("scaler", StandardScaler()))

    if variant == "smote":
        steps.append(("sampler", SMOTE(random_state=CONFIG.random_state)))
    elif variant == "smoteenn":
        steps.append(("sampler", SMOTEENN(random_state=CONFIG.random_state)))

    steps.append(("model", estimator))
    return Pipeline(steps)


def _quick_sample(X, y, max_samples):
    if max_samples is None or len(y) <= max_samples:
        return X, y
    X_small, _, y_small, _ = train_test_split(
        X,
        y,
        train_size=max_samples,
        stratify=y,
        random_state=CONFIG.random_state,
    )
    return X_small, y_small


def _json_ready(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _feature_signature(X) -> str:
    columns = getattr(X, "columns", range(X.shape[1]))
    text = "\0".join(map(str, columns))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _training_code_signature() -> str:
    source_dir = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for filename in ("data.py", "evaluation.py", "experiment.py", "models.py"):
        digest.update((source_dir / filename).read_bytes())
    return digest.hexdigest()


def _cache_signature(
    dataset_name,
    task,
    variant,
    model_name,
    spec,
    X_fit,
    y_fit,
    quick,
):
    labels, counts = np.unique(y_fit, return_counts=True)
    payload = {
        "cache_version": 1,
        "dataset": dataset_name,
        "task": task,
        "variant": variant,
        "model": model_name,
        "quick": quick,
        "training_code": _training_code_signature(),
        "shape": X_fit.shape,
        "features": _feature_signature(X_fit),
        "class_counts": dict(zip(map(str, labels), map(int, counts))),
        "estimator": spec.estimator.get_params(deep=True),
        "parameter_grid": spec.parameters,
        "random_state": CONFIG.random_state,
        "test_size": CONFIG.test_size,
        "cv_folds": CONFIG.cv_folds,
        "anova_genes": CONFIG.anova_genes,
        "threshold_points": CONFIG.threshold_points,
        "calibration_bins": CONFIG.calibration_bins,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def run_experiment(
    X,
    y,
    dataset_name: str,
    task: str,
    variants: tuple[str, ...],
    output_dir: Path,
    class_names=None,
    quick: bool = False,
    selected_models: set[str] | None = None,
    use_cache: bool = True,
    force_cache: bool = False,
):
    """Huấn luyện, tối ưu ngưỡng bằng OOF và đánh giá trên test."""
    output_dir.mkdir(parents=True, exist_ok=True)
    classes = np.unique(y)
    display_labels = class_names if class_names is not None else classes

    tsne_path = output_dir / "tsne.png"
    if TSNE_CONFIG.enabled and (not use_cache or not tsne_path.exists()):
        print(f"[{dataset_name}] Tạo biểu đồ t-SNE...")
        save_tsne_plot(
            X,
            y,
            labels=display_labels,
            path=tsne_path,
            random_state=CONFIG.random_state,
            max_samples=TSNE_CONFIG.max_samples,
            max_features=TSNE_CONFIG.max_features,
            perplexity=TSNE_CONFIG.perplexity,
        )

    X_train, X_test, y_train, y_test = train_test_split(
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
    scoring = "f1" if task == "binary" else "f1_macro"
    all_rows = []
    all_plot_records = []

    for variant in variants:
        for model_name, spec in get_models(task, CONFIG.random_state).items():
            if selected_models and model_name not in selected_models:
                continue

            print(f"[{dataset_name}] {variant} / {model_name}")
            max_samples = spec.quick_max_samples if quick else spec.max_samples
            X_fit, y_fit = _quick_sample(X_train, y_train, max_samples)
            run_dir = output_dir / variant / model_name
            run_dir.mkdir(parents=True, exist_ok=True)
            model_path = run_dir / "model.joblib"
            cache_path = run_dir / "cache.joblib"
            signature = _cache_signature(
                dataset_name,
                task,
                variant,
                model_name,
                spec,
                X_fit,
                y_fit,
                quick,
            )

            cached = None
            trained_now = False
            legacy_resume = False
            skip_threshold_redraw = False
            if use_cache and model_path.exists() and cache_path.exists():
                candidate = joblib.load(cache_path)
                cached_details = candidate.get("details", {})
                resume_compatible = (
                    cached_details.get("dataset") == dataset_name
                    and cached_details.get("variant") == variant
                    and cached_details.get("model") == model_name
                    and cached_details.get("training_samples") == len(y_fit)
                    and cached_details.get("test_samples") == len(y_test)
                )
                if (
                    candidate.get("signature") == signature
                    or (force_cache and resume_compatible)
                ):
                    cached = candidate
            elif (
                force_cache
                and task == "binary"
                and model_path.exists()
                and (run_dir / "result.json").exists()
            ):
                legacy_resume = True

            if cached is not None:
                cache_mode = "resume" if force_cache else "hợp lệ"
                print(
                    f"  - Dùng cache {cache_mode}, "
                    "bỏ qua GridSearchCV và OOF."
                )
                best_estimator = None
                details = cached["details"]
                probabilities = cached["probabilities"]
                plot_y_true = cached["y_test"]
                threshold_result = cached["threshold_result"]
                confusion = cached["confusion"]
                calibration = cached["calibration"]
                selected_genes = cached.get("selected_genes")
                skip_threshold_redraw = cached.get(
                    "legacy_threshold_curve",
                    False,
                )
            elif legacy_resume:
                print(
                    "  - Khôi phục model/result cũ và tạo cache, "
                    "không huấn luyện lại."
                )
                with (run_dir / "result.json").open(
                    encoding="utf-8"
                ) as file:
                    details = json.load(file)
                best_estimator = joblib.load(model_path)
                probabilities = best_estimator.predict_proba(X_test)
                thresholds = details["thresholds"]
                predictions = predict_with_thresholds(
                    probabilities,
                    thresholds,
                )
                result = evaluate(
                    y_test,
                    probabilities,
                    predictions,
                    classes,
                    n_bins=CONFIG.calibration_bins,
                )
                plot_y_true = y_test
                confusion = result.confusion
                calibration = result.calibration
                threshold_result = {
                    "thresholds": thresholds,
                    "curve_thresholds": np.asarray(thresholds),
                    "curve_scores": np.asarray(
                        [details["threshold_oof_score"]]
                    ),
                    "optimization_metric": details[
                        "threshold_optimization_metric"
                    ],
                    "oof_score": details["threshold_oof_score"],
                }
                selected_genes = None
                skip_threshold_redraw = True
                joblib.dump(
                    {
                        "signature": signature,
                        "details": details,
                        "probabilities": probabilities,
                        "y_test": plot_y_true,
                        "threshold_result": threshold_result,
                        "confusion": confusion,
                        "calibration": calibration,
                        "selected_genes": selected_genes,
                        "legacy_threshold_curve": True,
                    },
                    cache_path,
                )
            else:
                if use_cache and (model_path.exists() or cache_path.exists()):
                    print("  - Cache không khớp cấu hình, huấn luyện lại.")

                gc.collect()
                trained_now = True
                pipeline = _pipeline(clone(spec.estimator), task, variant)
                print("  - Tune mô hình bằng GridSearchCV...")
                search = GridSearchCV(
                    pipeline,
                    spec.parameters,
                    scoring=scoring,
                    cv=cv,
                    n_jobs=CONFIG.n_jobs,
                    pre_dispatch=CONFIG.n_jobs,
                    refit=True,
                    error_score="raise",
                )
                search.fit(X_fit, y_fit)

                print("  - Tạo xác suất OOF để tối ưu ngưỡng...")
                oof_probabilities = cross_val_predict(
                    clone(search.best_estimator_),
                    X_fit,
                    y_fit,
                    cv=cv,
                    method="predict_proba",
                    n_jobs=CONFIG.n_jobs,
                )
                threshold_result = optimize_thresholds(
                    y_fit,
                    oof_probabilities,
                    classes,
                    points=CONFIG.threshold_points,
                )

                best_estimator = search.best_estimator_
                probabilities = best_estimator.predict_proba(X_test)
                predictions = predict_with_thresholds(
                    probabilities, threshold_result["thresholds"]
                )
                result = evaluate(
                    y_test,
                    probabilities,
                    predictions,
                    classes,
                    n_bins=CONFIG.calibration_bins,
                )
                plot_y_true = y_test
                confusion = result.confusion
                calibration = result.calibration
                details = {
                    "dataset": dataset_name,
                    "variant": variant,
                    "model": model_name,
                    "training_samples": len(y_fit),
                    "test_samples": len(y_test),
                    "selection_metric": scoring,
                    "best_cv_score": search.best_score_,
                    "best_parameters": search.best_params_,
                    "thresholds": threshold_result["thresholds"],
                    "threshold_optimization_metric": threshold_result[
                        "optimization_metric"
                    ],
                    "threshold_oof_score": threshold_result["oof_score"],
                    **result.metrics,
                }

                selected_genes = None
                if task == "multiclass":
                    selector = best_estimator.named_steps["anova"]
                    selected = X_fit.columns[selector.get_support()]
                    selected_genes = pd.DataFrame(
                        {
                            "gene": selected,
                            "anova_f_score": selector.scores_[
                                selector.get_support()
                            ],
                        }
                    ).sort_values("anova_f_score", ascending=False)

                joblib.dump(best_estimator, model_path)
                joblib.dump(
                    {
                        "signature": signature,
                        "details": details,
                        "probabilities": probabilities,
                        "y_test": plot_y_true,
                        "threshold_result": threshold_result,
                        "confusion": confusion,
                        "calibration": calibration,
                        "selected_genes": selected_genes,
                    },
                    cache_path,
                )

            with (run_dir / "result.json").open("w", encoding="utf-8") as file:
                json.dump(details, file, ensure_ascii=False, indent=2, default=_json_ready)

            save_confusion_matrix(
                confusion, display_labels, run_dir / "confusion_matrix.png"
            )
            save_calibration_curve(
                calibration, run_dir / "calibration_curve.png"
            )
            save_roc_curve(
                plot_y_true,
                probabilities,
                classes,
                run_dir / "roc_curve.png",
            )
            if not skip_threshold_redraw:
                save_threshold_curve(
                    threshold_result,
                    run_dir / "threshold_curve.png",
                    labels=display_labels,
                )

            if selected_genes is not None:
                selected_genes.to_csv(
                    run_dir / "selected_100_genes.csv", index=False
                )

            all_rows.append(details)
            all_plot_records.append(
                {
                    "model": model_name,
                    "variant": variant,
                    "confusion": confusion,
                    "calibration": calibration,
                    "probabilities": probabilities,
                    "y_true": plot_y_true,
                    "threshold_result": threshold_result,
                }
            )
            if best_estimator is not None:
                del best_estimator
            if trained_now:
                del search, oof_probabilities, predictions, result
            gc.collect()

    pd.DataFrame(all_rows).to_csv(output_dir / "metrics.csv", index=False)
    save_all_roc_curves(
        all_plot_records,
        labels=display_labels,
        classes=classes,
        path=output_dir / "all_roc_curves.png",
    )
    save_all_calibration_curves(
        all_plot_records,
        labels=display_labels,
        classes=classes,
        path=output_dir / "all_calibration_curves.png",
    )
    save_all_threshold_curves(
        all_plot_records,
        labels=display_labels,
        path=output_dir / "all_threshold_curves.png",
    )
    return all_rows
