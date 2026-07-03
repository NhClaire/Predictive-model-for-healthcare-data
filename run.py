import argparse

from src.config import (
    BREAST_CANCER_FILE,
    CONFIG,
    DIABETES_FILE,
    DIABETES_VARIANTS,
    OUTPUT_DIR,
)
from src.data import load_breast_cancer, load_diabetes
from src.experiment import run_experiment


def parse_args():
    parser = argparse.ArgumentParser(description="Chạy thí nghiệm luận văn.")
    parser.add_argument(
        "--dataset",
        choices=("breast_cancer", "diabetes", "all"),
        default="all",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Giới hạn mẫu huấn luyện của bộ Diabetes để kiểm tra nhanh.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=(
            "logistic_regression",
            "svm_rbf",
            "random_forest",
            "xgboost",
            "mlp",
        ),
        help="Chỉ chạy các mô hình được chọn.",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Bỏ qua cache và huấn luyện lại toàn bộ model được chọn.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Tiếp tục lần chạy lỗi và dùng mọi cache hoàn chỉnh đã có.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    selected_models = set(args.models) if args.models else None

    if args.dataset in {"breast_cancer", "all"}:
        X, y, encoder = load_breast_cancer(BREAST_CANCER_FILE)
        run_experiment(
            X,
            y,
            dataset_name="breast_cancer",
            task="multiclass",
            variants=("baseline",),
            output_dir=OUTPUT_DIR / "breast_cancer",
            class_names=encoder.classes_,
            quick=args.quick,
            selected_models=selected_models,
            use_cache=CONFIG.reuse_cache and not args.retrain,
            force_cache=args.resume and not args.retrain,
        )

    if args.dataset in {"diabetes", "all"}:
        X, y = load_diabetes(DIABETES_FILE)
        run_experiment(
            X,
            y,
            dataset_name="diabetes",
            task="binary",
            variants=DIABETES_VARIANTS,
            output_dir=OUTPUT_DIR / "diabetes",
            class_names=("Không tiểu đường", "Tiểu đường"),
            quick=args.quick,
            selected_models=selected_models,
            use_cache=CONFIG.reuse_cache and not args.retrain,
            force_cache=args.resume and not args.retrain,
        )


if __name__ == "__main__":
    main()
