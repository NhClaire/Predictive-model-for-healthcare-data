from dataclasses import dataclass
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"


@dataclass(frozen=True)
class ExperimentConfig:
    random_state: int = 42
    test_size: float = 0.20
    cv_folds: int = 4
    anova_genes: int = 100
    threshold_points: int = 99
    calibration_bins: int = 10
    n_jobs: int = 1
    reuse_cache: bool = True


CONFIG = ExperimentConfig()


@dataclass(frozen=True)
class TsneConfig:
    enabled: bool = True
    max_samples: int = 3_000
    max_features: int = 2_000
    perplexity: float = 30.0


TSNE_CONFIG = TsneConfig()


@dataclass(frozen=True)
class ShapConfig:
    # Chọn "breast_cancer" hoặc "diabetes".
    dataset: str = "breast_cancer"

    # Diabetes: "baseline", "smote", "smoteenn".
    # Breast Cancer chỉ dùng "baseline".
    variant: str = "baseline"

    # Điền tên mô hình tốt nhất sau khi xem metrics.csv.
    # Các tên hợp lệ: logistic_regression, svm_rbf, random_forest, xgboost, mlp.
    # Mặc định: Breast Cancer dùng logistic_regression, Diabetes dùng mlp.
    model_name: str = "logistic_regression"

    # Để None: tự tìm model theo dataset/variant/model_name ở trên.
    # Hoặc điền đường dẫn tương đối/tuyệt đối tới một file .joblib.
    model_path: str | None = None

    background_samples: int = 50
    explain_samples: int = 50
    top_features: int = 20

    # None: xuất SHAP cho tất cả output. Có thể điền 0, 1, ... để chỉ vẽ một lớp.
    class_index: int | None = None

    # Chỉ dùng cho SVM/MLP; tăng giá trị này sẽ chính xác hơn nhưng chạy lâu hơn.
    kernel_nsamples: int = 200


SHAP_CONFIG = ShapConfig()

BREAST_CANCER_FILE = DATA_DIR / "breast_cancer" / "Breast_GSE45827.csv"
DIABETES_FILE = (
    DATA_DIR
    / "diabetes"
    / "diabetes_binary_health_indicators_BRFSS2015.csv"
)

# Ba thiết lập này giữ lại phần thí nghiệm xử lý mất cân bằng của bộ Diabetes.
DIABETES_VARIANTS = ("baseline", "smote", "smoteenn")
