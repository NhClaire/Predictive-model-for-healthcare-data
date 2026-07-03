from dataclasses import dataclass

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


@dataclass(frozen=True)
class ModelSpec:
    estimator: object
    parameters: dict
    max_samples: int | None = None
    quick_max_samples: int | None = None


def get_models(task: str, random_state: int) -> dict[str, ModelSpec]:
    """Khai báo mô hình và lưới tham số ở một nơi duy nhất."""
    # Diabetes: baseline thuần, không dùng class weight. Các phiên bản SMOTE và
    # SMOTE+ENN cũng không cộng thêm class weight sau khi đã resample.
    # Breast Cancer giữ class weight như thí nghiệm đa lớp hiện tại.
    models = {
        "logistic_regression": ModelSpec(
            LogisticRegression(
                class_weight=None,
                max_iter=3000,
                random_state=random_state,
            ),
            {"model__C": [0.1, 1.0, 10.0]},
            quick_max_samples=30_000,
        ),
        "svm_rbf": ModelSpec(
            SVC(
                kernel="rbf",
                class_weight=None,
                probability=True,
                random_state=random_state,
            ),
            {
                "model__C": [1.0, 10.0],
                "model__gamma": ["scale", 0.01],
            },
            max_samples=12_000,
            quick_max_samples=5_000,
        ),
        "random_forest": ModelSpec(
            RandomForestClassifier(
                class_weight=None,
                random_state=random_state,
                n_jobs=1,
            ),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 20],
            },
            quick_max_samples=30_000,
        ),
        "mlp": ModelSpec(
            MLPClassifier(
                early_stopping=True,
                max_iter=500,
                random_state=random_state,
            ),
            {
                "model__hidden_layer_sizes": [(64,), (64, 32)],
                "model__alpha": [0.0001, 0.001],
            },
            quick_max_samples=20_000,
        ),
    }

    try:
        from xgboost import XGBClassifier

        objective = "binary:logistic" if task == "binary" else "multi:softprob"
        metric = "logloss" if task == "binary" else "mlogloss"
        models["xgboost"] = ModelSpec(
            XGBClassifier(
                objective=objective,
                eval_metric=metric,
                random_state=random_state,
                n_jobs=1,
            ),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [3, 6],
                "model__learning_rate": [0.05, 0.1],
            },
            quick_max_samples=30_000,
        )
    except ImportError:
        print("Cảnh báo: chưa cài xgboost, bỏ qua mô hình XGBoost.")

    return models
