from pathlib import Path

import pandas as pd
from sklearn.preprocessing import LabelEncoder


def _require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu: {path}\n"
            "Xem README trong thư mục data để biết tên file cần dùng."
        )


def load_breast_cancer(path: Path):
    """Đọc GSE45827 và trả về X, y, bộ mã hóa nhãn."""
    _require_file(path)
    frame = pd.read_csv(path)
    if "type" not in frame or "samples" not in frame:
        raise ValueError("Breast Cancer cần hai cột 'samples' và 'type'.")

    feature_columns = [
        column
        for column in frame.columns
        if column not in {"samples", "type"} and not column.startswith("AFFX")
    ]
    X = frame[feature_columns].apply(pd.to_numeric, errors="coerce")

    encoder = LabelEncoder()
    y = encoder.fit_transform(frame["type"].astype(str))
    return X, y, encoder


def load_diabetes(path: Path):
    """Đọc BRFSS 2015 và trả về X, y."""
    _require_file(path)
    frame = pd.read_csv(path)
    target = "Diabetes_binary"
    if target not in frame:
        raise ValueError(f"Diabetes cần cột nhãn '{target}'.")

    X = frame.drop(columns=target).apply(pd.to_numeric, errors="coerce")
    y = frame[target].astype(int).to_numpy()
    return X, y
