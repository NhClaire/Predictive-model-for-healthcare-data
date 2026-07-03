# Thực nghiệm phân loại dữ liệu y tế

Đây là phiên bản mã nguồn gọn để nộp và tái lập kết quả luận văn trên hai bộ dữ
liệu:

1. Breast Cancer Gene Expression (GSE45827);
2. Diabetes Health Indicators (BRFSS 2015).

## Quy trình

### Breast Cancer

`CSV → chia train/test → điền thiếu → ANOVA (100 gene) → chuẩn hóa → mô hình`

ANOVA được fit lại bên trong từng fold của cross-validation. GridSearchCV chọn
hyperparameter trên tập train; sau đó estimator tốt nhất được refit theo từng
fold để tạo xác suất out-of-fold dùng cho tối ưu ngưỡng. Test set chỉ được dùng
một lần ở bước đánh giá.

Thiết kế này giữ đúng pipeline thực nghiệm ban đầu và không làm rò rỉ test set.
Tuy nhiên, do bước tạo OOF dùng hyperparameter đã được chọn từ cùng tập train,
điểm OOF dùng để chọn threshold có thể hơi lạc quan. Đây là limitation
double-dip CV; pipeline không sử dụng nested CV.

Với bài toán đa lớp, mỗi ngưỡng được tối ưu riêng theo F1 one-vs-rest; dự đoán
cuối dùng quy tắc heuristic `argmax(probability / threshold)`. Tối ưu OvR và
quy tắc quyết định cuối không có quan hệ tối ưu chặt chẽ, vì vậy đây được xem là
một limitation của thí nghiệm đa lớp.

### Diabetes

`CSV → chia train/test → điền thiếu → chuẩn hóa → xử lý mất cân bằng → mô hình`

Ba phiên bản được so sánh:

- baseline: dữ liệu gốc, không class weight, không resampling;
- SMOTE: dữ liệu được resample bằng SMOTE, không class weight;
- SMOTE+ENN: dữ liệu được resample bằng SMOTE+ENN, không class weight.

Với bài toán nhị phân, một ngưỡng xác suất được chọn bằng F1-score trên dự đoán
out-of-fold của tập train.

## Chỉ tiêu và đầu ra

Mỗi lần chạy tạo:

- `confusion_matrix.png`;
- `f1_binary` cho Diabetes;
- `f1_weighted` cho Breast Cancer;
- `f1_macro`;
- `roc_auc` (macro one-vs-rest với bài toán đa lớp);
- `brier_score`;
- `log_loss`;
- `calibration_curve.png`;
- `threshold_curve.png`;
- mô hình, tham số và ngưỡng đã học.

Ngoài các hình riêng của từng mô hình, pipeline còn tạo:

- `outputs/<dataset>/all_roc_curves.png`: mọi đường ROC của tất cả model/variant
  trên cùng một biểu đồ;
- `outputs/<dataset>/all_calibration_curves.png`: mọi đường calibration trên
  cùng một biểu đồ;
- `outputs/<dataset>/all_threshold_curves.png`: mọi đường F1 theo threshold
  trên cùng một biểu đồ.
- `outputs/<dataset>/tsne.png`: trực quan t-SNE mô tả phân bố các lớp. Với bộ
  Diabetes, pipeline lấy mẫu phân tầng tối đa 3.000 quan sát trước khi chạy.
  Với Breast Cancer, tối đa 2.000 gene có phương sai cao nhất được dùng. t-SNE
  được chạy trực tiếp sau chuẩn hóa, không qua PCA.

Toàn bộ số liệu tổng hợp nằm trong `outputs/<dataset>/metrics.csv`. Với Breast
Cancer, mỗi mô hình còn sinh `selected_100_genes.csv`. Hai cột
`threshold_optimization_metric` và `threshold_oof_score` ghi rõ objective cùng
điểm OOF đã dùng để chọn ngưỡng.

Hai báo cáo phân tích kết quả sau khi huấn luyện:

- `BREAST_CANCER_EXPERIMENT_RESULTS.md`;
- `DIABETES_EXPERIMENT_RESULTS.md`.

## Cấu trúc thư mục

```text
school_submission/
├── data/
│   ├── breast_cancer/
│   └── diabetes/
├── outputs/
├── src/
├── tests/
├── requirements.txt
└── run.py
```

## Cài đặt

Yêu cầu Python 3.10 trở lên.

```bash
python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux/macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Chạy thí nghiệm

Kiểm tra nhanh một mô hình:

```bash
python run.py --dataset all --models logistic_regression --quick
```

Chạy đầy đủ Breast Cancer:

```bash
python run.py --dataset breast_cancer
```

Chạy đầy đủ Diabetes:

```bash
python run.py --dataset diabetes
```

Pipeline mặc định tái sử dụng `model.joblib` và `cache.joblib` nếu dataset, cấu
hình và lưới tham số không đổi. Khi cache hợp lệ, GridSearchCV và bước tạo OOF
được bỏ qua nhưng toàn bộ hình vẫn được dựng lại. Muốn bắt buộc huấn luyện lại:

```bash
python run.py --dataset all --retrain
```

Sau khi thay dữ liệu hoặc logic xử lý, dùng `--retrain`. Thay đổi cấu hình/model
thông thường sẽ tự làm cache hết hiệu lực.

Nếu lần chạy trước dừng giữa chừng do thiếu RAM, dùng:

```bash
python run.py --dataset diabetes --resume
```

`--resume` sử dụng cache hoàn chỉnh đã có. Với output cũ chỉ có `model.joblib`
và `result.json`, nó tải model để dự đoán lại test và chuyển đổi sang cache mới
mà không huấn luyện lại. Không dùng `--resume` sau khi chủ động thay dataset
hoặc định nghĩa mô hình; khi đó hãy dùng `--retrain`.

Chạy mọi thí nghiệm có thể tốn nhiều giờ. Cờ `--quick` chỉ giới hạn số mẫu train
của bộ Diabetes; test set và toàn bộ quy trình đánh giá vẫn được giữ nguyên.
Do SVM-RBF có chi phí bộ nhớ tăng gần bậc hai theo số mẫu, mô hình này luôn dùng
tối đa 12.000 mẫu train (5.000 mẫu khi có `--quick`). Số mẫu thực tế của từng
lần chạy được ghi trong cột `training_samples`.

## Chạy SHAP cho mô hình tốt nhất

Sau khi xem `metrics.csv`, mở `src/config.py` và sửa `SHAP_CONFIG`:

```python
SHAP_CONFIG = ShapConfig(
    dataset="breast_cancer",
    variant="baseline",
    model_name="random_forest",
    model_path=None,
)
```

Nếu `model_path=None`, script tự đọc:

```text
outputs/<dataset>/<variant>/<model_name>/model.joblib
```

Có thể điền `model_path` để dùng một file `.joblib` khác. Sau đó chạy:

```bash
python run_shap.py
```

Kết quả gồm summary plot, mean absolute SHAP plot và `shap_importance.csv`, được
lưu trong `outputs/shap/<dataset>/<variant>/<model_name>/`. Với SVM và MLP,
KernelExplainer có thể chạy khá lâu; giảm `explain_samples`,
`background_samples` hoặc `kernel_nsamples` trong cấu hình nếu cần.

## Đưa dữ liệu lớn lên GitHub

`Breast_GSE45827.csv` lớn hơn giới hạn file thường của GitHub, vì vậy cần Git
LFS:

```bash
git lfs install
git add .gitattributes data
git add src tests run.py requirements.txt README.md
git commit -m "Add reproducible healthcare experiments"
git push
```

Không chỉnh sửa hay chọn ngưỡng dựa trên kết quả test. Muốn đổi seed, số fold,
số gene hoặc số bin calibration, chỉnh duy nhất trong `src/config.py`.
