# So sánh kết quả thực nghiệm trên bộ dữ liệu Breast Cancer

## 1. Phạm vi và cách đọc kết quả

Báo cáo này so sánh 5 mô hình trên bộ dữ liệu Breast Cancer Gene Expression
GSE45827:

- Logistic Regression;
- SVM-RBF;
- Random Forest;
- MLP;
- XGBoost.

Dữ liệu được chia thành 120 mẫu train và 31 mẫu test theo phương pháp phân tầng.
Trong mỗi fold CV, pipeline điền giá trị thiếu, dùng ANOVA chọn 100 gene, chuẩn
hóa và huấn luyện mô hình. Test set không tham gia vào quá trình chọn gene, chọn
siêu tham số hoặc tìm threshold.

Các khái niệm trong bảng được hiểu như sau:

- **CV macro-F1**: macro-F1 tốt nhất của GridSearchCV.
- **Train OOF F1 trung bình**: trung bình F1 one-vs-rest tốt nhất của sáu lớp
  trên dự đoán out-of-fold train.
- **Weighted-F1**: F1 trung bình có trọng số theo số mẫu của từng lớp.
- **Macro-F1**: F1 trung bình không trọng số giữa sáu lớp.
- **AUC**: macro ROC-AUC one-vs-rest, tính từ xác suất.
- **Brier score** và **log-loss**: đánh giá xác suất; càng thấp càng tốt và
  không thay đổi khi chỉ đổi quy tắc quyết định.

“Trước tối ưu” sử dụng `argmax(probability)`. “Sau tối ưu” sử dụng một threshold
riêng cho mỗi lớp, sau đó dự đoán bằng:

```text
argmax(probability / threshold)
```

Thứ tự lớp do `LabelEncoder` sử dụng là:

```text
HER, basal, cell_line, luminal_A, luminal_B, normal
```

## 2. Ngưỡng tối ưu theo từng lớp

| Mô hình | HER | basal | cell_line | luminal_A | luminal_B | normal |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.18 | 0.17 | 0.03 | 0.32 | 0.33 | 0.03 |
| SVM-RBF | 0.39 | 0.20 | 0.08 | 0.33 | 0.34 | 0.09 |
| Random Forest | 0.35 | 0.32 | 0.15 | 0.34 | 0.47 | 0.29 |
| MLP | 0.18 | 0.22 | 0.62 | 0.47 | 0.35 | 0.18 |
| XGBoost | 0.19 | 0.25 | 0.63 | 0.41 | 0.35 | 0.16 |

Các threshold trên được tối ưu riêng theo F1 one-vs-rest. Chúng không phải xác
suất tối thiểu tuyệt đối để nhận một lớp; khi dự đoán, pipeline so sánh tỷ số
`probability / threshold` giữa tất cả các lớp.

## 3. Kết quả trước khi tối ưu ngưỡng

| Mô hình | CV macro-F1 | Test Accuracy | Test weighted-F1 | Test macro-F1 | Test AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | **0.9740** | 0.9355 | 0.9353 | 0.9443 | **0.9978** |
| SVM-RBF | 0.9675 | 0.9032 | 0.8992 | 0.8595 | 0.9956 |
| Random Forest | 0.9473 | **0.9677** | **0.9675** | **0.9720** | **0.9978** |
| MLP | 0.6295 | 0.9355 | 0.9313 | 0.9038 | 0.9800 |
| XGBoost | 0.8996 | 0.8710 | 0.8668 | 0.8275 | 0.9889 |

Với quy tắc argmax mặc định, Random Forest có Accuracy, weighted-F1 và
macro-F1 cao nhất. Logistic Regression có CV macro-F1 cao nhất và đồng hạng với
Random Forest về AUC.

## 4. Kết quả sau khi tối ưu ngưỡng

| Mô hình | CV macro-F1 | Train OOF F1 TB | Test Accuracy | Test weighted-F1 | Test macro-F1 | Test AUC | Brier ↓ | Log-loss ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | **0.9740** | 0.9742 | 0.9355 | 0.9353 | 0.9443 | **0.9978** | **0.0678** | **0.1218** |
| SVM-RBF | 0.9675 | **0.9744** | **0.9677** | **0.9675** | **0.9720** | 0.9956 | 0.1588 | 0.3602 |
| Random Forest | 0.9473 | 0.9608 | 0.9032 | 0.9045 | 0.9095 | **0.9978** | 0.1440 | 0.3183 |
| MLP | 0.6295 | 0.7882 | 0.8387 | 0.8387 | 0.8111 | 0.9800 | 0.2719 | 0.5620 |
| XGBoost | 0.8996 | 0.9220 | 0.9032 | 0.9030 | 0.8956 | 0.9889 | 0.1860 | 0.3406 |

Sau tối ưu ngưỡng, SVM-RBF đạt Accuracy, weighted-F1 và macro-F1 cao nhất.
Logistic Regression có Brier score và log-loss thấp nhất, cho thấy xác suất của
mô hình này được hiệu chỉnh tốt nhất trong năm mô hình.

## 5. Ảnh hưởng trực tiếp của tối ưu ngưỡng

| Mô hình | Δ Accuracy | Δ weighted-F1 | Δ macro-F1 | Kết quả |
|---|---:|---:|---:|---|
| Logistic Regression | 0.0000 | 0.0000 | 0.0000 | Không đổi |
| SVM-RBF | +0.0645 | +0.0683 | **+0.1125** | Cải thiện rõ |
| Random Forest | -0.0645 | -0.0631 | -0.0625 | Giảm |
| MLP | **-0.0968** | **-0.0926** | **-0.0927** | Giảm mạnh |
| XGBoost | +0.0323 | +0.0362 | +0.0682 | Cải thiện |

Tối ưu threshold không bảo đảm cải thiện test set:

- SVM-RBF và XGBoost được cải thiện;
- Logistic Regression giữ nguyên dự đoán;
- Random Forest và MLP giảm hiệu năng.

Kết quả này không phải mâu thuẫn. Threshold được tối ưu trên OOF train chứ không
trên test. Ngoài ra, mỗi threshold được chọn độc lập theo bài toán one-vs-rest,
trong khi quyết định cuối lại dùng heuristic `argmax(probability / threshold)`.
Do đó, sáu threshold tốt nhất riêng lẻ không nhất thiết tạo ra macro-F1 đa lớp
tốt nhất khi kết hợp.

## 6. F1 theo từng lớp trước và sau tối ưu

### 6.1. Trước tối ưu — argmax

| Mô hình | HER | basal | cell_line | luminal_A | luminal_B | normal |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9231 | 1.0000 | 1.0000 | 0.9091 | 0.8333 | 1.0000 |
| SVM-RBF | 1.0000 | 1.0000 | 0.8000 | 0.8333 | 0.8571 | 0.6667 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 0.9091 | 0.9231 | 1.0000 |
| MLP | 1.0000 | 1.0000 | 1.0000 | 0.8333 | 0.9231 | 0.6667 |
| XGBoost | 1.0000 | 0.8750 | 0.6667 | 0.8333 | 0.9231 | 0.6667 |

### 6.2. Sau tối ưu — argmax(probability / threshold)

| Mô hình | HER | basal | cell_line | luminal_A | luminal_B | normal |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9231 | 1.0000 | 1.0000 | 0.9091 | 0.8333 | 1.0000 |
| SVM-RBF | 1.0000 | 1.0000 | 1.0000 | 0.9091 | 0.9231 | 1.0000 |
| Random Forest | 1.0000 | 0.9333 | 0.8571 | 0.8333 | 0.8333 | 1.0000 |
| MLP | 0.8000 | 0.9333 | 0.8000 | 0.8333 | 0.8333 | 0.6667 |
| XGBoost | 1.0000 | 0.8750 | 0.6667 | 0.9091 | 0.9231 | 1.0000 |

SVM-RBF cải thiện chủ yếu ở `cell_line`, `luminal_A`, `luminal_B` và `normal`.
Ngược lại, MLP giảm ở nhiều lớp, giải thích mức giảm macro-F1 sau tối ưu.

## 7. Kết luận chính

1. **Mô hình tốt nhất trước tối ưu threshold:** Random Forest, với Accuracy =
   0.9677 và macro-F1 = 0.9720.
2. **Mô hình tốt nhất sau tối ưu threshold:** SVM-RBF, với Accuracy = 0.9677 và
   macro-F1 = 0.9720.
3. **CV macro-F1 cao nhất:** Logistic Regression, đạt 0.9740.
4. **AUC cao nhất:** Logistic Regression và Random Forest, cùng đạt 0.9978.
5. **Xác suất tốt nhất:** Logistic Regression, Brier = 0.0678 và log-loss =
   0.1218.
6. **Tối ưu threshold có lợi nhất:** SVM-RBF, macro-F1 tăng 0.1125.
7. **Tối ưu threshold gây giảm mạnh nhất:** MLP, macro-F1 giảm 0.0927.

## 8. Lưu ý phương pháp luận

### 8.1. Test set nhỏ

Test set chỉ có 31 mẫu. Một dự đoán đúng hoặc sai làm Accuracy thay đổi khoảng:

```text
1 / 31 ≈ 0,0323
```

Vì vậy, chênh lệch một vài phần trăm cần được diễn giải thận trọng. Các kết quả
CV, F1 theo lớp, AUC và confusion matrix nên được xem xét đồng thời.

### 8.2. Train OOF F1 không phải final multiclass F1

`Train OOF F1 trung bình` là trung bình của sáu F1 one-vs-rest, trong đó mỗi lớp
được tối ưu threshold riêng. Nó không phải macro-F1 của một vector dự đoán đa
lớp duy nhất và có xu hướng lạc quan hơn kết quả quyết định cuối.

### 8.3. Double-dip CV

Hyperparameter được chọn bằng GridSearchCV trước khi estimator tốt nhất được
dùng để tạo dự đoán OOF cho threshold. Test set vẫn hoàn toàn độc lập, nhưng
Train OOF F1 dùng để chọn threshold có thể hơi lạc quan do tái sử dụng cùng cấu
trúc CV. Đây là limitation cần ghi nhận, không phải leakage test.

### 8.4. Heuristic threshold đa lớp

Tối ưu one-vs-rest riêng lẻ và quyết định bằng
`argmax(probability / threshold)` không tạo thành một bài toán tối ưu chung.
Kết quả Random Forest và MLP cho thấy heuristic này có thể làm giảm hiệu năng.
Do đó, báo cáo nên trình bày cả kết quả argmax mặc định và kết quả sau tối ưu,
thay vì mặc định xem threshold optimization luôn tốt hơn.

### 8.5. Trọng số lớp

Trong mã hiện tại, Logistic Regression, SVM-RBF và Random Forest dùng
`class_weight="balanced"`, còn MLP và XGBoost không dùng cơ chế tương đương.
Điều này cần được mô tả khi so sánh mô hình, dù Breast Cancer không có ba phiên
bản resampling như Diabetes.
