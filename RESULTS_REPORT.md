# Bảng và hình tổng hợp kết quả

## Breast Cancer Gene Expression (BCGE)

### Top 20 gene sau ANOVA

| Rank | Gene | ANOVA F-score |
| --- | --- | --- |
| 1.0000 | 211161_s_at | 395.3052 |
| 2.0000 | 201744_s_at | 368.6361 |
| 3.0000 | 215076_s_at | 340.8659 |
| 4.0000 | 210809_s_at | 301.7966 |
| 5.0000 | 201852_x_at | 283.3029 |
| 6.0000 | 200795_at | 253.0628 |
| 7.0000 | 202404_s_at | 199.1647 |
| 8.0000 | 202403_s_at | 166.8603 |
| 9.0000 | 228241_at | 159.2736 |
| 10.0000 | 202310_s_at | 140.8361 |
| 11.0000 | 201438_at | 139.7296 |
| 12.0000 | 200665_s_at | 138.1267 |
| 13.0000 | 1555778_a_at | 134.2154 |
| 14.0000 | 1556499_s_at | 131.6534 |
| 15.0000 | 201893_x_at | 131.6400 |
| 16.0000 | 222358_x_at | 130.3607 |
| 17.0000 | 205225_at | 129.2721 |
| 18.0000 | 232814_x_at | 128.1897 |
| 19.0000 | 202878_s_at | 125.4315 |
| 20.0000 | 223122_s_at | 118.6754 |

### ROC One-vs-Rest

![ROC BCGE](outputs/report/bcge_ovr_roc_selected_model.png)

### Hiệu chỉnh xác suất trên tập test

| Mô hình | Test Brier score | Test log-loss |
| --- | --- | --- |
| Logistic Regression | 0.0678 | 0.1218 |
| Random Forest | 0.1440 | 0.3183 |
| SVM-RBF | 0.1588 | 0.3602 |
| XGBoost | 0.1860 | 0.3406 |
| MLP | 0.2719 | 0.5620 |

![Calibration BCGE](outputs/report/bcge_calibration_5_models.png)

Để biểu đồ có đúng 5 đường tương ứng 5 mô hình, mỗi đường gộp sáu bài toán
one-vs-rest theo micro-average (gộp toàn bộ cặp mẫu–lớp trước khi chia bin).
F1-macro không phải chỉ số hiệu chỉnh xác suất nên không dùng trong hình này.

### So sánh train và test

| Mô hình | Ngưỡng lớp 0→5 | Train OOF macro-F1 | Test macro-F1 | Train OOF macro ROC-AUC | Test macro ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.18; 0.17; 0.03; 0.32; 0.33; 0.03 | 0.9739 | 0.9443 | 0.9973 | 0.9978 |
| SVM-RBF | 0.39; 0.20; 0.08; 0.33; 0.34; 0.09 | 0.9677 | 0.9720 | 0.9973 | 0.9956 |
| Random Forest | 0.35; 0.32; 0.15; 0.34; 0.47; 0.29 | 0.9535 | 0.9095 | 0.9961 | 0.9978 |
| MLP | 0.18; 0.22; 0.62; 0.47; 0.35; 0.18 | 0.7493 | 0.8111 | 0.9521 | 0.9800 |
| XGBoost | 0.19; 0.25; 0.63; 0.41; 0.35; 0.16 | 0.9007 | 0.8956 | 0.9796 | 0.9889 |

Train là dự đoán OOF; F1 và ROC-AUC đa lớp đều dùng macro-average OvR.

### Thông số mô hình được lựa chọn

| Thông số | Giá trị |
| --- | --- |
| Bộ dữ liệu | BCGE |
| Phiên bản | Baseline |
| Mô hình | Logistic Regression |
| Tiêu chí lựa chọn | CV macro-F1 |
| Điểm CV | 0.9740481740481741 |
| Tham số tốt nhất | {"model__C": 1.0} |
| Ngưỡng tối ưu | 0.18; 0.17; 0.03; 0.32; 0.33; 0.03 |
| Số fold CV | 4 |
| Random state | 42 |
| Số mẫu train | 120 |
| Số mẫu test | 31 |
| Tiền xử lý | Median imputation → ANOVA top 100 → StandardScaler |
| Đa lớp | OvR; dự đoán bằng argmax(probability/threshold) |

### SHAP

![SHAP BCGE](outputs/report/breast_cancer_shap_beeswarm.png)

## BRFSS 2015

Tất cả cột ROC-AUC dưới đây đều được tính trên **tập test**.

### Trước tối ưu ngưỡng

| Phiên bản | Mô hình | CV F1 | Test Accuracy | Test F1 | Test macro-F1 | Test ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | Logistic Regression | 0.2434 | 0.8621 | 0.2424 | 0.5833 | 0.8192 |
| Baseline | SVM-RBF | 0.2537 | 0.8604 | 0.1013 | 0.5128 | 0.7058 |
| Baseline | Random Forest | 0.2570 | 0.8600 | 0.2610 | 0.5919 | 0.7986 |
| Baseline | MLP | 0.2569 | 0.8640 | 0.2404 | 0.5828 | 0.8256 |
| Baseline | XGBoost | 0.2645 | 0.8648 | 0.2596 | 0.5926 | 0.8243 |
| SMOTE | Logistic Regression | 0.4431 | 0.7331 | 0.4428 | 0.6336 | 0.8188 |
| SMOTE | SVM-RBF | 0.4326 | 0.7418 | 0.4343 | 0.6335 | 0.8044 |
| SMOTE | Random Forest | 0.4312 | 0.8370 | 0.4325 | 0.6687 | 0.8161 |
| SMOTE | MLP | 0.4368 | 0.7530 | 0.4343 | 0.6382 | 0.8034 |
| SMOTE | XGBoost | 0.4519 | 0.8278 | 0.4507 | 0.6743 | 0.8202 |
| SMOTE+ENN | Logistic Regression | 0.4305 | 0.7011 | 0.4310 | 0.6142 | 0.8193 |
| SMOTE+ENN | SVM-RBF | 0.4256 | 0.6728 | 0.4154 | 0.5941 | 0.8145 |
| SMOTE+ENN | Random Forest | 0.4597 | 0.7818 | 0.4600 | 0.6616 | 0.8192 |
| SMOTE+ENN | MLP | 0.4216 | 0.6863 | 0.4205 | 0.6027 | 0.8161 |
| SMOTE+ENN | XGBoost | 0.4697 | 0.8024 | 0.4652 | 0.6720 | 0.8252 |

### Sau tối ưu ngưỡng

| Phiên bản | Mô hình | CV F1 | Ngưỡng | Train OOF F1 | Test Accuracy | Test F1 | Test macro-F1 | Test ROC-AUC | Test Brier score | Test log-loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | Logistic Regression | 0.2434 | 0.2100 | 0.4607 | 0.7979 | 0.4569 | 0.6664 | 0.8192 | 0.1000 | 0.3221 |
| Baseline | SVM-RBF | 0.2537 | 0.1400 | 0.3786 | 0.7664 | 0.3873 | 0.6215 | 0.7058 | 0.1110 | 0.3721 |
| Baseline | Random Forest | 0.2570 | 0.2400 | 0.4409 | 0.7876 | 0.4391 | 0.6540 | 0.7986 | 0.1029 | 0.3915 |
| Baseline | MLP | 0.2569 | 0.2400 | 0.4693 | 0.8038 | 0.4647 | 0.6723 | 0.8256 | 0.0979 | 0.3156 |
| Baseline | XGBoost | 0.2645 | 0.2400 | 0.4668 | 0.8100 | 0.4648 | 0.6746 | 0.8243 | 0.0982 | 0.3169 |
| SMOTE | Logistic Regression | 0.4431 | 0.6200 | 0.4604 | 0.7930 | 0.4558 | 0.6640 | 0.8188 | 0.1769 | 0.5281 |
| SMOTE | SVM-RBF | 0.4326 | 0.5700 | 0.4397 | 0.7680 | 0.4366 | 0.6453 | 0.8044 | 0.1692 | 0.4958 |
| SMOTE | Random Forest | 0.4312 | 0.3900 | 0.4569 | 0.7981 | 0.4541 | 0.6651 | 0.8161 | 0.1139 | 0.3572 |
| SMOTE | MLP | 0.4368 | 0.6100 | 0.4440 | 0.8012 | 0.4357 | 0.6576 | 0.8034 | 0.1608 | 0.4776 |
| SMOTE | XGBoost | 0.4519 | 0.4300 | 0.4633 | 0.7974 | 0.4561 | 0.6658 | 0.8202 | 0.1197 | 0.3773 |
| SMOTE+ENN | Logistic Regression | 0.4305 | 0.8000 | 0.4602 | 0.8053 | 0.4566 | 0.6690 | 0.8193 | 0.2158 | 0.6933 |
| SMOTE+ENN | SVM-RBF | 0.4256 | 0.8800 | 0.4496 | 0.8073 | 0.4481 | 0.6657 | 0.8145 | 0.2438 | 0.7935 |
| SMOTE+ENN | Random Forest | 0.4597 | 0.5800 | 0.4637 | 0.8023 | 0.4590 | 0.6690 | 0.8192 | 0.1532 | 0.4768 |
| SMOTE+ENN | MLP | 0.4216 | 0.8300 | 0.4590 | 0.8026 | 0.4533 | 0.6664 | 0.8161 | 0.2292 | 0.7530 |
| SMOTE+ENN | XGBoost | 0.4697 | 0.5300 | 0.4712 | 0.8100 | 0.4647 | 0.6746 | 0.8252 | 0.1360 | 0.4183 |

### Thông số mô hình được lựa chọn theo Test ROC-AUC

| Thông số | Giá trị |
| --- | --- |
| Bộ dữ liệu | BRFSS 2015 |
| Phiên bản | Baseline |
| Mô hình | MLP |
| Tiêu chí lựa chọn | Test ROC-AUC |
| Điểm CV | 0.25690435092340974 |
| Tham số tốt nhất | {"model__alpha": 0.0001, "model__hidden_layer_sizes": [64]} |
| Ngưỡng tối ưu | 0.24 |
| Số fold CV | 4 |
| Random state | 42 |
| Số mẫu train | 202944 |
| Số mẫu test | 50736 |
| Tiền xử lý | Median imputation → StandardScaler |
| Test ROC-AUC | 0.8256165763174359 |

### SHAP

![SHAP BRFSS](outputs/report/diabetes_shap_beeswarm.png)

Các bảng CSV và ảnh 300 dpi nằm trong `outputs/report/`.
