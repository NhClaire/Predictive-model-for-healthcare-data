# Kết quả thực nghiệm trên bộ dữ liệu BRFSS 2015

## Phạm vi và cách đọc kết quả

Báo cáo tổng hợp 15 thí nghiệm trên bộ dữ liệu Diabetes Health Indicators
BRFSS 2015: năm mô hình Logistic Regression, SVM-RBF, Random Forest, MLP và
XGBoost được đánh giá với ba phiên bản dữ liệu `Baseline`, `SMOTE` và
`SMOTE+ENN`. Tập kiểm tra gồm 50.736 quan sát và không tham gia vào quá trình
chọn siêu tham số hoặc tối ưu ngưỡng.

Các chỉ số được hiểu như sau:

- **CV F1** là F1 lớp dương tốt nhất trong GridSearchCV trên tập train.
- **Train OOF F1** là F1 lớp dương trên dự đoán out-of-fold tại ngưỡng được
  chọn; đây không phải F1 tính lại trên chính dữ liệu đã dùng để fit.
- **Test F1** là F1 của lớp mắc tiểu đường (`Diabetes = 1`).
- **Test macro-F1** là trung bình F1 của lớp không mắc và lớp mắc tiểu đường,
  trong đó hai lớp có trọng số bằng nhau.
- **Test ROC-AUC** được tính từ xác suất trên tập test, không phụ thuộc ngưỡng.

Kết quả trước tối ưu sử dụng ngưỡng mặc định 0.5. Kết quả sau tối ưu sử dụng
ngưỡng cực đại hóa F1 lớp dương trên dự đoán OOF của tập train. Do BRFSS mất cân
bằng lớp, Accuracy cần được đọc cùng Test F1 và macro-F1; Accuracy cao chưa chắc
đồng nghĩa với phát hiện tốt người mắc tiểu đường.

## 1. Kết quả trước khi tối ưu ngưỡng

| Phiên bản | Mô hình | CV F1 | Test Accuracy | Test F1 | Test macro-F1 | Test ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Baseline | Logistic Regression | 0.2434 | 0.8621 | 0.2424 | 0.5833 | 0.8192 |
| Baseline | SVM-RBF | 0.2537 | 0.8604 | 0.1013 | 0.5128 | 0.7058 |
| Baseline | Random Forest | 0.2570 | 0.8600 | 0.2610 | 0.5919 | 0.7986 |
| Baseline | MLP | 0.2569 | 0.8640 | 0.2404 | 0.5828 | **0.8256** |
| Baseline | XGBoost | 0.2645 | **0.8648** | 0.2596 | 0.5926 | 0.8243 |
| SMOTE | Logistic Regression | 0.4431 | 0.7331 | 0.4428 | 0.6336 | 0.8188 |
| SMOTE | SVM-RBF | 0.4326 | 0.7418 | 0.4343 | 0.6335 | 0.8044 |
| SMOTE | Random Forest | 0.4312 | 0.8370 | 0.4325 | 0.6687 | 0.8161 |
| SMOTE | MLP | 0.4368 | 0.7530 | 0.4343 | 0.6382 | 0.8034 |
| SMOTE | XGBoost | 0.4519 | 0.8278 | 0.4507 | **0.6743** | 0.8202 |
| SMOTE+ENN | Logistic Regression | 0.4305 | 0.7011 | 0.4310 | 0.6142 | 0.8193 |
| SMOTE+ENN | SVM-RBF | 0.4256 | 0.6728 | 0.4154 | 0.5941 | 0.8145 |
| SMOTE+ENN | Random Forest | 0.4597 | 0.7818 | 0.4600 | 0.6616 | 0.8192 |
| SMOTE+ENN | MLP | 0.4216 | 0.6863 | 0.4205 | 0.6027 | 0.8161 |
| SMOTE+ENN | XGBoost | **0.4697** | 0.8024 | **0.4652** | 0.6720 | 0.8252 |

Ở ngưỡng 0.5, Baseline XGBoost đạt Accuracy cao nhất (0.8648), nhưng Test F1
chỉ đạt 0.2596. Baseline SVM-RBF cũng có Accuracy 0.8604 nhưng Test F1 chỉ
0.1013. Hai trường hợp này cho thấy ngưỡng mặc định khiến mô hình thiên về lớp
đa số. Ngược lại, SMOTE và SMOTE+ENN giảm Accuracy nhưng cải thiện rõ F1 của
lớp mắc tiểu đường.

SMOTE+ENN XGBoost đạt Test F1 cao nhất trước tối ưu (0.4652), còn SMOTE XGBoost
đạt macro-F1 cao nhất (0.6743). Baseline MLP có Test ROC-AUC cao nhất (0.8256),
theo sát là SMOTE+ENN XGBoost (0.8252). ROC-AUC cao nhưng F1 thấp ở ngưỡng 0.5
cho thấy mô hình có khả năng xếp hạng rủi ro tốt nhưng cần điều chỉnh điểm cắt.

## 2. Kết quả sau khi tối ưu ngưỡng

| Phiên bản | Mô hình | Ngưỡng | CV F1 | Train OOF F1 | Test Accuracy | Test F1 | Test macro-F1 | Test ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | Logistic Regression | 0.21 | 0.2434 | 0.4607 | 0.7979 | 0.4569 | 0.6664 | 0.8192 |
| Baseline | SVM-RBF | 0.14 | 0.2537 | 0.3786 | 0.7664 | 0.3873 | 0.6215 | 0.7058 |
| Baseline | Random Forest | 0.24 | 0.2570 | 0.4409 | 0.7876 | 0.4391 | 0.6540 | 0.7986 |
| Baseline | MLP | 0.24 | 0.2569 | 0.4693 | 0.8038 | 0.4647 | 0.6723 | **0.8256** |
| Baseline | XGBoost | 0.24 | 0.2645 | 0.4668 | 0.8100 | **0.4648** | **0.6746** | 0.8243 |
| SMOTE | Logistic Regression | 0.62 | 0.4431 | 0.4604 | 0.7930 | 0.4558 | 0.6640 | 0.8188 |
| SMOTE | SVM-RBF | 0.57 | 0.4326 | 0.4397 | 0.7680 | 0.4366 | 0.6453 | 0.8044 |
| SMOTE | Random Forest | 0.39 | 0.4312 | 0.4569 | 0.7981 | 0.4541 | 0.6651 | 0.8161 |
| SMOTE | MLP | 0.61 | 0.4368 | 0.4440 | 0.8012 | 0.4357 | 0.6576 | 0.8034 |
| SMOTE | XGBoost | 0.43 | 0.4519 | 0.4633 | 0.7974 | 0.4561 | 0.6658 | 0.8202 |
| SMOTE+ENN | Logistic Regression | 0.80 | 0.4305 | 0.4602 | 0.8053 | 0.4566 | 0.6690 | 0.8193 |
| SMOTE+ENN | SVM-RBF | 0.88 | 0.4256 | 0.4496 | 0.8073 | 0.4481 | 0.6657 | 0.8145 |
| SMOTE+ENN | Random Forest | 0.58 | 0.4597 | 0.4637 | 0.8023 | 0.4590 | 0.6690 | 0.8192 |
| SMOTE+ENN | MLP | 0.83 | 0.4216 | 0.4590 | 0.8026 | 0.4533 | 0.6664 | 0.8161 |
| SMOTE+ENN | XGBoost | 0.53 | **0.4697** | **0.4712** | **0.8100** | 0.4647 | 0.6746 | 0.8252 |

Tối ưu ngưỡng cải thiện mạnh các mô hình Baseline vốn dự đoán ít ca dương tính.
Ví dụ, Test F1 của Baseline Logistic Regression tăng từ 0.2424 lên 0.4569,
Baseline MLP tăng từ 0.2404 lên 0.4647 và Baseline XGBoost tăng từ 0.2596 lên
0.4648. Accuracy giảm vì mô hình dự đoán nhiều trường hợp dương tính hơn, nhưng
F1 lớp bệnh và macro-F1 tăng đáng kể; đây là đánh đổi phù hợp hơn trong bài toán
sàng lọc trên dữ liệu mất cân bằng.

Sau tối ưu, Baseline XGBoost có Test F1 cao nhất (0.4648) và macro-F1 cao nhất
(0.6746). SMOTE+ENN XGBoost gần như tương đương về Test F1 (0.4647), đồng thời
có CV F1 và Train OOF F1 cao nhất. Baseline MLP tiếp tục có Test ROC-AUC cao
nhất (0.8256). ROC-AUC giữ nguyên trước và sau tối ưu vì chỉ thay đổi ngưỡng,
không thay đổi xác suất dự đoán.

## 3. Brier score và log-loss sau thực nghiệm

| Phiên bản | Mô hình | Test Brier score ↓ | Test log-loss ↓ |
|---|---|---:|---:|
| Baseline | Logistic Regression | 0.1000 | 0.3221 |
| Baseline | SVM-RBF | 0.1110 | 0.3721 |
| Baseline | Random Forest | 0.1029 | 0.3915 |
| Baseline | MLP | **0.0979** | **0.3156** |
| Baseline | XGBoost | 0.0982 | 0.3169 |
| SMOTE | Logistic Regression | 0.1769 | 0.5281 |
| SMOTE | SVM-RBF | 0.1692 | 0.4958 |
| SMOTE | Random Forest | 0.1139 | 0.3572 |
| SMOTE | MLP | 0.1608 | 0.4776 |
| SMOTE | XGBoost | 0.1197 | 0.3773 |
| SMOTE+ENN | Logistic Regression | 0.2158 | 0.6933 |
| SMOTE+ENN | SVM-RBF | 0.2438 | 0.7935 |
| SMOTE+ENN | Random Forest | 0.1532 | 0.4768 |
| SMOTE+ENN | MLP | 0.2292 | 0.7530 |
| SMOTE+ENN | XGBoost | 0.1360 | 0.4183 |

Brier score đo sai số bình phương của xác suất dự đoán; log-loss phạt mạnh các
dự đoán sai nhưng quá tự tin. Cả hai chỉ số đều càng thấp càng tốt. Baseline MLP
tốt nhất với Brier score 0.0979 và log-loss 0.3156. Baseline XGBoost đứng rất
gần với Brier score 0.0982 và log-loss 0.3169. Nhìn chung, các mô hình Baseline
có chất lượng xác suất tốt hơn các phiên bản resampling.

SMOTE và SMOTE+ENN thay đổi phân bố lớp trong dữ liệu huấn luyện, vì vậy xác
suất đầu ra có thể bị dịch khỏi tỷ lệ mắc bệnh thật trên tập test. Điều này giải
thích vì sao các phiên bản resampling có thể cải thiện F1 nhưng Brier score và
log-loss lại cao hơn. Nếu xác suất được dùng như một ước lượng nguy cơ lâm sàng,
cần cân nhắc thêm bước hiệu chỉnh xác suất sau huấn luyện.

Brier score và log-loss được tính từ xác suất nên không thay đổi khi chỉ đổi
threshold. Chúng được trình bày riêng để đánh giá chất lượng xác suất, không
được dùng để kết luận trực tiếp rằng bước tối ưu ngưỡng tốt hay xấu.

## Lưu ý về nguồn kết quả và kết luận

Ba dòng SMOTE+ENN của Logistic Regression, SVM-RBF và Random Forest được khôi
phục từ cache hoàn chỉnh gần nhất sau khi lần chạy mới bị dừng. Đây là kết quả
thực đã lưu, không phải số ước đoán, nhưng cần chạy lại nếu yêu cầu tất cả thí
nghiệm phải đến từ cùng một lượt chạy cuối.

Nếu ưu tiên hiệu quả phân loại sau tối ưu ngưỡng, Baseline XGBoost và
SMOTE+ENN XGBoost là hai cấu hình nổi bật. Nếu ưu tiên khả năng xếp hạng nguy cơ
và chất lượng xác suất, Baseline MLP phù hợp hơn vì có Test ROC-AUC cao nhất,
đồng thời Brier score và log-loss thấp nhất.
