# So sánh kết quả thực nghiệm trên bộ dữ liệu Diabetes

> **Trạng thái:** Các bảng dưới đây được tạo trước khi bỏ `class_weight` khỏi
> Logistic Regression, SVM-RBF và Random Forest cho bài toán Diabetes. Cần chạy
> lại ba mô hình này trên cả baseline, SMOTE và SMOTE+ENN, sau đó cập nhật báo
> cáo trước khi sử dụng trong khóa luận. Kết quả MLP và XGBoost vẫn còn hiệu lực.

## 1. Phạm vi và cách đọc kết quả

Báo cáo này tổng hợp 15 thí nghiệm, gồm 5 mô hình trên 3 phiên bản dữ liệu:

- `baseline`;
- `SMOTE`;
- `SMOTE+ENN`.

Tập kiểm tra gồm 50.736 quan sát và không tham gia vào quá trình chọn siêu tham
số hoặc tối ưu ngưỡng. Các khái niệm trong bảng được hiểu như sau:

- **CV F1**: F1 lớp dương tốt nhất trong GridSearchCV, dùng để chọn siêu tham số.
- **Train OOF F1**: F1 trên xác suất out-of-fold của tập train tại ngưỡng được
  chọn. Đây không phải F1 tính trực tiếp trên chính dữ liệu đã fit.
- **Test F1**: F1 của lớp dương `Diabetes = 1`.
- **Test macro-F1**: trung bình không trọng số giữa F1 của hai lớp.
- **AUC**: ROC-AUC tính từ xác suất, không phụ thuộc ngưỡng phân loại.
- **Brier score** và **log-loss**: đánh giá chất lượng xác suất; càng thấp càng
  tốt và không thay đổi khi chỉ đổi threshold.

Kết quả “trước tối ưu” sử dụng ngưỡng mặc định `0,5`. Kết quả “sau tối ưu” sử
dụng ngưỡng được chọn bằng cách cực đại F1 lớp dương trên dự đoán OOF của tập
train.

## 2. Kết quả trước khi tối ưu ngưỡng

| Phiên bản | Mô hình | CV F1 | Test Accuracy | Test F1 | Test macro-F1 | Test AUC |
|---|---|---:|---:|---:|---:|---:|
| Baseline | Logistic Regression | 0.4431 | 0.7315 | 0.4413 | 0.6323 | 0.8196 |
| Baseline | SVM-RBF | 0.4294 | 0.8611 | 0.1473 | 0.5359 | 0.8180 |
| Baseline | Random Forest | 0.3975 | 0.8275 | 0.4034 | 0.6513 | 0.8034 |
| Baseline | MLP | 0.2569 | 0.8640 | 0.2404 | 0.5828 | **0.8256** |
| Baseline | XGBoost | 0.2645 | **0.8648** | 0.2596 | 0.5926 | 0.8243 |
| SMOTE | Logistic Regression | 0.4431 | 0.7331 | 0.4428 | 0.6336 | 0.8188 |
| SMOTE | SVM-RBF | 0.4326 | 0.7374 | 0.4338 | 0.6314 | 0.8044 |
| SMOTE | Random Forest | 0.4312 | 0.8370 | 0.4325 | 0.6687 | 0.8161 |
| SMOTE | MLP | 0.4368 | 0.7530 | 0.4343 | 0.6382 | 0.8034 |
| SMOTE | XGBoost | 0.4519 | 0.8278 | 0.4507 | **0.6743** | 0.8202 |
| SMOTE+ENN | Logistic Regression | 0.4305 | 0.7011 | 0.4310 | 0.6142 | 0.8193 |
| SMOTE+ENN | SVM-RBF | 0.4256 | 0.6689 | 0.4137 | 0.5915 | 0.8145 |
| SMOTE+ENN | Random Forest | 0.4597 | 0.7818 | 0.4600 | 0.6616 | 0.8192 |
| SMOTE+ENN | MLP | 0.4216 | 0.6863 | 0.4205 | 0.6027 | 0.8161 |
| SMOTE+ENN | XGBoost | **0.4697** | 0.8024 | **0.4652** | 0.6720 | 0.8252 |

Ở ngưỡng `0,5`, Accuracy cao không đồng nghĩa với khả năng phát hiện lớp bệnh
tốt. Ví dụ, SVM-RBF baseline đạt Accuracy 0,8611 nhưng F1 lớp dương chỉ đạt
0,1473. Đây là biểu hiện điển hình khi dùng ngưỡng mặc định trên dữ liệu mất cân
bằng.

## 3. Kết quả sau khi tối ưu ngưỡng

| Phiên bản | Mô hình | Ngưỡng | CV F1 | Train OOF F1 | Test Accuracy | Test F1 | Test macro-F1 | Test AUC | Brier ↓ | Log-loss ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | Logistic Regression | 0.62 | **0.4431** | 0.4604 | 0.7950 | 0.4576 | 0.6656 | 0.8196 | 0.1776 | 0.5304 |
| Baseline | SVM-RBF | 0.23 | 0.4294 | 0.4532 | 0.7865 | 0.4562 | 0.6617 | 0.8180 | 0.0997 | 0.3205 |
| Baseline | Random Forest | 0.35 | 0.3975 | 0.4370 | 0.7642 | 0.4318 | 0.6415 | 0.8034 | 0.1179 | 0.3680 |
| Baseline | MLP | 0.24 | 0.2569 | **0.4693** | 0.8038 | 0.4647 | 0.6723 | **0.8256** | **0.0979** | **0.3156** |
| Baseline | XGBoost | 0.24 | 0.2645 | 0.4668 | 0.8100 | **0.4648** | **0.6746** | 0.8243 | 0.0982 | 0.3169 |
| SMOTE | Logistic Regression | 0.62 | 0.4431 | 0.4604 | 0.7930 | 0.4558 | 0.6640 | 0.8188 | 0.1769 | 0.5281 |
| SMOTE | SVM-RBF | 0.57 | 0.4326 | 0.4397 | 0.7680 | 0.4366 | 0.6453 | 0.8044 | 0.1692 | 0.4958 |
| SMOTE | Random Forest | 0.39 | 0.4312 | 0.4569 | 0.7981 | 0.4541 | 0.6651 | 0.8161 | **0.1139** | **0.3572** |
| SMOTE | MLP | 0.61 | 0.4368 | 0.4440 | **0.8012** | 0.4357 | 0.6576 | 0.8034 | 0.1608 | 0.4776 |
| SMOTE | XGBoost | 0.43 | **0.4519** | **0.4633** | 0.7974 | **0.4561** | **0.6658** | **0.8202** | 0.1197 | 0.3773 |
| SMOTE+ENN | Logistic Regression | 0.80 | 0.4305 | 0.4602 | 0.8053 | 0.4566 | 0.6690 | 0.8193 | 0.2158 | 0.6933 |
| SMOTE+ENN | SVM-RBF | 0.88 | 0.4256 | 0.4496 | 0.8073 | 0.4481 | 0.6657 | 0.8145 | 0.2438 | 0.7935 |
| SMOTE+ENN | Random Forest | 0.58 | 0.4597 | 0.4637 | 0.8023 | 0.4590 | 0.6690 | 0.8192 | 0.1532 | 0.4768 |
| SMOTE+ENN | MLP | 0.83 | 0.4216 | 0.4590 | 0.8026 | 0.4533 | 0.6664 | 0.8161 | 0.2292 | 0.7530 |
| SMOTE+ENN | XGBoost | 0.53 | **0.4697** | **0.4712** | **0.8100** | **0.4647** | **0.6746** | **0.8252** | **0.1360** | **0.4183** |

Các giá trị in đậm trong từng nhóm thể hiện kết quả tốt nhất của phiên bản đó.

## 4. So sánh ba phiên bản theo từng mô hình

### 4.1. Test F1 sau tối ưu ngưỡng

| Mô hình | Baseline | SMOTE | SMOTE+ENN | Phiên bản tốt nhất |
|---|---:|---:|---:|---|
| Logistic Regression | **0.4576** | 0.4558 | 0.4566 | Baseline |
| SVM-RBF | **0.4562** | 0.4366 | 0.4481 | Baseline |
| Random Forest | 0.4318 | 0.4541 | **0.4590** | SMOTE+ENN |
| MLP | **0.4647** | 0.4357 | 0.4533 | Baseline |
| XGBoost | **0.4648** | 0.4561 | 0.4647 | Baseline, gần như hòa SMOTE+ENN |

SMOTE+ENN cải thiện Random Forest rõ nhất. Ngược lại, SMOTE đơn thuần không tạo
ra F1 cao nhất cho bất kỳ mô hình nào sau khi đã tối ưu threshold.

### 4.2. Trung bình mô tả trên năm mô hình

| Phiên bản | Accuracy | Test F1 | Test macro-F1 | AUC | Brier ↓ | Log-loss ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.7919 | 0.4550 | 0.6631 | 0.8182 | **0.1182** | **0.3703** |
| SMOTE | 0.7916 | 0.4477 | 0.6595 | 0.8126 | 0.1481 | 0.4472 |
| SMOTE+ENN | **0.8055** | **0.4563** | **0.6689** | **0.8189** | 0.1956 | 0.6270 |

Các giá trị trung bình chỉ dùng để mô tả xu hướng chung, không thay thế so sánh
theo từng mô hình. Đặc biệt, SVM-RBF chỉ dùng 12.000 mẫu train do chi phí bộ nhớ
gần bậc hai, trong khi các mô hình còn lại dùng 202.944 mẫu.

## 5. Ảnh hưởng của tối ưu ngưỡng

Tối ưu threshold có tác động mạnh nhất đối với các mô hình baseline có xác suất
tập trung dưới 0,5:

- SVM-RBF baseline: Test F1 tăng từ 0,1473 lên 0,4562.
- MLP baseline: Test F1 tăng từ 0,2404 lên 0,4647.
- XGBoost baseline: Test F1 tăng từ 0,2596 lên 0,4648.

Trong các trường hợp này, Accuracy giảm so với ngưỡng 0,5 vì mô hình dự đoán
nhiều trường hợp dương tính hơn, nhưng F1 lớp bệnh và macro-F1 tăng đáng kể. Do
mục tiêu của bài toán là phát hiện người mắc tiểu đường trên dữ liệu mất cân
bằng, sự đánh đổi này hợp lý hơn việc chỉ tối đa hóa Accuracy.

Tối ưu ngưỡng không phải lúc nào cũng cải thiện Test F1. Random Forest và
XGBoost với SMOTE+ENN giảm rất nhẹ:

- Random Forest SMOTE+ENN: 0,4600 xuống 0,4590.
- XGBoost SMOTE+ENN: 0,4652 xuống 0,4647.

Điều này xảy ra vì threshold được chọn trên OOF train, không trực tiếp trên test.
Sai khác nhỏ là biểu hiện bình thường của khả năng khái quát hóa, đồng thời xác
nhận test set không bị dùng để chọn threshold.

## 6. Kết luận chính

1. **Mô hình có Test F1 cao nhất:** XGBoost baseline, F1 = 0,4648. Tuy nhiên,
   XGBoost SMOTE+ENN gần như tương đương với F1 = 0,4647.
2. **Cấu hình có CV F1 và Train OOF F1 cao nhất:** XGBoost SMOTE+ENN, lần lượt
   đạt 0,4697 và 0,4712.
3. **AUC cao nhất:** MLP baseline, AUC = 0,8256; XGBoost SMOTE+ENN đứng rất gần
   với AUC = 0,8252.
4. **Chất lượng xác suất tốt nhất:** MLP baseline có Brier = 0,0979 và log-loss
   = 0,3156, thấp nhất trong 15 thí nghiệm.
5. **Xu hướng theo phiên bản:** SMOTE+ENN có Accuracy, F1, macro-F1 và AUC trung
   bình cao nhất; baseline có Brier và log-loss tốt hơn rõ rệt.
6. **Vai trò của tối ưu ngưỡng:** đặc biệt quan trọng với baseline SVM-RBF, MLP
   và XGBoost; nếu giữ ngưỡng 0,5, kết luận về chất lượng các mô hình này sẽ bị
   sai lệch.

## 7. Lưu ý phương pháp luận cần xử lý trước khi đưa vào khóa luận

Mã nguồn đã được sửa để mọi mô hình Diabetes không dùng class weight. Baseline
hiện được định nghĩa thống nhất là **dữ liệu gốc, không class weight, không
resampling**. Do các bảng trên vẫn chứa kết quả cũ, cần chạy lại Logistic
Regression, SVM-RBF và Random Forest trên ba phiên bản dữ liệu.

Ngoài ra, các kết quả khôi phục từ output cũ vẫn giữ đúng model, threshold và
metric đã huấn luyện, nhưng không còn toàn bộ dãy điểm của threshold curve trong
cache mới. Điều này không ảnh hưởng các giá trị trong báo cáo; nó chỉ giới hạn
khả năng dựng lại đường threshold tổng hợp đầy đủ mà không huấn luyện lại.
