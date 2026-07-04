# Kết quả thực nghiệm trên bộ dữ liệu Breast Cancer Gene Expression

## Phạm vi và cách đọc kết quả

Báo cáo này tổng hợp năm mô hình gồm Logistic Regression, SVM-RBF, Random
Forest, MLP và XGBoost trên bộ dữ liệu Breast Cancer Gene Expression
GSE45827 (BCGE). Dữ liệu được chia phân tầng thành 120 mẫu huấn luyện và 31 mẫu
kiểm tra. Trong từng fold cross-validation, pipeline thực hiện điền giá trị
thiếu, chọn 100 gene bằng ANOVA, chuẩn hóa dữ liệu và huấn luyện mô hình. Tập
kiểm tra không được dùng để chọn gene, siêu tham số hoặc ngưỡng.

BCGE là bài toán sáu lớp theo thứ tự `HER`, `basal`, `cell_line`, `luminal_A`,
`luminal_B`, `normal`. Các chỉ số được hiểu như sau:

- **CV macro-F1** là macro-F1 tốt nhất thu được trong GridSearchCV trên tập
  huấn luyện.
- **Train OOF F1 TB (OvR)** là trung bình sáu F1 one-vs-rest trên dự đoán
  out-of-fold tại ngưỡng tối ưu của từng lớp. Đây không phải F1 tính lại trên
  chính dữ liệu đã dùng để fit.
- **Test weighted-F1** có tính đến số lượng mẫu của từng lớp; **Test macro-F1**
  cho sáu lớp trọng số bằng nhau.
- **Test ROC-AUC** là macro ROC-AUC theo chiến lược one-vs-rest, được tính từ
  xác suất dự đoán.

Trước tối ưu ngưỡng, nhãn dự đoán là lớp có xác suất lớn nhất:
`argmax(probability)`. Sau tối ưu, mỗi lớp có một ngưỡng riêng được học từ dự
đoán OOF của tập train; nhãn cuối cùng được chọn bằng
`argmax(probability / threshold)`.

## 1. Kết quả trước khi tối ưu ngưỡng

| Mô hình | CV macro-F1 | Test Accuracy | Test weighted-F1 | Test macro-F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | **0.9740** | 0.9355 | 0.9353 | 0.9443 | **0.9978** |
| SVM-RBF | 0.9675 | 0.9032 | 0.8992 | 0.8595 | 0.9956 |
| Random Forest | 0.9473 | **0.9677** | **0.9675** | **0.9720** | **0.9978** |
| MLP | 0.6295 | 0.9355 | 0.9313 | 0.9038 | 0.9800 |
| XGBoost | 0.8996 | 0.8710 | 0.8668 | 0.8275 | 0.9889 |

Ở quy tắc `argmax` mặc định, Random Forest đạt Test Accuracy, weighted-F1 và
macro-F1 cao nhất. Logistic Regression có CV macro-F1 cao nhất; điều này cho
thấy mô hình ổn định tốt trên các fold huấn luyện. Logistic Regression và
Random Forest cùng đạt Test ROC-AUC 0.9978, tức khả năng xếp hạng mẫu theo từng
lớp rất tốt. Tuy nhiên, tập test chỉ có 31 mẫu nên một dự đoán đúng hoặc sai đã
làm Accuracy thay đổi khoảng `1/31 = 0.0323`; vì vậy chênh lệch nhỏ cần được
diễn giải thận trọng.

## 2. Kết quả sau khi tối ưu ngưỡng

| Mô hình | Ngưỡng theo lớp 0→5 | Train OOF F1 TB (OvR) | Test Accuracy | Test weighted-F1 | Test macro-F1 | Test ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.18; 0.17; 0.03; 0.32; 0.33; 0.03 | 0.9742 | 0.9355 | 0.9353 | 0.9443 | **0.9978** |
| SVM-RBF | 0.39; 0.20; 0.08; 0.33; 0.34; 0.09 | **0.9744** | **0.9677** | **0.9675** | **0.9720** | 0.9956 |
| Random Forest | 0.35; 0.32; 0.15; 0.34; 0.47; 0.29 | 0.9608 | 0.9032 | 0.9045 | 0.9095 | **0.9978** |
| MLP | 0.18; 0.22; 0.62; 0.47; 0.35; 0.18 | 0.7882 | 0.8387 | 0.8387 | 0.8111 | 0.9800 |
| XGBoost | 0.19; 0.25; 0.63; 0.41; 0.35; 0.16 | 0.9220 | 0.9032 | 0.9030 | 0.8956 | 0.9889 |

Sau tối ưu ngưỡng, SVM-RBF đạt Test Accuracy, weighted-F1 và macro-F1 cao nhất,
đồng thời Train OOF F1 trung bình cũng cao nhất. So với ngưỡng mặc định,
macro-F1 của SVM-RBF tăng từ 0.8595 lên 0.9720 và XGBoost tăng từ 0.8275 lên
0.8956. Logistic Regression không đổi dự đoán. Random Forest và MLP giảm hiệu
năng trên test; đây không phải mâu thuẫn vì ngưỡng được tối ưu trên OOF train,
không phải trên test, và sáu ngưỡng OvR riêng lẻ không bảo đảm tối ưu đồng thời
quyết định đa lớp cuối cùng.

Test ROC-AUC không thay đổi trước và sau tối ưu vì AUC được tính trực tiếp từ
xác suất, còn tối ưu ngưỡng chỉ thay đổi cách chuyển xác suất thành nhãn.

## 3. Brier score và log-loss sau thực nghiệm

| Mô hình | Test Brier score ↓ | Test log-loss ↓ |
|---|---:|---:|
| Logistic Regression | **0.0678** | **0.1218** |
| SVM-RBF | 0.1588 | 0.3602 |
| Random Forest | 0.1440 | 0.3183 |
| MLP | 0.2719 | 0.5620 |
| XGBoost | 0.1860 | 0.3406 |

Brier score và log-loss đều đánh giá chất lượng xác suất dự đoán và đều càng
thấp càng tốt. Brier score đo sai số bình phương giữa xác suất dự đoán và nhãn
thật; log-loss phạt mạnh hơn các dự đoán sai nhưng quá tự tin. Logistic
Regression tốt nhất ở cả hai chỉ số, cho thấy xác suất của mô hình này đáng tin
cậy nhất trong năm mô hình. MLP có Brier score và log-loss cao nhất, phản ánh
chất lượng xác suất kém ổn định hơn.

Hai chỉ số này được tính trên xác suất của tập test và không thay đổi khi chỉ
đổi ngưỡng quyết định. Vì vậy, chúng được trình bày riêng thay vì dùng để kết
luận hiệu quả của bước tối ưu ngưỡng.

## Kết luận

Trước tối ưu ngưỡng, Random Forest tốt nhất về hiệu năng phân loại trên test.
Sau tối ưu, SVM-RBF tốt nhất về Accuracy và F1. Nếu ưu tiên chất lượng xác suất
và khả năng hiệu chỉnh, Logistic Regression là lựa chọn phù hợp nhất nhờ Brier
score 0.0678 và log-loss 0.1218. Kết luận mô hình tốt nhất vì thế phụ thuộc mục
tiêu sử dụng: phân loại nhãn cuối cùng hay cung cấp xác suất có độ tin cậy cao.
