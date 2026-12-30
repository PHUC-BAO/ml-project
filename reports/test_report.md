# Báo cáo kiểm thử

Sinh tự động bởi `scripts/acceptance.py` ngày 2026-12-31 00:26, Python 3.12.10, Windows.

## 1. pytest

| Nhóm test | Đạt | Hỏng | Bỏ qua |
|---|---|---|---|
| `test_demo.py` | 45 | 0 | 0 |
| `test_nn.py` | 10 | 0 | 0 |
| `test_notebooks.py` | 32 | 0 | 0 |
| `test_preprocess.py` | 19 | 0 | 0 |
| `test_raw_data.py` | 12 | 0 | 0 |
| `test_tools.py` | 7 | 0 | 0 |
| **Tổng** | **125** | **0** | **0** |

## 2. Restart & Run All

- Notebook chạy sạch từ đầu: 14/14
- Thời gian: 8.9 phút
- So với lần chạy trước (9 file kết quả): 0 khác biệt

## 3. Đối chiếu Cách 1 với Cách 2 và tính đúng của thuật toán: 43/43 đạt

| Mô hình | Tiêu chí | Giá trị | Ngưỡng | Kết quả |
|---|---|---|---|---|
| Decision Tree (nhị phân) | Chênh F1 macro trên Validation | 0 | <= 0.03 | Đạt |
| Decision Tree (4 lớp) | Chênh F1 macro trên Validation | 0 | <= 0.03 | Đạt |
| Decision Tree (nhị phân) | Chạy hai lần: số node khác nhau | 0 | == 0 | Đạt |
| K-Means | Chênh inertia tốt nhất (%) | 2.294e-13 | <= 2 | Đạt |
| K-Means | Chênh inertia tốt nhất ở K = 8 (%) | 6.032e-05 | <= 2 | Đạt |
| K-Means | Mức tăng inertia lớn nhất giữa hai vòng | 0 | <= 1e-6 | Đạt |
| K-Means | Chạy hai lần: số nhãn khác nhau | 0 | == 0 | Đạt |
| K-Means++ | Chênh inertia tốt nhất (%) | 2.294e-13 | <= 2 | Đạt |
| K-Means++ | Chênh inertia tốt nhất ở K = 8 (%) | 2.003e-05 | <= 2 | Đạt |
| K-Means++ | Mức tăng inertia lớn nhất giữa hai vòng | 0 | <= 1e-6 | Đạt |
| K-Means++ | Chạy hai lần: số nhãn khác nhau | 0 | == 0 | Đạt |
| Linear Regression | Chênh R² trên Validation | 0.0003237 | <= 0.01 | Đạt |
| Linear Regression | Gradient check | 2.732e-11 | < 1e-5 | Đạt |
| Linear Regression | Mức tăng loss lớn nhất giữa hai vòng | 0 | <= 1e-9 | Đạt |
| Linear Regression | Chạy hai lần: chênh loss lớn nhất trên 500 vòng | 0 | == 0 | Đạt |
| Logistic Regression | Chênh accuracy trên Validation (điểm %) | 0.1047 | <= 2 | Đạt |
| Logistic Regression | Gradient check | 4.57e-11 | < 1e-5 | Đạt |
| Logistic Regression | Mức tăng loss lớn nhất giữa hai vòng | 0 | <= 1e-9 | Đạt |
| Logistic Regression | Chạy hai lần: chênh loss lớn nhất trên 500 vòng | 0 | == 0 | Đạt |
| Multi-task | Chênh accuracy trên Validation (điểm %) | 0 | <= 2 | Đạt |
| Multi-task | Chênh R² trên Validation | 0 | <= 0.01 | Đạt |
| Multi-task | Gradient check | 1.995e-10 | < 1e-5 | Đạt |
| Multi-task | Mất mát epoch cuối / epoch đầu | 0.7042 | < 1 | Đạt |
| Multi-task | Gradient vào đầu điểm từ các dòng thiếu nhãn | 0 | == 0 | Đạt |
| Multi-task | Chạy hai lần: chênh mất mát lớn nhất trên 3 epoch | 0 | == 0 | Đạt |
| Random Forest (nhị phân) | Chênh F1 macro trên Validation | 0.005806 | <= 0.03 | Đạt |
| Random Forest (4 lớp) | Chênh F1 macro trên Validation | 0.001934 | <= 0.03 | Đạt |
| Random Forest (nhị phân) | Chạy hai lần (10 cây): chênh xác suất lớn nhất | 0 | == 0 | Đạt |
| Rò rỉ | Số sinh viên nằm ở hai tập | 0 | == 0 | Đạt |
| Rò rỉ | Lệch khỏi 0,5 của ROC-AUC khi xáo trộn nhãn | 0.0109 | <= 0.05 | Đạt |
| Rò rỉ | Lệch khỏi 0,5 của ROC-AUC khi đoán Train hay Test | 0.007392 | <= 0.05 | Đạt |
| Rò rỉ | ROC-AUC lớn nhất của một biến riêng lẻ | 0.7398 | < 0.95 | Đạt |
| Độ tin cậy | Cận dưới 95% của mức F1 mà Random Forest hơn baseline (Test) | 0.3746 | > 0 | Đạt |
| Demo | Chênh điểm lớn nhất giữa demo và mạng trong notebook 07 (Test) | 0 | <= 1e-9 | Đạt |
| Demo | Chênh lớn nhất giữa giao diện và mô hình trên 200 sinh viên Test | 1.421e-14 | <= 1e-9 | Đạt |
| Ridge | Chênh R² trên Validation | 0.0003319 | <= 0.01 | Đạt |
| Ridge | Gradient check | 3.465e-11 | < 1e-5 | Đạt |
| Ridge | Mức tăng loss lớn nhất giữa hai vòng | 0 | <= 1e-9 | Đạt |
| Ridge | Chạy hai lần: chênh loss lớn nhất trên 500 vòng | 0 | == 0 | Đạt |
| Softmax Regression | Chênh accuracy trên Validation (điểm %) | 0.6808 | <= 2 | Đạt |
| Softmax Regression | Gradient check | 1.985e-10 | < 1e-5 | Đạt |
| Softmax Regression | Mức tăng loss lớn nhất giữa hai vòng | 0 | <= 1e-9 | Đạt |
| Softmax Regression | Chạy hai lần: chênh loss lớn nhất trên 500 vòng | 0 | == 0 | Đạt |

## 4. Những gì chưa làm được hoặc cần biết khi đọc kết quả

- **Tập Test được tính lại nhiều lần trong lúc phát triển.** Ô "Đánh giá cuối trên Test" nằm cuối notebook nên mỗi lần chạy lại notebook thì Test cũng được tính lại. Không siêu tham số, đặc trưng hay ngưỡng nào được chọn theo Test. Các lần sửa đều nhằm khớp Cách 1 với Cách 2, xử lý hội tụ, hoặc áp dụng quy tắc chọn trên CV/Validation.
- **Softmax Cách 1 dừng ở giới hạn 8 000 vòng**, chưa chạm ngưỡng dừng ε = 1e-8. Accuracy vẫn lệch dưới 1 điểm % so với scikit-learn.
- **Chất lượng giảm khi sang năm mới và môn mới** (notebook `06_comparison/03_reliability`). Học từ khóa 2013, chấm trên khóa 2014, với môn đã biết: F1 giảm khoảng 0,015; RMSE của Multi-task tăng khoảng 1,9 và chỉ còn ngang Linear Regression (đều khoảng 14,1). Với môn chưa từng học, cảnh báo nguy cơ vẫn dùng được nhưng dự đoán điểm thì không: RMSE của Multi-task tăng từ 11,8 lên 17,2.
- **Bỏ sót 37% số lượt rớt/bỏ học** ở ngưỡng mặc định của demo (Test). Người dùng hạ được ngưỡng để bắt nhiều hơn, nhưng báo nhầm tăng theo. Tỉ lệ "bắt được" hiển thị trong demo đo trên Validation; trên Test thấp hơn trung bình khoảng 4 điểm %.
- **Lưới của Random Forest chọn đúng giá trị ở mép** (độ sâu 16) và số cây cố định ở 100, nên có thể còn dư địa nhỏ.
- **Multi-task**: lưới siêu tham số đã được nới lại vài lần trong lúc phát triển theo kết quả CV và Validation, và ô Test chạy lại cùng notebook. Mốc 30 epoch là mép lưới. Mỗi mạng chỉ huấn luyện với một seed.
- **Cách 2 của Multi-task dùng PyTorch**, cùng trọng số khởi tạo và thứ tự lô với Cách 1. Hai cách vì thế trùng nhau tới sai số làm tròn; phép đối chiếu kiểm tra tính đúng của mã tự viết, không phải độ ổn định khi đổi khởi tạo.
- **Giải thích mô hình** dùng permutation importance, không dùng SHAP.
- Các class tự xây dựng nằm trong notebook theo yêu cầu, nên phần đối chiếu hai cách chạy bằng ô kiểm thử trong notebook; pytest kiểm tra dữ liệu, tiền xử lý, demo và kết quả của các ô đó.
