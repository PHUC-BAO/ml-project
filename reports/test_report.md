# Báo cáo kiểm thử

Sinh tự động bởi `scripts/acceptance.py` ngày 2026-12-29 12:53, Python 3.12.10, Windows.

## 1. pytest

| Nhóm test | Đạt | Hỏng | Bỏ qua |
|---|---|---|---|
| `test_demo.py` | 40 | 0 | 0 |
| `test_nn.py` | 13 | 0 | 0 |
| `test_notebooks.py` | 56 | 0 | 0 |
| `test_preprocess.py` | 21 | 0 | 0 |
| `test_raw_data.py` | 14 | 0 | 0 |
| `test_tools.py` | 7 | 0 | 0 |
| **Tổng** | **151** | **0** | **0** |

## 2. Restart & Run All

- Notebook chạy sạch từ đầu: 24/24
- Thời gian: 30.7 phút
- So với lần chạy trước (14 file kết quả): 0 khác biệt
- File kết quả mới, chưa có lần chạy trước để so: multimodal, multitask

## 3. Đối chiếu Cách 1 với Cách 2 và tính đúng của thuật toán: 65/65 đạt

| Mô hình | Tiêu chí | Giá trị | Ngưỡng | Kết quả |
|---|---|---|---|---|
| DBSCAN (moons) | ARI giữa hai cách | 1 | >= 0.99 | Đạt |
| DBSCAN (OULAD) | ARI giữa hai cách | 1 | >= 0.99 | Đạt |
| DBSCAN (OULAD) | Chạy hai lần: số nhãn khác nhau | 0 | == 0 | Đạt |
| Decision Tree (nhị phân) | Chênh F1 macro trên Validation | 0 | <= 0.03 | Đạt |
| Decision Tree (4 lớp) | Chênh F1 macro trên Validation | 0 | <= 0.03 | Đạt |
| Decision Tree (nhị phân) | Chạy hai lần: số node khác nhau | 0 | == 0 | Đạt |
| Gaussian NB | Tỉ lệ dự đoán trùng nhau trên Validation | 1 | >= 0.99 | Đạt |
| Gaussian NB | Chạy hai lần: số dự đoán khác nhau | 0 | == 0 | Đạt |
| K-Means | Chênh inertia tốt nhất (%) | 2.438e-13 | <= 2 | Đạt |
| K-Means | Chênh inertia tốt nhất ở K = 8 (%) | 6.032e-05 | <= 2 | Đạt |
| K-Means | Mức tăng inertia lớn nhất giữa hai vòng | 0 | <= 1e-6 | Đạt |
| K-Means | Chạy hai lần: số nhãn khác nhau | 0 | == 0 | Đạt |
| K-Means++ | Chênh inertia tốt nhất (%) | 2.294e-13 | <= 2 | Đạt |
| K-Means++ | Chênh inertia tốt nhất ở K = 8 (%) | 2.003e-05 | <= 2 | Đạt |
| K-Means++ | Mức tăng inertia lớn nhất giữa hai vòng | 0 | <= 1e-6 | Đạt |
| K-Means++ | Chạy hai lần: số nhãn khác nhau | 0 | == 0 | Đạt |
| kNN (nhị phân) | Tỉ lệ dự đoán trùng nhau trên Validation | 1 | >= 0.99 | Đạt |
| kNN (nhị phân) | Chạy hai lần: số dự đoán khác nhau | 0 | == 0 | Đạt |
| kNN (4 lớp) | Tỉ lệ dự đoán trùng nhau trên Validation | 1 | >= 0.99 | Đạt |
| kNN (4 lớp) | Chạy hai lần: số dự đoán khác nhau | 0 | == 0 | Đạt |
| LASSO | Chênh R² trên Validation | 1.275e-06 | <= 0.01 | Đạt |
| LASSO | Đã hội tụ (1 = có) | 1 | == 1 | Đạt |
| LASSO | Mức tăng hàm mục tiêu lớn nhất | 0 | <= 1e-9 | Đạt |
| LASSO | Chạy hai lần: chênh hệ số lớn nhất | 0 | == 0 | Đạt |
| Linear Regression | Chênh R² trên Validation | 0.0003237 | <= 0.01 | Đạt |
| Linear Regression | Gradient check | 2.732e-11 | < 1e-5 | Đạt |
| Linear Regression | Mức tăng loss lớn nhất giữa hai vòng | 0 | <= 1e-9 | Đạt |
| Linear Regression | Chạy hai lần: chênh loss lớn nhất trên 500 vòng | 0 | == 0 | Đạt |
| Logistic Regression | Chênh accuracy trên Validation (điểm %) | 0.1047 | <= 2 | Đạt |
| Logistic Regression | Gradient check | 4.57e-11 | < 1e-5 | Đạt |
| Logistic Regression | Mức tăng loss lớn nhất giữa hai vòng | 0 | <= 1e-9 | Đạt |
| Logistic Regression | Chạy hai lần: chênh loss lớn nhất trên 500 vòng | 0 | == 0 | Đạt |
| Multimodal | Chênh accuracy trên Validation (điểm %) | 0 | <= 2 | Đạt |
| Multimodal | Chênh R² trên Validation | 0 | <= 0.01 | Đạt |
| Multimodal | Gradient check (khối tham số tệ nhất) | 8.568e-09 | < 1e-5 | Đạt |
| Multimodal | Mất mát epoch cuối / epoch đầu | 0.66 | < 1 | Đạt |
| Multimodal | Conv1D tự viết so với torch.conv1d: chênh lớn nhất | 0 | < 1e-12 | Đạt |
| Multimodal | Chạy hai lần: chênh mất mát epoch đầu | 0 | == 0 | Đạt |
| Multinomial NB (SMS) | Tỉ lệ dự đoán trùng nhau trên Validation | 1 | >= 0.99 | Đạt |
| Multinomial NB (OULAD) | Tỉ lệ dự đoán trùng nhau trên Validation | 1 | >= 0.99 | Đạt |
| Multinomial NB (SMS) | Chạy hai lần: chênh log θ lớn nhất | 0 | == 0 | Đạt |
| Multi-task | Chênh accuracy trên Validation (điểm %) | 0 | <= 2 | Đạt |
| Multi-task | Chênh R² trên Validation | 0 | <= 0.01 | Đạt |
| Multi-task | Gradient check | 1.995e-10 | < 1e-5 | Đạt |
| Multi-task | Mất mát epoch cuối / epoch đầu | 0.7042 | < 1 | Đạt |
| Multi-task | Gradient vào đầu điểm từ các dòng thiếu nhãn | 0 | == 0 | Đạt |
| Multi-task | Chạy hai lần: chênh mất mát lớn nhất trên 3 epoch | 0 | == 0 | Đạt |
| PCA | Chênh tỉ lệ phương sai lớn nhất so với scikit-learn | 1.18e-16 | < 1e-8 | Đạt |
| PCA | Chênh tọa độ chiếu lớn nhất (bỏ qua dấu) | 4.396e-14 | < 1e-6 | Đạt |
| PCA | Chạy hai lần: chênh lớn nhất | 0 | == 0 | Đạt |
| Random Forest (nhị phân) | Chênh F1 macro trên Validation | 0.005806 | <= 0.03 | Đạt |
| Random Forest (4 lớp) | Chênh F1 macro trên Validation | 0.001934 | <= 0.03 | Đạt |
| Random Forest (nhị phân) | Chạy hai lần (10 cây): chênh xác suất lớn nhất | 0 | == 0 | Đạt |
| Ridge | Chênh R² trên Validation | 0.0003319 | <= 0.01 | Đạt |
| Ridge | Gradient check | 3.465e-11 | < 1e-5 | Đạt |
| Ridge | Mức tăng loss lớn nhất giữa hai vòng | 0 | <= 1e-9 | Đạt |
| Ridge | Chạy hai lần: chênh loss lớn nhất trên 500 vòng | 0 | == 0 | Đạt |
| Softmax Regression | Chênh accuracy trên Validation (điểm %) | 0.6808 | <= 2 | Đạt |
| Softmax Regression | Gradient check | 1.985e-10 | < 1e-5 | Đạt |
| Softmax Regression | Mức tăng loss lớn nhất giữa hai vòng | 0 | <= 1e-9 | Đạt |
| Softmax Regression | Chạy hai lần: chênh loss lớn nhất trên 500 vòng | 0 | == 0 | Đạt |
| SVM (nhị phân) | Chênh accuracy trên Validation (điểm %) | 0.1047 | <= 2 | Đạt |
| SVM (4 lớp) | Chênh accuracy trên Validation (điểm %) | 1.283 | <= 2 | Đạt |
| SVM (nhị phân) | Xu hướng loss: TB 100 vòng cuối / 100 vòng đầu | 0.8358 | < 1 | Đạt |
| SVM (nhị phân) | Chạy hai lần: chênh hệ số lớn nhất | 0 | == 0 | Đạt |

## 4. Những gì chưa làm được hoặc cần biết khi đọc kết quả

- **Tập Test được tính lại nhiều lần trong lúc phát triển.** Ô "Đánh giá cuối trên Test" nằm cuối notebook nên mỗi lần chạy lại notebook thì Test cũng được tính lại. Không siêu tham số, đặc trưng hay ngưỡng nào được chọn theo Test. Các lần sửa đều nhằm khớp Cách 1 với Cách 2, xử lý hội tụ, hoặc áp dụng quy tắc chọn trên CV/Validation.
- **Khác biệt duy nhất giữa hai lần chạy toàn bộ** (mục 2) là số vòng lặp của K-Means++ bản scikit-learn. Nhiều seed cho cùng inertia nên việc chọn seed từng phụ thuộc sai số làm tròn; quy tắc phá hòa đã được sửa ngay trước lần chạy thứ hai. Chạy lại notebook K-Means với mã đã sửa cho kết quả trùng khớp hoàn toàn.
- **Softmax Cách 1 dừng ở giới hạn 8 000 vòng**, chưa chạm ngưỡng dừng ε = 1e-8. Accuracy vẫn lệch dưới 1 điểm % so với scikit-learn.
- **SVM Cách 1 chưa tối ưu tuyệt đối**: sub-gradient hội tụ chậm, loss cuối cao hơn nghiệm của `SVC` khoảng 1,4%. Bài 4 lớp có chênh lệch lớn nhất giữa hai cách (1,28 điểm %, ngưỡng 2) và dùng lại λ của bài nhị phân, không dò riêng.
- **SVM RBF** được dò siêu tham số trên 30% số dòng vì SVC chậm; mô hình cuối vẫn huấn luyện trên toàn bộ Train. Kernel RBF không có bản tự xây dựng (đề bài chỉ yêu cầu ở Cách 2).
- **Multinomial NB trên lượt nhấp OULAD có accuracy thấp hơn baseline** (F1 macro thì cao hơn). Nguyên nhân được kiểm chứng trong notebook: tín hiệu nằm ở số lượng lượt nhấp, không ở cơ cấu.
- **DBSCAN không tìm ra mức tương tác có ý nghĩa trên OULAD**; hai cụm lớn chỉ phản ánh việc có truy cập đúng ngày 90 hay không.
- **Chưa kiểm tra theo thời gian**: chưa huấn luyện trên khóa 2013 rồi thử trên khóa 2014.
- **Phần Multi-task và Multimodal (thư mục 07)**: lưới siêu tham số đã được nới lại vài lần trong lúc phát triển theo kết quả CV và Validation, và ô Test chạy lại cùng notebook. Mốc 30 epoch vẫn là mép lưới với nhiều mạng, nên có thể còn dư địa cải thiện nhỏ. Mỗi mạng chỉ huấn luyện với một seed.
- **"Multimodal" là bảng + chuỗi thời gian**, không có ảnh, âm thanh hay văn bản, vì OULAD không có các loại dữ liệu này.
- **Cách 2 của phần này dùng PyTorch**, cùng trọng số khởi tạo và thứ tự lô với Cách 1. Hai cách vì thế trùng nhau tới sai số làm tròn; phép đối chiếu kiểm tra tính đúng của mã tự viết, không phải độ ổn định khi đổi khởi tạo.
- **Giải thích mô hình** dùng permutation importance, không dùng SHAP.
- Các class tự xây dựng nằm trong notebook theo yêu cầu, nên phần đối chiếu hai cách chạy bằng ô kiểm thử trong notebook; pytest kiểm tra dữ liệu, tiền xử lý, demo và kết quả của các ô đó.
