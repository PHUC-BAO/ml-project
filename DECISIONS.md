# Nhật ký quyết định

Mỗi mục ghi: quyết định → lý do. Số liệu dẫn ở đây đều có trong output của notebook được nêu tên.

## Giai đoạn 1 – Kế hoạch

### Dữ liệu cho từng bài toán

| Bài toán | Mô hình | Dữ liệu | Biến mục tiêu |
|---|---|---|---|
| Hồi quy | Linear, Ridge, LASSO | OULAD | `score_after`: điểm trung bình có trọng số (0–100) của các bài TMA/CMA đến hạn **sau** ngày 90 |
| Phân loại nhị phân | Logistic, SVM, Gaussian NB, kNN, Decision Tree, Random Forest | OULAD | `at_risk`: 1 = Fail/Withdrawn, 0 = Pass/Distinction |
| Phân loại 4 lớp | Softmax (so với SVM, kNN, cây, rừng) | OULAD | `final_result` |
| Văn bản | Multinomial NB | SMS Spam Collection, và số lượt nhấp theo loại học liệu của OULAD | spam/ham; `at_risk` |
| Phân cụm | K-Means, K-Means++, DBSCAN | OULAD (ẩn nhãn), thêm `make_moons` cho DBSCAN | không có; `final_result` chỉ để tính ARI sau khi huấn luyện |

- **Dùng OULAD thay cho Ames / Adult / Dry Bean.** Đề bài ưu tiên dữ liệu cùng chủ đề và OULAD đủ cho cả hồi quy, phân loại lẫn phân cụm.
- **Văn bản dùng SMS Spam.** OULAD không có văn bản. Bộ UIT-VSFC (phản hồi của sinh viên) gần chủ đề hơn nhưng giấy phép trên Hugging Face ghi `unknown`, không đáp ứng yêu cầu ghi rõ giấy phép. SMS Spam có CC BY 4.0. Để vẫn gắn với chủ đề, notebook Multinomial NB áp dụng thêm cùng class lên dữ liệu đếm lượt nhấp của OULAD.

### Chỉ số

Hồi quy: MAE, RMSE, R² (chọn mô hình theo RMSE). Phân loại: accuracy, precision, recall, F1 macro, ROC-AUC (chọn theo F1 macro vì lớp lệch). Phân cụm: inertia, silhouette, Davies-Bouldin, ARI, tỉ lệ nhiễu.

### Số lượng mô hình và notebook

Mục 7 có 13 tiểu mục; 7.12 gồm hai cách khởi tạo nên bảng tổng hợp có 14 dòng thuật toán. K-Means và K-Means++ nằm chung một notebook vì bước B6 yêu cầu so sánh trực tiếp hai cách qua nhiều seed.

### Cấu trúc thư mục

Thêm ba thư mục ngoài mục 4: `app/` (demo Streamlit), `models/` (mô hình phục vụ demo), `scripts/` (tải dữ liệu, chạy toàn bộ notebook). Dữ liệu không đưa vào Git vì nhật ký VLE nặng 454 MB; `scripts/download_data.py` tải lại và kiểm mã SHA-256.
