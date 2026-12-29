# Multi-task và Multimodal (sinh tự động từ notebook 07_multitask_multimodal/03_comparison)

## Nguy cơ rớt/bỏ học

| Nhóm | Mô hình | Dữ liệu vào | F1_macro val | F1_macro test | ROC_AUC val | ROC_AUC test |
|---|---|---|---|---|---|---|
| Mô hình trước | Logistic Regression | bảng đầy đủ | 0.7892 | 0.7601 | 0.8617 | 0.8426 |
| Mô hình trước | Random Forest | bảng đầy đủ | 0.7951 | 0.7689 | 0.869 | 0.8476 |
| Multimodal | Chỉ bảng | hồ sơ + bài đánh giá | 0.7762 | 0.7482 | 0.8552 | 0.8299 |
| Multimodal | Chỉ chuỗi | chuỗi lượt nhấp | 0.6914 | 0.6708 | 0.7901 | 0.773 |
| Multimodal | Bảng + chuỗi | hai phương thức | 0.7922 | 0.7627 | 0.8742 | 0.8493 |
| Multimodal | Bảng đầy đủ | bảng đầy đủ | 0.7828 | 0.7621 | 0.8699 | 0.8507 |
| Multimodal | Bảng đầy đủ + chuỗi | hai phương thức | 0.7821 | 0.7595 | 0.871 | 0.8513 |
| Multimodal | Ghép muộn | hai phương thức | 0.7641 | 0.7372 | 0.8647 | 0.8411 |
| Multi-task | Đơn nhiệm: nguy cơ | bảng đầy đủ | 0.7906 | 0.7701 | 0.8685 | 0.8504 |
| Multi-task | Multi-task | bảng đầy đủ | 0.7834 | 0.7641 | 0.87 | 0.8504 |

## Điểm các bài còn lại

| Nhóm | Mô hình | Dữ liệu vào | RMSE val | RMSE test | R2 val | R2 test |
|---|---|---|---|---|---|---|
| Mô hình trước | Linear Regression | bảng đầy đủ | 12.5974 | 13.1707 | 0.4624 | 0.421 |
| Multimodal | Chỉ bảng | hồ sơ + bài đánh giá | 12.0432 | 12.4103 | 0.5086 | 0.4859 |
| Multimodal | Chỉ chuỗi | chuỗi lượt nhấp | 15.9169 | 16.2399 | 0.1417 | 0.1196 |
| Multimodal | Bảng + chuỗi | hai phương thức | 11.9031 | 12.2594 | 0.52 | 0.4983 |
| Multimodal | Bảng đầy đủ | bảng đầy đủ | 11.968 | 12.2474 | 0.5147 | 0.4993 |
| Multimodal | Bảng đầy đủ + chuỗi | hai phương thức | 11.9759 | 12.2061 | 0.5141 | 0.5027 |
| Multimodal | Ghép muộn | hai phương thức | 12.8884 | 13.2768 | 0.4372 | 0.4116 |
| Multi-task | Đơn nhiệm: điểm | bảng đầy đủ | 11.9459 | 12.2979 | 0.5165 | 0.4952 |
| Multi-task | Multi-task | bảng đầy đủ | 11.9121 | 12.2269 | 0.5193 | 0.501 |

## Chênh lệch trên Test, khoảng tin cậy 95% theo sinh viên

| Chỉ số | Mô hình A | Mô hình B | A − B | Cận dưới | Cận trên | Tốt hơn rõ rệt |
|---|---|---|---|---|---|---|
| F1 macro | Multi-task | Đơn nhiệm | -0.006 | -0.0139 | 0.0019 | – |
| F1 macro | Bảng + chuỗi | Chỉ bảng | 0.0144 | 0.005 | 0.0238 | Bảng + chuỗi |
| F1 macro | Bảng + chuỗi | Chỉ chuỗi | 0.0919 | 0.0764 | 0.1077 | Bảng + chuỗi |
| F1 macro | Bảng + chuỗi | Ghép muộn | 0.0254 | 0.0152 | 0.0355 | Bảng + chuỗi |
| F1 macro | Bảng đầy đủ + chuỗi | Bảng đầy đủ | -0.0025 | -0.0095 | 0.0037 | – |
| F1 macro | Multi-task | Random Forest | -0.0017 | -0.0108 | 0.0064 | – |
| F1 macro | Bảng + chuỗi | Random Forest | -0.0031 | -0.012 | 0.0061 | – |
| ROC-AUC | Multi-task | Đơn nhiệm | 0.0001 | -0.003 | 0.0031 | – |
| ROC-AUC | Bảng + chuỗi | Chỉ bảng | 0.0194 | 0.0128 | 0.0262 | Bảng + chuỗi |
| ROC-AUC | Bảng + chuỗi | Chỉ chuỗi | 0.0763 | 0.0634 | 0.0895 | Bảng + chuỗi |
| ROC-AUC | Bảng + chuỗi | Ghép muộn | 0.0082 | 0.0033 | 0.0129 | Bảng + chuỗi |
| ROC-AUC | Bảng đầy đủ + chuỗi | Bảng đầy đủ | 0.0006 | -0.0029 | 0.004 | – |
| ROC-AUC | Multi-task | Random Forest | 0.0027 | -0.0023 | 0.0074 | – |
| ROC-AUC | Bảng + chuỗi | Random Forest | 0.0015 | -0.004 | 0.007 | – |
| RMSE | Multi-task | Đơn nhiệm | -0.071 | -0.1684 | 0.0223 | – |
| RMSE | Bảng + chuỗi | Chỉ bảng | -0.1509 | -0.2707 | -0.0296 | Bảng + chuỗi |
| RMSE | Bảng + chuỗi | Chỉ chuỗi | -3.9805 | -4.3692 | -3.556 | Bảng + chuỗi |
| RMSE | Bảng + chuỗi | Ghép muộn | -1.0174 | -1.2137 | -0.7965 | Bảng + chuỗi |
| RMSE | Bảng đầy đủ + chuỗi | Bảng đầy đủ | -0.0413 | -0.1556 | 0.0755 | – |
| RMSE | Multi-task | Linear Regression | -0.9383 | -1.1462 | -0.735 | Multi-task |
| RMSE | Bảng + chuỗi | Linear Regression | -0.9058 | -1.0769 | -0.7125 | Bảng + chuỗi |

## Đối chiếu Cách 1 – Cách 2 và tính đúng của thuật toán

| model | criterion | value | threshold | passed |
|---|---|---|---|---|
| Multimodal | Chênh accuracy trên Validation (điểm %) | 0.0 | <= 2 | True |
| Multimodal | Chênh R² trên Validation | 0.0 | <= 0.01 | True |
| Multimodal | Gradient check (khối tham số tệ nhất) | 0.0 | < 1e-5 | True |
| Multimodal | Mất mát epoch cuối / epoch đầu | 0.66 | < 1 | True |
| Multimodal | Conv1D tự viết so với torch.conv1d: chênh lớn nhất | 0.0 | < 1e-12 | True |
| Multimodal | Chạy hai lần: chênh mất mát epoch đầu | 0.0 | == 0 | True |
| Multi-task | Chênh accuracy trên Validation (điểm %) | 0.0 | <= 2 | True |
| Multi-task | Chênh R² trên Validation | 0.0 | <= 0.01 | True |
| Multi-task | Gradient check | 0.0 | < 1e-5 | True |
| Multi-task | Mất mát epoch cuối / epoch đầu | 0.7042 | < 1 | True |
| Multi-task | Gradient vào đầu điểm từ các dòng thiếu nhãn | 0.0 | == 0 | True |
| Multi-task | Chạy hai lần: chênh mất mát lớn nhất trên 3 epoch | 0.0 | == 0 | True |
