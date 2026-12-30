# Multi-task (sinh tự động từ notebook 07_multitask/02_comparison)

## Nguy cơ rớt/bỏ học

| Nhóm | Mô hình | F1_macro val | F1_macro test | ROC_AUC val | ROC_AUC test |
|---|---|---|---|---|---|
| Mô hình trước | Logistic Regression | 0.7892 | 0.7601 | 0.8617 | 0.8426 |
| Mô hình trước | Random Forest | 0.7951 | 0.7689 | 0.869 | 0.8476 |
| Multi-task | Đơn nhiệm: nguy cơ | 0.7906 | 0.7701 | 0.8685 | 0.8504 |
| Multi-task | Multi-task | 0.7834 | 0.7641 | 0.87 | 0.8504 |

## Điểm các bài còn lại

| Nhóm | Mô hình | RMSE val | RMSE test | R2 val | R2 test |
|---|---|---|---|---|---|
| Mô hình trước | Linear Regression | 12.5974 | 13.1707 | 0.4624 | 0.421 |
| Multi-task | Đơn nhiệm: điểm | 11.9459 | 12.2979 | 0.5165 | 0.4952 |
| Multi-task | Multi-task | 11.9121 | 12.2269 | 0.5193 | 0.501 |

## Chênh lệch trên Test, khoảng tin cậy 95% theo sinh viên

| Chỉ số | Mô hình A | Mô hình B | A − B | Cận dưới | Cận trên | Tốt hơn rõ rệt |
|---|---|---|---|---|---|---|
| F1 macro | Multi-task | Đơn nhiệm | -0.006 | -0.0139 | 0.0019 | – |
| F1 macro | Multi-task | Random Forest | -0.0017 | -0.0108 | 0.0064 | – |
| F1 macro | Đơn nhiệm | Random Forest | 0.0043 | -0.0044 | 0.0136 | – |
| ROC-AUC | Multi-task | Đơn nhiệm | 0.0001 | -0.003 | 0.0031 | – |
| ROC-AUC | Multi-task | Random Forest | 0.0027 | -0.0023 | 0.0074 | – |
| ROC-AUC | Đơn nhiệm | Random Forest | 0.0026 | -0.0029 | 0.0077 | – |
| RMSE | Multi-task | Đơn nhiệm | -0.071 | -0.1684 | 0.0223 | – |
| RMSE | Multi-task | Linear Regression | -0.9383 | -1.1462 | -0.735 | Multi-task |
| RMSE | Đơn nhiệm | Linear Regression | -0.8672 | -1.0675 | -0.6635 | Đơn nhiệm |

## Đối chiếu Cách 1 – Cách 2 và tính đúng của thuật toán

| model | criterion | value | threshold | passed |
|---|---|---|---|---|
| Multi-task | Chênh accuracy trên Validation (điểm %) | 0.0 | <= 2 | True |
| Multi-task | Chênh R² trên Validation | 0.0 | <= 0.01 | True |
| Multi-task | Gradient check | 0.0 | < 1e-5 | True |
| Multi-task | Mất mát epoch cuối / epoch đầu | 0.7042 | < 1 | True |
| Multi-task | Gradient vào đầu điểm từ các dòng thiếu nhãn | 0.0 | == 0 | True |
| Multi-task | Chạy hai lần: chênh mất mát lớn nhất trên 3 epoch | 0.0 | == 0 | True |
