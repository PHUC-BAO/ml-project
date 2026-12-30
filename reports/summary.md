# Bảng tổng hợp (sinh tự động từ notebook 06_comparison/01_comparison)

## Hồi quy

| model | impl | RMSE train | RMSE val | RMSE test | MAE train | MAE val | MAE test | R2 train | R2 val | R2 test | Huấn luyện (s) | Dự đoán (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Linear Regression | Cách 2 | 13.0874 | 12.5936 | 13.1652 | 10.0474 | 9.6605 | 10.0845 | 0.4336 | 0.4627 | 0.4214 | 0.0262 | 0.0004 |
| Ridge | Cách 2 | 13.0903 | 12.5969 | 13.1679 | 10.0524 | 9.6693 | 10.0803 | 0.4333 | 0.4624 | 0.4212 | 0.0055 | 0.0004 |
| Linear Regression | Cách 1 | 13.0882 | 12.5974 | 13.1707 | 10.0504 | 9.6678 | 10.0859 | 0.4335 | 0.4624 | 0.421 | 6.8181 | 0.0001 |
| Ridge | Cách 1 | 13.0922 | 12.6008 | 13.1723 | 10.0556 | 9.6748 | 10.0817 | 0.4332 | 0.4621 | 0.4208 | 5.9117 | 0.0001 |
| Baseline (trung bình) | - | 17.3893 | 17.1843 | 17.3084 | 13.8527 | 13.7137 | 13.7577 | 0.0 | -0.0004 | -0.0 | – | – |

## Phân loại nhị phân

| model | impl | F1_macro train | F1_macro val | F1_macro test | ROC_AUC train | ROC_AUC val | ROC_AUC test | Huấn luyện (s) | Dự đoán (s) |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | Cách 1 | 0.8869 | 0.7951 | 0.7689 | 0.9709 | 0.869 | 0.8476 | 23.4326 | 0.0828 |
| Random Forest | Cách 2 | 0.8857 | 0.7893 | 0.7658 | 0.9696 | 0.8689 | 0.8477 | 2.4517 | 0.0454 |
| Logistic Regression | Cách 1 | 0.7781 | 0.7892 | 0.7601 | 0.8578 | 0.8617 | 0.8426 | 12.2046 | 0.0002 |
| Logistic Regression | Cách 2 | 0.7779 | 0.7882 | 0.76 | 0.8578 | 0.8618 | 0.8427 | 0.1566 | 0.0005 |
| Decision Tree | Cách 1 | 0.7776 | 0.768 | 0.74 | 0.8648 | 0.8453 | 0.8196 | 0.8817 | 0.0007 |
| Decision Tree | Cách 2 | 0.7776 | 0.768 | 0.74 | 0.8648 | 0.8453 | 0.8196 | 0.1228 | 0.0009 |
| Baseline (lớp đa số) | - | 0.3766 | 0.3766 | 0.3766 | 0.5 | 0.5 | 0.5 | – | – |

## Phân loại 4 lớp

| model | impl | F1_macro train | F1_macro val | F1_macro test | Accuracy train | Accuracy val | Accuracy test | ROC_AUC train | ROC_AUC val | ROC_AUC test | Huấn luyện (s) | Dự đoán (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random Forest | Cách 1 | 0.801 | 0.503 | 0.489 | 0.8071 | 0.558 | 0.5442 | 0.9653 | 0.8033 | 0.7938 | 24.3603 | 0.102 |
| Random Forest | Cách 2 | 0.8021 | 0.5011 | 0.4955 | 0.8074 | 0.5583 | 0.55 | 0.9654 | 0.8044 | 0.7933 | 2.7764 | 0.0442 |
| Softmax Regression | Cách 2 | 0.4819 | 0.4809 | 0.4688 | 0.5067 | 0.509 | 0.4953 | 0.7969 | 0.7957 | 0.7859 | 0.9659 | 0.0008 |
| Softmax Regression | Cách 1 | 0.4823 | 0.4747 | 0.465 | 0.5071 | 0.5022 | 0.4914 | 0.7956 | 0.7937 | 0.7837 | 23.4008 | 0.001 |
| Decision Tree | Cách 1 | 0.5671 | 0.446 | 0.4578 | 0.6744 | 0.5894 | 0.594 | 0.8517 | 0.7511 | 0.7503 | 1.4002 | 0.0008 |
| Decision Tree | Cách 2 | 0.5671 | 0.446 | 0.4581 | 0.6744 | 0.5894 | 0.5942 | 0.8517 | 0.7506 | 0.7505 | 0.1927 | 0.0008 |
| Baseline (lớp đa số) | - | 0.1634 | 0.1634 | 0.1634 | 0.4854 | 0.4855 | 0.4853 | 0.5 | 0.5 | 0.5 | – | – |

## Phân cụm

| task | model | impl | n_clusters | noise_ratio | Inertia | Silhouette | Davies_Bouldin | ARI |
|---|---|---|---|---|---|---|---|---|
| clustering | K-Means | Cách 1 | 3.0 | 0.0 | 3171.2219 | 0.2979 | 1.1523 | 0.0798 |
| clustering | K-Means | Cách 2 | 3.0 | 0.0 | 3171.2219 | 0.2979 | 1.1523 | 0.0798 |
| clustering | K-Means++ | Cách 1 | 3.0 | 0.0 | 3171.2219 | 0.2979 | 1.1523 | 0.0798 |
| clustering | K-Means++ | Cách 2 | 3.0 | 0.0 | 3171.2219 | 0.2979 | 1.1523 | 0.0798 |
| clustering | Baseline (gán ngẫu nhiên) | - | 3.0 | 0.0 | 7738.0347 | -0.0073 | 140.8267 | -0.0 |

## Mô hình tốt nhất (chọn theo Validation)

| Bài toán | Mô hình | Cách | Chỉ số | Validation | Test | Baseline (Test) |
|---|---|---|---|---|---|---|
| regression | Linear Regression | Cách 2 | RMSE | 12.5936 | 13.1652 | 17.3084 |
| binary | Random Forest | Cách 1 | F1_macro | 0.7951 | 0.7689 | 0.3766 |
| multiclass | Random Forest | Cách 1 | F1_macro | 0.503 | 0.489 | 0.1634 |
| clustering | K-Means | Cách 1 | Silhouette | 0.2979 | – | -0.0073 |

## Đối chiếu Cách 1 – Cách 2

| model | criterion | value | threshold | passed |
|---|---|---|---|---|
| Decision Tree (nhị phân) | Chênh F1 macro trên Validation | 0.0 | <= 0.03 | True |
| Decision Tree (4 lớp) | Chênh F1 macro trên Validation | 0.0 | <= 0.03 | True |
| Decision Tree (nhị phân) | Chạy hai lần: số node khác nhau | 0.0 | == 0 | True |
| K-Means | Chênh inertia tốt nhất (%) | 0.0 | <= 2 | True |
| K-Means | Chênh inertia tốt nhất ở K = 8 (%) | 0.0001 | <= 2 | True |
| K-Means | Mức tăng inertia lớn nhất giữa hai vòng | 0.0 | <= 1e-6 | True |
| K-Means | Chạy hai lần: số nhãn khác nhau | 0.0 | == 0 | True |
| K-Means++ | Chênh inertia tốt nhất (%) | 0.0 | <= 2 | True |
| K-Means++ | Chênh inertia tốt nhất ở K = 8 (%) | 0.0 | <= 2 | True |
| K-Means++ | Mức tăng inertia lớn nhất giữa hai vòng | 0.0 | <= 1e-6 | True |
| K-Means++ | Chạy hai lần: số nhãn khác nhau | 0.0 | == 0 | True |
| Linear Regression | Chênh R² trên Validation | 0.0003 | <= 0.01 | True |
| Linear Regression | Gradient check | 0.0 | < 1e-5 | True |
| Linear Regression | Mức tăng loss lớn nhất giữa hai vòng | 0.0 | <= 1e-9 | True |
| Linear Regression | Chạy hai lần: chênh loss lớn nhất trên 500 vòng | 0.0 | == 0 | True |
| Logistic Regression | Chênh accuracy trên Validation (điểm %) | 0.1047 | <= 2 | True |
| Logistic Regression | Gradient check | 0.0 | < 1e-5 | True |
| Logistic Regression | Mức tăng loss lớn nhất giữa hai vòng | 0.0 | <= 1e-9 | True |
| Logistic Regression | Chạy hai lần: chênh loss lớn nhất trên 500 vòng | 0.0 | == 0 | True |
| Random Forest (nhị phân) | Chênh F1 macro trên Validation | 0.0058 | <= 0.03 | True |
| Random Forest (4 lớp) | Chênh F1 macro trên Validation | 0.0019 | <= 0.03 | True |
| Random Forest (nhị phân) | Chạy hai lần (10 cây): chênh xác suất lớn nhất | 0.0 | == 0 | True |
| Ridge | Chênh R² trên Validation | 0.0003 | <= 0.01 | True |
| Ridge | Gradient check | 0.0 | < 1e-5 | True |
| Ridge | Mức tăng loss lớn nhất giữa hai vòng | 0.0 | <= 1e-9 | True |
| Ridge | Chạy hai lần: chênh loss lớn nhất trên 500 vòng | 0.0 | == 0 | True |
| Softmax Regression | Chênh accuracy trên Validation (điểm %) | 0.6808 | <= 2 | True |
| Softmax Regression | Gradient check | 0.0 | < 1e-5 | True |
| Softmax Regression | Mức tăng loss lớn nhất giữa hai vòng | 0.0 | <= 1e-9 | True |
| Softmax Regression | Chạy hai lần: chênh loss lớn nhất trên 500 vòng | 0.0 | == 0 | True |
