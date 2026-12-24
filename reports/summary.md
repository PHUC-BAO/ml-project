# Bảng tổng hợp (sinh tự động từ notebook 06_comparison/02_comparison)

## Hồi quy

| model | impl | RMSE train | RMSE val | RMSE test | MAE train | MAE val | MAE test | R2 train | R2 val | R2 test | Huấn luyện (s) | Dự đoán (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Linear Regression | Cách 2 | 13.0874 | 12.5936 | 13.1652 | 10.0474 | 9.6605 | 10.0845 | 0.4336 | 0.4627 | 0.4214 | 0.0569 | 0.001 |
| Ridge | Cách 2 | 13.0903 | 12.5969 | 13.1679 | 10.0524 | 9.6693 | 10.0803 | 0.4333 | 0.4624 | 0.4212 | 0.0268 | 0.0029 |
| Linear Regression | Cách 1 | 13.0882 | 12.5974 | 13.1707 | 10.0504 | 9.6678 | 10.0859 | 0.4335 | 0.4624 | 0.421 | 15.9824 | 0.0003 |
| LASSO | Cách 2 | 13.0895 | 12.6007 | 13.1741 | 10.0514 | 9.6724 | 10.0851 | 0.4334 | 0.4621 | 0.4207 | 4.9823 | 0.0017 |
| LASSO | Cách 1 | 13.0895 | 12.6007 | 13.1742 | 10.0515 | 9.6724 | 10.0851 | 0.4334 | 0.4621 | 0.4207 | 6.2094 | 0.002 |
| Ridge | Cách 1 | 13.0922 | 12.6008 | 13.1723 | 10.0556 | 9.6748 | 10.0817 | 0.4332 | 0.4621 | 0.4208 | 15.5924 | 0.0025 |
| Baseline (trung bình) | - | 17.3893 | 17.1843 | 17.3084 | 13.8527 | 13.7137 | 13.7577 | 0.0 | -0.0004 | -0.0 | – | – |

## Phân loại nhị phân

| model | impl | F1_macro train | F1_macro val | F1_macro test | ROC_AUC train | ROC_AUC val | ROC_AUC test | Huấn luyện (s) | Dự đoán (s) |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | Cách 1 | 0.8869 | 0.7951 | 0.7689 | 0.9709 | 0.869 | 0.8476 | 43.6367 | 0.1375 |
| Random Forest | Cách 2 | 0.8857 | 0.7893 | 0.7658 | 0.9696 | 0.8689 | 0.8477 | 3.6882 | 0.0691 |
| Logistic Regression | Cách 1 | 0.7781 | 0.7892 | 0.7601 | 0.8578 | 0.8617 | 0.8426 | 26.0808 | 0.001 |
| Logistic Regression | Cách 2 | 0.7779 | 0.7882 | 0.76 | 0.8578 | 0.8618 | 0.8427 | 0.3564 | 0.0005 |
| SVM RBF | Cách 2 | 0.7935 | 0.7787 | 0.7632 | 0.8838 | 0.8666 | 0.8487 | 28.2299 | 5.2823 |
| SVM tuyến tính | Cách 2 | 0.7692 | 0.7736 | 0.756 | 0.8568 | 0.8609 | 0.8416 | 10.6044 | 0.6283 |
| SVM tuyến tính | Cách 1 | 0.7669 | 0.771 | 0.7515 | 0.8547 | 0.8579 | 0.8396 | 4.7162 | 0.0002 |
| Decision Tree | Cách 1 | 0.7776 | 0.768 | 0.74 | 0.8648 | 0.8453 | 0.8196 | 1.5161 | 0.0016 |
| Decision Tree | Cách 2 | 0.7776 | 0.768 | 0.74 | 0.8648 | 0.8453 | 0.8196 | 0.1921 | 0.0016 |
| kNN | Cách 2 | 0.7641 | 0.7308 | 0.7082 | 0.8744 | 0.8067 | 0.7897 | 0.0064 | 0.7923 |
| kNN | Cách 1 | 0.7641 | 0.7308 | 0.7082 | 0.8744 | 0.8067 | 0.7897 | 0.0034 | 13.7382 |
| Gaussian NB | Cách 2 | 0.7154 | 0.7151 | 0.7061 | 0.7941 | 0.7928 | 0.7734 | 0.0256 | 0.0058 |
| Gaussian NB | Cách 1 | 0.7154 | 0.7151 | 0.7061 | 0.7941 | 0.7928 | 0.7734 | 0.023 | 0.006 |
| Baseline (lớp đa số) | - | 0.3766 | 0.3766 | 0.3766 | 0.5 | 0.5 | 0.5 | – | – |

## Phân loại 4 lớp

| model | impl | F1_macro train | F1_macro val | F1_macro test | Accuracy train | Accuracy val | Accuracy test | ROC_AUC train | ROC_AUC val | ROC_AUC test | Huấn luyện (s) | Dự đoán (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random Forest | Cách 1 | 0.801 | 0.503 | 0.489 | 0.8071 | 0.558 | 0.5442 | 0.9653 | 0.8033 | 0.7938 | 26.585 | 0.0892 |
| Random Forest | Cách 2 | 0.8021 | 0.5011 | 0.4955 | 0.8074 | 0.5583 | 0.55 | 0.9654 | 0.8044 | 0.7933 | 2.6931 | 0.0472 |
| SVM tuyến tính | Cách 2 | 0.4985 | 0.4976 | 0.4927 | 0.575 | 0.5766 | 0.5694 | 0.7837 | 0.7827 | 0.7733 | 37.6043 | 4.2418 |
| SVM tuyến tính | Cách 1 | 0.4925 | 0.4863 | 0.482 | 0.5695 | 0.5638 | 0.561 | 0.7806 | 0.7794 | 0.7686 | 20.5988 | 0.0075 |
| Softmax Regression | Cách 2 | 0.4819 | 0.4809 | 0.4688 | 0.5067 | 0.509 | 0.4953 | 0.7969 | 0.7957 | 0.7859 | 1.71 | 0.0013 |
| Softmax Regression | Cách 1 | 0.4823 | 0.4747 | 0.465 | 0.5071 | 0.5022 | 0.4914 | 0.7956 | 0.7937 | 0.7837 | 45.8185 | 0.001 |
| Decision Tree | Cách 1 | 0.5671 | 0.446 | 0.4578 | 0.6744 | 0.5894 | 0.594 | 0.8517 | 0.7511 | 0.7503 | 2.4633 | 0.0022 |
| Decision Tree | Cách 2 | 0.5671 | 0.446 | 0.4581 | 0.6744 | 0.5894 | 0.5942 | 0.8517 | 0.7506 | 0.7505 | 0.3606 | 0.0018 |
| kNN | Cách 1 | 0.5766 | 0.3914 | 0.4039 | 0.6847 | 0.5512 | 0.5474 | 0.8868 | 0.6875 | 0.6817 | 0.0032 | 8.1279 |
| kNN | Cách 2 | 0.5766 | 0.3914 | 0.4039 | 0.6847 | 0.5512 | 0.5474 | 0.8868 | 0.6875 | 0.6817 | 0.0044 | 0.561 |
| Baseline (lớp đa số) | - | 0.1634 | 0.1634 | 0.1634 | 0.4854 | 0.4855 | 0.4853 | 0.5 | 0.5 | 0.5 | – | – |

## SMS Spam

| model | impl | F1_macro train | F1_macro val | F1_macro test | Accuracy train | Accuracy val | Accuracy test | ROC_AUC train | ROC_AUC val | ROC_AUC test | Huấn luyện (s) | Dự đoán (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Multinomial NB | Cách 1 | 0.9685 | 0.9715 | 0.9682 | 0.9868 | 0.9882 | 0.9869 | 0.9883 | 0.9821 | 0.9928 | 0.0202 | 0.0054 |
| Multinomial NB | Cách 2 | 0.9685 | 0.9715 | 0.9682 | 0.9868 | 0.9882 | 0.9869 | 0.9883 | 0.9821 | 0.9928 | 0.1366 | 0.0054 |
| Baseline (lớp đa số) | - | 0.4689 | 0.4688 | 0.4691 | 0.8828 | 0.8824 | 0.8837 | 0.5 | 0.5 | 0.5 | – | – |

## Phân cụm

| task | model | impl | n_clusters | noise_ratio | Inertia | Silhouette | Davies_Bouldin | ARI |
|---|---|---|---|---|---|---|---|---|
| clustering_moons | DBSCAN | Cách 1 | 2.0 | 0.008 | – | 0.3333 | 1.1504 | 0.9841 |
| clustering_moons | DBSCAN | Cách 2 | 2.0 | 0.008 | – | 0.3333 | 1.1504 | 0.9841 |
| clustering_moons | K-Means | Cách 2 | 2.0 | 0.0 | – | 0.4883 | 0.7834 | 0.2648 |
| clustering | DBSCAN | Cách 1 | 3.0 | 0.0146 | – | 0.1554 | 1.0207 | 0.0029 |
| clustering | DBSCAN | Cách 2 | 3.0 | 0.0146 | – | 0.1554 | 1.0207 | 0.0029 |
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
| sms | Multinomial NB | Cách 1 | F1_macro | 0.9715 | 0.9682 | 0.4691 |
| clustering | K-Means | Cách 1 | Silhouette | 0.2979 | – | -0.0073 |

## Đối chiếu Cách 1 – Cách 2

| model | criterion | value | threshold | passed |
|---|---|---|---|---|
| DBSCAN (moons) | ARI giữa hai cách | 1.0 | >= 0.99 | True |
| DBSCAN (OULAD) | ARI giữa hai cách | 1.0 | >= 0.99 | True |
| DBSCAN (OULAD) | Chạy hai lần: số nhãn khác nhau | 0.0 | == 0 | True |
| Decision Tree (nhị phân) | Chênh F1 macro trên Validation | 0.0 | <= 0.03 | True |
| Decision Tree (4 lớp) | Chênh F1 macro trên Validation | 0.0 | <= 0.03 | True |
| Decision Tree (nhị phân) | Chạy hai lần: số node khác nhau | 0.0 | == 0 | True |
| Gaussian NB | Tỉ lệ dự đoán trùng nhau trên Validation | 1.0 | >= 0.99 | True |
| Gaussian NB | Chạy hai lần: số dự đoán khác nhau | 0.0 | == 0 | True |
| K-Means | Chênh inertia tốt nhất (%) | 0.0 | <= 2 | True |
| K-Means | Chênh inertia tốt nhất ở K = 8 (%) | 0.0001 | <= 2 | True |
| K-Means | Mức tăng inertia lớn nhất giữa hai vòng | 0.0 | <= 1e-6 | True |
| K-Means | Chạy hai lần: số nhãn khác nhau | 0.0 | == 0 | True |
| K-Means++ | Chênh inertia tốt nhất (%) | 0.0 | <= 2 | True |
| K-Means++ | Chênh inertia tốt nhất ở K = 8 (%) | 0.0 | <= 2 | True |
| K-Means++ | Mức tăng inertia lớn nhất giữa hai vòng | 0.0 | <= 1e-6 | True |
| K-Means++ | Chạy hai lần: số nhãn khác nhau | 0.0 | == 0 | True |
| kNN (nhị phân) | Tỉ lệ dự đoán trùng nhau trên Validation | 1.0 | >= 0.99 | True |
| kNN (nhị phân) | Chạy hai lần: số dự đoán khác nhau | 0.0 | == 0 | True |
| kNN (4 lớp) | Tỉ lệ dự đoán trùng nhau trên Validation | 1.0 | >= 0.99 | True |
| kNN (4 lớp) | Chạy hai lần: số dự đoán khác nhau | 0.0 | == 0 | True |
| LASSO | Chênh R² trên Validation | 0.0 | <= 0.01 | True |
| LASSO | Đã hội tụ (1 = có) | 1.0 | == 1 | True |
| LASSO | Mức tăng hàm mục tiêu lớn nhất | 0.0 | <= 1e-9 | True |
| LASSO | Chạy hai lần: chênh hệ số lớn nhất | 0.0 | == 0 | True |
| Linear Regression | Chênh R² trên Validation | 0.0003 | <= 0.01 | True |
| Linear Regression | Gradient check | 0.0 | < 1e-5 | True |
| Linear Regression | Mức tăng loss lớn nhất giữa hai vòng | 0.0 | <= 1e-9 | True |
| Linear Regression | Chạy hai lần: chênh loss lớn nhất trên 500 vòng | 0.0 | == 0 | True |
| Logistic Regression | Chênh accuracy trên Validation (điểm %) | 0.1047 | <= 2 | True |
| Logistic Regression | Gradient check | 0.0 | < 1e-5 | True |
| Logistic Regression | Mức tăng loss lớn nhất giữa hai vòng | 0.0 | <= 1e-9 | True |
| Logistic Regression | Chạy hai lần: chênh loss lớn nhất trên 500 vòng | 0.0 | == 0 | True |
| Multinomial NB (SMS) | Tỉ lệ dự đoán trùng nhau trên Validation | 1.0 | >= 0.99 | True |
| Multinomial NB (OULAD) | Tỉ lệ dự đoán trùng nhau trên Validation | 1.0 | >= 0.99 | True |
| Multinomial NB (SMS) | Chạy hai lần: chênh log θ lớn nhất | 0.0 | == 0 | True |
| PCA | Chênh tỉ lệ phương sai lớn nhất so với scikit-learn | 0.0 | < 1e-8 | True |
| PCA | Chênh tọa độ chiếu lớn nhất (bỏ qua dấu) | 0.0 | < 1e-6 | True |
| PCA | Chạy hai lần: chênh lớn nhất | 0.0 | == 0 | True |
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
| SVM (nhị phân) | Chênh accuracy trên Validation (điểm %) | 0.1047 | <= 2 | True |
| SVM (4 lớp) | Chênh accuracy trên Validation (điểm %) | 1.2831 | <= 2 | True |
| SVM (nhị phân) | Xu hướng loss: TB 100 vòng cuối / 100 vòng đầu | 0.8358 | < 1 | True |
| SVM (nhị phân) | Chạy hai lần: chênh hệ số lớn nhất | 0.0 | == 0 | True |
