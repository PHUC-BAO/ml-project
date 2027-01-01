# Kết quả dự đoán tại ngày 90

Sau khi lọc có 25.465 lượt học. Train có 17.826 lượt, Validation có 3.819 lượt, Test có 3.820 lượt. Có 3.013 lượt Test có điểm sau ngày 90 để đánh giá hồi quy.

| Mô hình và thước đo | Train | Validation | Test |
|---|---:|---:|---:|
| Multi-task · MAE (điểm) | 8,86 | 8,83 | 8,95 |
| Multi-task · RMSE (điểm) | 12,10 | 11,97 | 12,29 |
| Multi-task · R² | 0,516 | 0,515 | 0,496 |
| Multi-task · F1 macro | 0,779 | 0,779 | 0,765 |
| Decision Tree · F1 macro | 0,781 | 0,773 | 0,745 |
| Decision Tree · ROC-AUC | 0,863 | 0,845 | 0,821 |
| K-Means · Silhouette | 0,301 | 0,299 | 0,302 |

## Cảnh báo theo cây

Cây phân loại đúng 76,36% ở ngưỡng 49%. Mạng đa nhiệm đạt 79,06% khi dùng ngưỡng 50%. Cây có F1 macro thấp hơn mạng nhưng thuận tiện để theo dõi các câu hỏi dẫn đến dự đoán.

![Ba tầng chia đầu của cây](figures/tree_plot.png)

![Ma trận nhầm lẫn và ROC trên Test](figures/test_tree.png)

## Điểm và tương tác

MAE 8,95 là trung bình độ lệch tuyệt đối trên các lượt có điểm. Một sinh viên cụ thể có thể lệch nhiều hơn mức này. Người bỏ học sớm thường không có điểm để đánh giá.

![Điểm dự đoán và sai số trên Test](figures/test_score.png)

K-Means gán 742 lượt Test vào mức thấp, 1.711 trung bình và 1.367 cao. Silhouette khoảng 0,30 cho thấy các nhóm còn chồng lấn. Hình minh họa bên dưới dùng Train để mô tả từng nhóm.

![Các cụm trên tập Train](figures/kmeans_clusters.png)

[Bảng chỉ số đầy đủ](metrics/summary.csv) · [Notebook tạo báo cáo](../notebooks/06_evaluation/01_evaluation.ipynb)
