# Phân tích và dự đoán kết quả học tập của sinh viên bằng Machine Learning

Tại **ngày 90** của một khóa học từ xa (khoảng 1/3 thời lượng), dự án trả lời bốn câu hỏi về từng sinh viên còn đang học:

1. Điểm trung bình các bài còn lại sẽ khoảng bao nhiêu? (hồi quy)
2. Sinh viên có nguy cơ rớt hoặc bỏ học không? (phân loại nhị phân, và 4 mức kết quả)
3. Sinh viên thuộc nhóm tương tác nào? (phân cụm)
4. Nên hỗ trợ gì? (demo Streamlit)

Mỗi mô hình được làm hai cách: **Cách 1** tự xây dựng bằng NumPy, **Cách 2** dùng scikit-learn, rồi đối chiếu với nhau.

## Kết quả chính

Mô hình được chọn theo Validation; số dưới đây đo trên Test. Bảng đầy đủ: [reports/summary.md](reports/summary.md).

| Bài toán | Mô hình tốt nhất | Kết quả trên Test | Baseline |
|---|---|---|---|
| Điểm các bài còn lại (0–100) | Linear Regression (Cách 2) | RMSE 13,17; MAE 10,08; R² 0,42 | RMSE 17,31; R² 0,00 |
| Nguy cơ rớt/bỏ học | Random Forest (Cách 1) | F1 macro 0,769; accuracy 0,790; ROC-AUC 0,848 | F1 macro 0,377; accuracy 0,604 |
| 4 mức kết quả | Random Forest (Cách 1) | F1 macro 0,489; accuracy 0,544; ROC-AUC 0,794 | F1 macro 0,163; accuracy 0,485 |
| Tin nhắn spam | Multinomial NB (hai cách như nhau) | F1 macro 0,968; accuracy 0,987; ROC-AUC 0,993 | F1 macro 0,469; accuracy 0,884 |
| Nhóm tương tác | K-Means++ (K = 3) | Silhouette 0,298; inertia 3171 | Silhouette -0,007; inertia 7738 |

- **Hai cách khớp nhau ở cả 14 thuật toán**: 53/53 phép đối chiếu và kiểm tra thuật toán đạt.
- **Các mô hình nhị phân đứng đầu khá sát nhau.** Accuracy trên Test từ 0,774 (Logistic Regression) đến 0,790 (Random Forest). Logistic Regression kém 1,6 điểm % nhưng đơn giản và dễ giải thích.
- **Tín hiệu mạnh nhất** là tỉ lệ nộp bài, điểm các bài đầu và hoạt động trong 28 ngày gần đây. Bỏ các biến nhân khẩu học gần như không làm giảm chất lượng.
- **Ba nhóm tương tác** có tỉ lệ rớt/bỏ học lần lượt 77% (thấp), 38% (trung bình), 20% (cao), dù mô hình không nhìn thấy nhãn. Đây là các mức trên một dải liên tục, không phải nhóm tách biệt tự nhiên.

## Multi-task và Multimodal

Phần mở rộng ở `notebooks/07_multitask_multimodal`, mỗi mạng làm hai cách: tự viết bằng NumPy và dùng PyTorch. Bảng đầy đủ: [reports/extension.md](reports/extension.md).

| Mô hình | Ý tưởng | Nguy cơ (Test) | Điểm (Test) |
|---|---|---|---|
| Mô hình trước | mỗi bài toán một mô hình | Random Forest: F1 macro 0,769; ROC-AUC 0,848 | Linear Regression: RMSE 13,17; R² 0,42 |
| **Multi-task** | một mạng, hai đầu ra: nguy cơ và điểm | F1 macro 0,764; ROC-AUC 0,850 | RMSE 12,23; R² 0,50 |
| **Multimodal** | ghép bảng hồ sơ, điểm với chuỗi lượt nhấp 112 ngày | F1 macro 0,763; ROC-AUC 0,849 | RMSE 12,26; R² 0,50 |

- **Multi-task ngang hai mạng riêng** nhưng chỉ cần một mạng nhỏ.
- **Ghép hai phương thức hơn từng phương thức riêng lẻ** ở cả ba chỉ số. Nếu bảng đã có sẵn các tổng lượt nhấp thì chuỗi không giúp thêm.
- **So với mô hình trước**: nguy cơ chưa phân biệt được với Random Forest; điểm giảm RMSE khoảng 0,9, chủ yếu nhờ mạng nơ-ron học được quan hệ phi tuyến.
- "Multimodal" ở đây là **bảng + chuỗi thời gian**. OULAD không có ảnh, âm thanh hay văn bản của sinh viên.

![Chênh lệch trên Test và khoảng tin cậy 95%](reports/figures/extension_ci.png)

## Cài đặt

Cần Python 3.12. Trên Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python scripts\download_data.py
```

Bộ thư viện có PyTorch bản CPU (tải khoảng 127 MB trên Windows), chỉ dùng cho notebook 07. `download_data.py` tải khoảng 47 MB từ UCI và giải nén thành khoảng 465 MB trong `data/raw`. Trên Linux/macOS thay `.\.venv\Scripts\python` bằng `.venv/bin/python`.

## Chạy

| Mục đích | Lệnh |
|---|---|
| Chạy lại toàn bộ notebook, đúng thứ tự | `.\.venv\Scripts\python scripts\run_notebooks.py` |
| Chạy một nhóm notebook | `.\.venv\Scripts\python scripts\run_notebooks.py 03_regression` |
| Chạy test | `.\.venv\Scripts\python -m pytest -q` |
| Nghiệm thu từ đầu và ghi báo cáo kiểm thử | `.\.venv\Scripts\python scripts\acceptance.py` |
| Mở demo | `.\.venv\Scripts\python -m streamlit run app\streamlit_app.py` |

Mô hình cho demo đã có sẵn trong `models/`, nên có thể mở demo ngay sau khi cài đặt, không cần tải dữ liệu. Phông chữ Be Vietnam Pro được tải từ Google Fonts; khi không có mạng, ứng dụng dùng phông của hệ thống. Chạy toàn bộ notebook mất khoảng 30 phút trên máy phát triển khi chạy lần lượt (`NB_JOBS=1`, hợp với máy 8 GB RAM); mặc định chạy 3 notebook cùng lúc.

## Demo

![Giao diện demo](app/preview.png)

Cột trái luôn hiện xác suất nguy cơ, kết luận và điểm dự đoán; phần chi tiết chia thành bốn tab:

- **So sánh**: sinh viên khác nhóm đạt cùng môn ở đâu, thuộc nhóm tương tác nào.
- **Nên làm gì**: đề xuất hỗ trợ theo mức ưu tiên.
- **Nếu thay đổi**: mô hình chấm lại hồ sơ khi giả sử sinh viên nộp đủ bài, học lại hoặc nâng điểm. Đây là ước tính theo tương quan, không phải tác động nhân quả.
- **Thông tin sinh viên**: các ô nhập; sửa số nào kết quả đổi theo ngay. Ba hồ sơ mẫu là do người viết đặt ra, không phải sinh viên có thật.

## Thứ tự notebook

| Thư mục | Nội dung |
|---|---|
| `01_eda` | Chất lượng dữ liệu, chia tập, phân tích trên Train, bảng Phát hiện → Quyết định (OULAD và SMS) |
| `02_preprocessing` | Tiền xử lý chỉ học từ Train, 5-fold, Bag of Words; chuỗi lượt nhấp theo ngày cho phần 07 |
| `03_regression` | Linear, Ridge, LASSO |
| `04_classification` | Logistic, SVM, Gaussian NB, kNN, Decision Tree, Random Forest, Softmax, Multinomial NB |
| `05_clustering` | K-Means và K-Means++, DBSCAN |
| `06_comparison` | PCA tự xây dựng, bảng so sánh tổng hợp, giải thích mô hình và đóng gói demo |
| `07_multitask_multimodal` | Multi-task, Multimodal, so sánh với các mô hình trước |

## Dữ liệu

| Bộ | Dùng cho | Giấy phép |
|---|---|---|
| [OULAD](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset): 7 bảng, 32 593 lượt đăng ký, 10,7 triệu dòng nhật ký | Hồi quy, phân loại, phân cụm | CC BY 4.0 |
| [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection): 5 574 tin nhắn | Multinomial NB | CC BY 4.0 |

Ý nghĩa từng cột: [data/DATA_DICTIONARY.md](data/DATA_DICTIONARY.md). Vì sao không dùng Ames, Adult, Dry Bean: [DECISIONS.md](DECISIONS.md).

**Biến mục tiêu.** `score_after`: điểm trung bình có trọng số của các bài đến hạn sau ngày 90. `at_risk`: 1 nếu Fail hoặc Withdrawn. `final_result`: Withdrawn, Fail, Pass, Distinction.

## Chống rò rỉ dữ liệu

- Đặc trưng chỉ dùng sự kiện đến hết ngày 90; `date_unregistration` bị loại vì làm lộ kết quả.
- Chia 70/15/15 **theo sinh viên**: 3 538 người học nhiều môn không bao giờ nằm ở hai tập.
- Median, mode, ngưỡng outlier, danh mục, min, max, từ điển chỉ học từ Train; trong 5-fold thì học lại ở từng fold.
- Tập Test chỉ được nạp ở phần cuối mỗi notebook; `tests/test_notebooks.py` kiểm tra điều này.

## Hạn chế cần nhớ khi dùng

- Chỉ áp dụng cho sinh viên còn học ở ngày 90.
- Điểm dự đoán là "nếu sinh viên tiếp tục nộp bài"; với sinh viên nguy cơ cao, hãy ưu tiên cảnh báo hơn con số điểm.
- Kết quả là tương quan, không phải nhân quả, và đến từ 7 môn của một trường ở Anh năm 2013–2014.
- Báo nhầm cao hơn ở sinh viên có khai báo khuyết tật và ở vùng khó khăn nhất. Chỉ nên dùng cảnh báo để mời hỗ trợ.

Chi tiết những gì chưa đạt hoặc chưa làm: [reports/test_report.md](reports/test_report.md).

## Cấu trúc

```text
ml-project/
├── README.md, DECISIONS.md, requirements.txt
├── data/        raw/ (không sửa, không đưa vào Git), processed/, DATA_DICTIONARY.md
├── notebooks/   01_eda … 07_multitask_multimodal (giữ nguyên output)
├── src/         đọc dữ liệu, tiền xử lý, chỉ số, chọn siêu tham số, công cụ mạng nơ-ron, biểu đồ, logic và phần nhìn của demo
├── tests/       dữ liệu thô, tiền xử lý, notebook, mạng nơ-ron, demo
├── reports/     figures/, metrics/, summary.md, extension.md, test_report.md
├── app/         demo Streamlit và cấu hình giao diện (.streamlit/)
├── models/      mô hình cho demo
└── scripts/     tải dữ liệu, chạy notebook, nghiệm thu
```
