# Phân tích và dự đoán kết quả học tập của sinh viên bằng Machine Learning

Tại **ngày 90** của một khóa học từ xa (khoảng 1/3 thời lượng), dự án trả lời bốn câu hỏi về từng sinh viên còn đang học:

1. Điểm trung bình các bài còn lại sẽ khoảng bao nhiêu? (hồi quy)
2. Sinh viên có nguy cơ rớt hoặc bỏ học không? (phân loại nhị phân, và 4 mức kết quả)
3. Sinh viên thuộc nhóm tương tác nào? (phân cụm)
4. Nên hỗ trợ gì? (demo Streamlit)

Mỗi mô hình được làm hai cách: **Cách 1** tự xây dựng bằng NumPy, **Cách 2** dùng thư viện (scikit-learn, riêng Multi-task dùng PyTorch), rồi đối chiếu với nhau.

Bài đánh giá toàn dự án theo từng mục (tiền xử lý, mô hình, thực nghiệm, demo, phân tích): [reports/danh_gia.md](reports/danh_gia.md).

## Kết quả chính

Mô hình được chọn theo Validation; số dưới đây đo trên Test. Bảng đầy đủ: [reports/summary.md](reports/summary.md).

| Bài toán | Mô hình được chọn | Kết quả trên Test | Baseline |
|---|---|---|---|
| Điểm các bài còn lại (0–100) | Multi-task | RMSE 12,23; MAE 8,92; R² 0,50 | RMSE 17,31; R² 0,00 |
| Điểm, mô hình đơn giản để so sánh | Linear Regression (Cách 2) | RMSE 13,17; MAE 10,08; R² 0,42 | như trên |
| Nguy cơ rớt/bỏ học | Random Forest (Cách 1) | F1 macro 0,769; accuracy 0,790; ROC-AUC 0,848 | F1 macro 0,377; accuracy 0,604 |
| 4 mức kết quả | Random Forest (Cách 1) | F1 macro 0,489; accuracy 0,544; ROC-AUC 0,794 | F1 macro 0,163; accuracy 0,485 |
| Nhóm tương tác | K-Means++ (K = 3) | Silhouette 0,298; inertia 3171 | Silhouette -0,007; inertia 7738 |

- **Hai cách khớp nhau ở mọi thuật toán**; mọi phép đối chiếu đều đạt ([báo cáo kiểm thử](reports/test_report.md)).
- **Random Forest và Logistic Regression gần ngang nhau.** Qua năm cách chia dữ liệu, F1 trung bình đều là 0,78. Logistic Regression đơn giản và dễ giải thích hơn.
- **Tín hiệu mạnh nhất** là tỉ lệ nộp bài, điểm các bài đầu và hoạt động trong 28 ngày gần đây. Bỏ các biến nhân khẩu học gần như không làm giảm chất lượng.
- **Ba nhóm tương tác** có tỉ lệ rớt/bỏ học lần lượt 77% (thấp), 38% (trung bình), 20% (cao), dù mô hình không nhìn thấy nhãn. Đây là các mức trên một dải liên tục, không phải nhóm tách biệt tự nhiên.

## Multi-task

Một mạng nơ-ron nhỏ có hai đầu ra, trả lời cùng lúc hai câu hỏi: nguy cơ và điểm. Bảng đầy đủ: [reports/multitask.md](reports/multitask.md).

| Mô hình | Nguy cơ (Test) | Điểm (Test) |
|---|---|---|
| Mỗi bài toán một mô hình | Random Forest: F1 macro 0,769; ROC-AUC 0,848 | Linear Regression: RMSE 13,17; R² 0,42 |
| **Multi-task** | F1 macro 0,764; ROC-AUC 0,850 | RMSE 12,23; R² 0,50 |

- **Ngang hai mạng riêng** nhưng chỉ cần một mạng.
- **So với mô hình trước**: nguy cơ chưa phân biệt được với Random Forest; điểm giảm RMSE khoảng 0,9, chủ yếu nhờ mạng nơ-ron học được quan hệ phi tuyến.

![Chênh lệch trên Test và khoảng tin cậy 95%](reports/figures/multitask_ci.png)

## Độ tin cậy

Đo ở `notebooks/06_comparison/03_reliability.ipynb`:

- **Không thấy rò rỉ dữ liệu**: không sinh viên nào nằm ở hai tập, học trên nhãn xáo trộn thì mô hình về mức đoán mò.
- **Xác suất trong demo khớp thực tế**: lệch trung bình khoảng 1 điểm %.
- **Sang năm học mới** (môn đã biết): F1 giảm khoảng 0,015; RMSE điểm của Multi-task tăng khoảng 1,9 và chỉ còn ngang Linear Regression. Cần huấn luyện lại sau mỗi khóa.
- **Sang môn chưa từng học**: cảnh báo nguy cơ vẫn dùng được, dự đoán điểm thì không tin cậy.
- **Bỏ sót 37% số lượt rớt/bỏ học** ở ngưỡng mặc định (đổi được trong demo); đến ngày 90 nhóm này trông gần giống nhóm đạt.

## Cài đặt

Cần Python 3.12. Trên Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python scripts\download_data.py
```

Bộ thư viện có PyTorch bản CPU (tải khoảng 127 MB trên Windows), chỉ dùng cho Multi-task. `download_data.py` tải khoảng 47 MB từ UCI và giải nén thành khoảng 465 MB trong `data/raw`. Trên Linux/macOS thay `.\.venv\Scripts\python` bằng `.venv/bin/python`.

## Chạy

| Mục đích | Lệnh |
|---|---|
| Chạy lại toàn bộ notebook, đúng thứ tự | `.\.venv\Scripts\python scripts\run_notebooks.py` |
| Chạy một nhóm notebook | `.\.venv\Scripts\python scripts\run_notebooks.py 03_regression` |
| Chạy test | `.\.venv\Scripts\python -m pytest -q` |
| Nghiệm thu từ đầu và ghi báo cáo kiểm thử | `.\.venv\Scripts\python scripts\acceptance.py` |
| Mở demo | `.\.venv\Scripts\python -m streamlit run app\streamlit_app.py` |

Mô hình cho demo đã có sẵn trong `models/`, nên có thể mở demo ngay sau khi cài đặt, không cần tải dữ liệu. Giao diện dùng phông có sẵn của hệ thống nên mở được cả khi không có mạng. Chạy toàn bộ notebook mất khoảng 30 phút trên máy phát triển khi chạy lần lượt (`NB_JOBS=1`, hợp với máy 8 GB RAM); mặc định chạy 3 notebook cùng lúc.

## Demo

![Giao diện demo](app/preview.png)

Thanh đầu trang cho biết môn, kỳ khai giảng, ngưỡng đang dùng, và có ba hồ sơ mẫu cùng nút "↺ Đặt lại". Ba hồ sơ này do người viết đặt ra, không phải sinh viên có thật. Cột trái luôn hiện xác suất nguy cơ, lời khuyên, điểm dự đoán và nhóm tương tác; phần chi tiết chia thành năm tab:

- **Đối chiếu**: sinh viên khác nhóm đạt cùng môn ở đâu, thuộc nhóm tương tác nào.
- **Khuyến nghị**: việc cần làm theo mức ưu tiên; lọc theo người thực hiện, tick vào kế hoạch, sao chép phiếu tư vấn để gửi email hoặc tin nhắn.
- **Mô phỏng thay đổi**: mô hình chấm lại hồ sơ khi giả sử sinh viên nộp đủ bài, học lại hoặc nâng điểm; nút "Thử áp dụng" đưa kịch bản vào hồ sơ. Đây là ước tính theo tương quan, không phải tác động nhân quả.
- **Hồ sơ sinh viên**: 30 ô nhập chia thành bốn thẻ; sửa số nào kết quả đổi theo ngay.
- **Ngưỡng cảnh báo**: chọn cảnh báo từ xác suất bao nhiêu (20–54%); hiện ngay số sinh viên phải liên hệ, tỉ lệ cảnh báo đúng, tỉ lệ bắt được và phân bổ trên 100 sinh viên.

Nguy cơ do Random Forest dự đoán, điểm do Multi-task dự đoán. Demo chỉ dùng trọng số đã học nên không cần PyTorch khi chạy.

## Thứ tự notebook

| Thư mục | Nội dung |
|---|---|
| `01_eda` | Chất lượng dữ liệu, chia tập, phân tích trên Train, bảng Phát hiện → Quyết định |
| `02_preprocessing` | Tiền xử lý chỉ học từ Train, chuẩn bị 5-fold |
| `03_regression` | Linear, Ridge |
| `04_classification` | Logistic, Decision Tree, Random Forest, Softmax |
| `05_clustering` | K-Means và K-Means++ |
| `06_comparison` | Bảng so sánh tổng hợp, giải thích mô hình và đóng gói demo, độ tin cậy |
| `07_multitask` | Multi-task, so sánh với các mô hình trước |

## Dữ liệu

| Bộ | Dùng cho | Giấy phép |
|---|---|---|
| [OULAD](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset): 7 bảng, 32 593 lượt đăng ký, 10,7 triệu dòng nhật ký | Hồi quy, phân loại, phân cụm | CC BY 4.0 |

Ý nghĩa từng cột: [data/DATA_DICTIONARY.md](data/DATA_DICTIONARY.md). Vì sao chọn bộ này và vì sao bỏ bớt mô hình: [DECISIONS.md](DECISIONS.md).

**Biến mục tiêu.** `score_after`: điểm trung bình có trọng số của các bài đến hạn sau ngày 90. `at_risk`: 1 nếu Fail hoặc Withdrawn. `final_result`: Withdrawn, Fail, Pass, Distinction.

## Chống rò rỉ dữ liệu

- Đặc trưng chỉ dùng sự kiện đến hết ngày 90; `date_unregistration` bị loại vì làm lộ kết quả.
- Chia 70/15/15 **theo sinh viên**: 3 538 người học nhiều môn không bao giờ nằm ở hai tập.
- Median, mode, ngưỡng outlier, danh mục, min, max chỉ học từ Train; trong 5-fold thì học lại ở từng fold.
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
├── notebooks/   01_eda … 07_multitask (giữ nguyên output)
├── src/         đọc dữ liệu, tiền xử lý, chỉ số, chọn siêu tham số, công cụ mạng nơ-ron, biểu đồ, logic và phần nhìn của demo
├── tests/       dữ liệu thô, tiền xử lý, notebook, mạng nơ-ron, demo
├── reports/     figures/, metrics/, danh_gia.md, summary.md, multitask.md, test_report.md
├── app/         demo Streamlit và cấu hình giao diện (.streamlit/)
├── models/      mô hình cho demo
└── scripts/     tải dữ liệu, chạy notebook, nghiệm thu
```
