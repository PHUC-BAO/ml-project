# Cảnh báo sớm kết quả học tập ở ngày 90

Dự án dùng dữ liệu [OULAD](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset) của Kuzilek, Hlosta và Zdrahal (CC BY 4.0). Mỗi dòng là một lượt đăng ký học theo mã sinh viên, môn và kỳ. Chương trình dùng các thông tin đã biết đến hết ngày 90 để dự đoán và đối chiếu với kết quả sau đó.

## Thử ngay trên máy đã có dữ liệu

Từ thư mục chứa README, mở PowerShell và chạy lệnh dưới đây. Nếu đang mở bản cũ, dừng bằng Ctrl+C trước.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

Chọn **Sinh viên tập Test**, gõ **62155**, chọn **AAA · 2013J** và nhấn **Dự đoán**. Thử thêm mã **129955** cùng môn, cùng kỳ để xem một trường hợp cây bỏ sót. Chế độ này dùng nguyên dữ liệu ngày 90 và ngưỡng đã chốt. Điểm thật và kết quả cuối khóa chỉ hiển thị sau khi dự đoán.

Muốn tự nhập thông tin, chọn **Hồ sơ mẫu / Nhập tay**. Ba hồ sơ minh họa là dữ liệu giả lập. Bạn có thể thay đổi số bài đã nộp, điểm, số ngày học hoặc ngưỡng và quan sát kết quả. Thao tác này không ghi đè dữ liệu Test.

## Ba mô hình

| Mô hình | Vai trò trong demo | Chỉ số Test |
|---|---|---|
| Multi-task | Một mạng dự đoán điểm các bài còn lại và nguy cơ tham khảo | MAE 8,95 điểm, F1 macro 0,765 |
| Decision Tree | Quyết định cảnh báo rớt hoặc bỏ học ở ngưỡng 49% | Accuracy 76,36%, F1 macro 0,745 |
| K-Means | Gán một trong ba mức tương tác theo khoảng cách đến tâm | Silhouette 0,302 |

Phần cốt lõi của ba thuật toán được viết bằng NumPy trong notebook. Scikit-learn hỗ trợ chia tập và tính chỉ số. Dự án không huấn luyện phiên bản đối chứng bằng thư viện. Hai tệp trong models chứa ba mô hình. demo.joblib lưu cây, mạng và thông tin tiền xử lý, clusters.joblib lưu tâm cụm cùng thống kê nhóm.

## Sáu notebook theo thứ tự học

| Thứ tự | Nội dung thực hành |
|---|---|
| [01 · EDA](notebooks/01_eda/01_eda_oulad.ipynb) | Đọc bảy bảng, kiểm tra thiếu, trùng, ngoại lệ, chọn ngày cắt, chia theo sinh viên và khám phá phân bố trên Train. |
| [02 · Tiền xử lý](notebooks/02_preprocessing/01_preprocess_oulad.ipynb) | Học các phép biến đổi trên Train, kiểm tra rò rỉ, chuẩn bị năm fold và bảy đặc trưng tương tác. |
| [03 · Multi-task](notebooks/03_multitask/01_multitask.ipynb) | Theo dõi một lô qua mạng, kiểm tra gradient, thử λ, α và số epoch. Đọc riêng sai số điểm và F1 nguy cơ. |
| [04 · Decision Tree](notebooks/04_classification/01_decision_tree.ipynb) | Tính Gini, chia nút, vẽ cây, điều chỉnh độ sâu, kích thước lá và ngưỡng. |
| [05 · K-Means](notebooks/05_clustering/01_kmeans.ipynb) | Gán nhóm, cập nhật tâm, xử lý cụm rỗng, đọc Elbow và Silhouette, kiểm tra khởi tạo trên Validation. |
| [06 · Đánh giá](notebooks/06_evaluation/01_evaluation.ipynb) | Đóng gói demo, đánh giá trên Test, đọc ma trận nhầm lẫn và xem từng hồ sơ. |

Trong VS Code chọn kernel Python 3.12 thuộc .venv, mở từng file rồi nhấn **Run All** theo thứ tự. Khi thay cấu hình của một mô hình, chạy lại notebook đó rồi 06 để đóng gói. Nếu thay công thức suy luận, cập nhật cả src/demo.py. Khi thay đặc trưng hoặc cách chia tập, chạy lại từ đầu.

## Cài mới trên Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe scripts\run_notebooks.py
.\.venv\Scripts\python.exe -m pytest -q
```

Git không lưu các tệp dữ liệu gốc và dữ liệu đã xử lý. Khi đã có hai tệp mô hình nhưng thiếu dữ liệu, chế độ nhập tay vẫn dùng được. Để tạo danh sách Test trên máy mới, tải dữ liệu rồi chạy `scripts/run_notebooks.py 01 02` bằng Python trong .venv. Chỉ mở các tệp pickle và joblib từ nguồn tin cậy.

Xem [quy tắc chọn cấu hình](DECISIONS.md), [kết quả thực nghiệm](reports/summary.md), [bảng chỉ số](reports/metrics/summary.csv) và [từ điển dữ liệu](data/DATA_DICTIONARY.md).
