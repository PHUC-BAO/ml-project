# Dự đoán kết quả học tập tại ngày 90

Dữ liệu [OULAD](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset) do Kuzilek, Hlosta và Zdrahal công bố theo CC BY 4.0. Dự án tổng hợp hoạt động trước và trong ngày 90 thành một dòng cho mỗi lượt đăng ký môn học.

## Chạy trên máy đã có dữ liệu và mô hình

Mở PowerShell trong thư mục chứa README này.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

Chọn **Sinh viên tập Test**, gõ **62155**, chọn môn AAA kỳ 2013J rồi bấm **Dự đoán**. Thử tiếp 74372 cùng môn và kỳ để xem ví dụ dự đoán sai. Kết quả thực tế chỉ hiện sau khi dự đoán. Ngưỡng của chế độ này cố định theo Validation. Để thay thông tin hoặc thử ngưỡng khác, chọn **Hồ sơ mẫu / Nhập tay**.

## Cài mới và huấn luyện lại

Dùng Python 3.12 trên Windows. Nếu đã có .venv và dữ liệu gốc, có thể bỏ qua ba lệnh đầu. Dữ liệu đã xử lý nằm trong data/processed và không được đưa lên Git. Một bản clone mới cần chạy notebook trước khi mở ứng dụng.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe scripts\run_notebooks.py
.\.venv\Scripts\python.exe -m pytest -q
```

Hoặc mở VS Code, chọn kernel .venv và bấm Run All từng notebook theo thứ tự. Chỉ mở các file pickle và joblib do bạn tạo hoặc từ nguồn tin cậy.

| Notebook | Câu hỏi cần trả lời |
|---|---|
| [01 · Khám phá](notebooks/01_eda.ipynb) | Ai còn học ở ngày 90? Vì sao có điểm trống? |
| [02 · Tiền xử lý](notebooks/02_preprocessing.ipynb) | Làm sao tách 17.826 / 3.819 / 3.820 lượt Train / Validation / Test mà không trùng người? |
| [03 · Linear Regression](notebooks/03_linear_regression.ipynb) | Thêm cột nào giúp giảm sai số điểm? |
| [04 · Decision Tree](notebooks/04_decision_tree.ipynb) | Cây sâu bao nhiêu và ngưỡng nào cho F1 macro tốt hơn? |
| [05 · K-Means](notebooks/05_kmeans.ipynb) | Cách khởi tạo nào cho khoảng cách đến tâm nhỏ hơn với K = 3? |
| [06 · Đánh giá](notebooks/06_evaluation.ipynb) | Ba mô hình hoạt động ra sao trên người chưa gặp? |

Các notebook 03–05 viết trực tiếp thuật toán NumPy. Scikit-learn chỉ dùng để chia tập theo sinh viên ở bước 02. Nếu sửa công thức dự đoán trong notebook, cập nhật hàm tương ứng trong src/learning.py để ứng dụng và notebook 06 dùng cùng công thức. Nếu chỉ thay cấu hình, chạy lại notebook mô hình rồi chạy 06 sau khi chốt cấu hình.

## Đọc kết quả

- Hồi quy dùng đầy đủ đặc trưng, giảm MAE Validation từ 11,32 xuống 9,66. Trên Test, MAE là 10,08 điểm cho 3.013 lượt có điểm hợp lệ. Dự đoán áp dụng cho bài còn lại, không phải điểm tổng kết.
- Cây sâu 7 tầng chia, ngưỡng 40%. Hạ từ 50% xuống 40% chỉ tăng F1 macro Validation khoảng 0,0006. Trên Test, accuracy đạt 76,07% và F1 macro đạt 0,7494. Cây bỏ sót 465 lượt và cảnh báo nhầm 449 lượt.
- K-Means chọn seed 42. Ba cách khởi tạo cho kết quả rất gần nhau. Test có 742 lượt tương tác thấp, 1.711 trung bình và 1.367 cao. Tên cụm dựa trên lượt nhấp, không phản ánh năng lực.

Số liệu dùng cho học tập. Khuyến nghị dựa trên quy tắc. Không dùng kết quả để tự động ra quyết định về sinh viên. Bản trước khi rút gọn nằm ở commit `7319d44`. Tệp sao lưu `archive/original.zip` chỉ lưu cục bộ.
