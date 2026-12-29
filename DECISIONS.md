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

## Giai đoạn 2–3 – Dữ liệu và EDA (notebook 01_eda)

- **Ngày cắt = 90.** Mốc sớm nhất trong 30/60/90/120 mà mọi khóa đều có ít nhất một bài đến hạn. Mọi đặc trưng chỉ dùng sự kiện đến hết ngày 90.
- **Quần thể = sinh viên còn học ở ngày 90.** Loại người đã rút trước đó (kết quả đã biết) và 93 lượt Withdrawn không rõ ngày rút.
- **`score_after`** chỉ tính bài đến hạn và nộp sau ngày 90, có trọng số; môn GGG có trọng số bằng 0 nên tính trung bình đều. Không dùng điểm thi vì chỉ CCC và DDD có ghi. Sinh viên không nộp bài nào sau ngày 90 không có giá trị này.
- **Nhật ký VLE trùng dòng được cộng dồn, không loại**, vì cùng khóa (sinh viên, học liệu, ngày) thường có nhiều dòng với số nhấp khác nhau.
- **Bài banked** (điểm chuyển từ lần học trước) tách thành `n_banked`.
- **SMS**: loại trùng theo bản đã chuẩn hóa (gom số, bỏ dấu câu) trước khi chia tập để cùng một mẫu tin không nằm ở hai tập.

## Giai đoạn 4 – Tiền xử lý (notebook 02_preprocessing)

- **Chia tập theo `id_student`.** 3 538 sinh viên có nhiều lượt đăng ký; chia theo dòng sẽ để lộ cùng một người ở cả Train và Test. Dùng `StratifiedGroupKFold` 20 phần (14/3/3) để vẫn giữ 70/15/15 và tỉ lệ lớp.
- **Outlier**: giữ mọi dòng; `log1p` cho cột không âm có độ lệch > 1, rồi cắt tại Q3 + 3·IQR của Train. Cận dưới chỉ áp cho cột có giá trị âm, vì số 0 ở cột không âm mang nghĩa thật (chưa nộp bài, không hoạt động).
- **One-hot giữ đủ các mức** (trừ biến hai mức). Phần đa cộng tuyến này vô hại với cây và kNN; với Linear dùng `lstsq` để có nghiệm chuẩn nhỏ nhất.
- **Kết hợp Validation và 5-fold CV** (mục 6–7 yêu cầu Validation, phần mở rộng yêu cầu CV): CV trên Train giữ lại các ứng viên trong 1 sai số chuẩn của ứng viên tốt nhất, sau đó Validation chọn trong nhóm này. Bộ tiền xử lý được fit lại trong từng fold.
- **Phân cụm** chỉ dùng 7 biến VLE mô tả mức tương tác chung, bỏ lượt nhấp theo từng loại học liệu để cụm không phản ánh cấu trúc riêng của môn học.

## Giai đoạn 5 – Huấn luyện (notebook 03–05)

- **Quy tắc chọn siêu tham số thống nhất** (`src/tuning.py`): 5-fold lọc ứng viên trong 1 sai số chuẩn → Validation chọn → nếu kém không quá 0,1% thì coi là hòa và lấy mô hình đơn giản hơn (chỉ khi lưới xếp theo độ phức tạp). Bước "hòa" được thêm sau lần chạy đầu của Ridge, khi quy tắc cũ chọn λ nhỏ nhất chỉ vì chênh lệch ở chữ số thập phân thứ năm.
- **Chỉ số chọn mô hình**: RMSE cho hồi quy, F1 macro cho phân loại. Ngưỡng của Logistic chọn trên Validation (bước B6); các mô hình khác dùng ngưỡng mặc định.
- **Learning rate**: Linear dùng 0,2 vì giới hạn ổn định 2/L đo được là 0,229; Logistic 0,8 và Softmax 0,4 vì Hessian của hai loss này bị chặn lần lượt bởi L/4 và L/2.
- **LASSO cập nhật b sau mỗi tọa độ** (tương đương trừ trung bình cột). Bản đầu chỉ cập nhật b cuối mỗi vòng quét và không hội tụ sau 3 000 vòng, do các cột one-hot của môn học cộng lại bằng cột hệ số tự do.
- **SVM** dùng η giảm theo 1/√t và giữ nghiệm có loss thấp nhất, vì sub-gradient không giảm loss ở mọi bước. λ được dò bằng chính class Cách 1 do nhanh hơn `SVC`. Bài 4 lớp dùng lại λ này kèm trọng số lớp cân bằng.
- **SVM RBF** dò C và γ trên 30% số dòng, sau đó huấn luyện lại trên toàn bộ Train.
- **Random Forest khớp ba quy ước của scikit-learn 1.9**: dòng bootstrap lặp được tính bằng trọng số, cách bỏ qua đặc trưng hằng trong node, và `class_weight="balanced"` tác động vào xác suất rút bootstrap. Trước khi khớp, F1 đã đạt ngưỡng nhưng accuracy 4 lớp lệch khoảng 3–4 điểm %; sau khi khớp còn dưới 0,1 điểm %.
- **kNN phá hòa** bằng lớp có mã nhỏ hơn (nghiêng về Bỏ học/Rớt), trùng với quy tắc của scikit-learn.
- **Mất cân bằng lớp**: bài nhị phân (60/40) không dùng trọng số; bài 4 lớp coi trọng số lớp là siêu tham số ở Softmax, cây và rừng.
- **K = 3 cho K-Means**: silhouette cao nhất ở K = 2, nhưng inertia giảm chậm lại sau K = 3 và ba mức có ích hơn cho việc hỗ trợ. Đây là lựa chọn nghiệp vụ.
- **eps của DBSCAN**: lấy khuỷu k-distance, quét quanh đó và chọn giá trị gần khuỷu nhất có số cụm ổn định. Bước "ổn định" được thêm sau khi khuỷu thô tách `make_moons` thành 3 cụm; quy tắc không dùng nhãn và áp dụng giống nhau cho cả hai bộ dữ liệu.

## Giai đoạn 6 – So sánh, giải thích, demo

- **Notebook PCA đặt ở `06_comparison`** vì cần đọc tham số kNN đã chọn và mục đích là so sánh trước/sau.
- **Permutation importance trên biến gốc** thay cho SHAP: không thêm thư viện, và xáo trộn trước tiền xử lý giúp gộp đúng các cột one-hot của cùng một biến.
- **Demo dùng bản scikit-learn** của mô hình tốt nhất theo Validation; kết quả tương đương Cách 1 nhưng phục vụ nhanh hơn. Ngưỡng cảnh báo chọn theo F1 macro trên Validation, ngưỡng "cao" là mức nhỏ nhất đạt precision ≥ 85%.
- **Đề xuất hỗ trợ là quy tắc**, so sinh viên với nhóm Đạt/Xuất sắc cùng môn trong Train. Đây không phải khuyến nghị nhân quả.
- **Giao diện demo xanh biển nhạt và trắng, gọn trong một màn hình**: kết quả nằm cố định bên trái để thấy ngay thay đổi khi sửa số; đỏ chỉ dùng cho cảnh báo và luôn đi kèm biểu tượng, chữ. Dùng hai cột thay cho thanh bên của Streamlit vì trên điện thoại thanh bên bị thu gọn, làm mất phần kết quả.
- **"Nếu thay đổi"** chấm lại hồ sơ bằng chính mô hình đã huấn luyện. Mức thay đổi (thêm 8 ngày học và 60 lượt nhấp, mỗi bài 60 điểm, nâng điểm lên phân vị 25% của nhóm đạt) là giả định do người viết chọn để minh họa, không ước lượng từ dữ liệu.

## Giai đoạn 8 – Multi-task và Multimodal (notebook 02_preprocessing/03 và 07_multitask_multimodal)

Phần mở rộng được làm trên nhánh `multitask-multimodal`; nhánh `main` giữ nguyên bản trước.

- **Chỉ thêm, không đổi kết quả cũ.** `load_results()` mặc định bỏ qua hai file kết quả mới, nên bảng 13 mô hình không bị trộn. Demo vẫn dùng các mô hình cũ.
- **Multi-task gồm nguy cơ và điểm.** Không thêm bài 4 lớp vì `at_risk` suy ra trực tiếp từ `final_result`, học cả hai gần như học một nhãn hai lần.
- **Nhãn điểm thiếu dùng mặt nạ.** Khoảng 22% sinh viên ở Train không có điểm sau ngày 90. Điền giá trị giả sẽ dạy sai cho đầu điểm; bỏ hẳn các dòng này thì mất hơn nửa số sinh viên nguy cơ.
- **"Multimodal" là bảng + chuỗi thời gian.** OULAD không có ảnh, âm thanh hay văn bản. Không ghép SMS Spam vào vì tin nhắn không thuộc về các sinh viên này, ghép sẽ thành dữ liệu bịa.
- **Chuỗi dài 112 ngày (16 tuần, từ ngày −21 đến 90)** để chia hết cho tuần; giữ 99,79% lượt nhấp. Kênh là 8 nhóm học liệu đã dùng ở bảng đặc trưng.
- **Nhánh bảng của mạng "Bảng + chuỗi" bỏ các cột tổng hợp từ lượt nhấp**, để đo đúng phần đóng góp riêng của mỗi phương thức. Mạng dùng bảng đầy đủ được huấn luyện thêm để đối chiếu.
- **Cách 2 dùng PyTorch** (bản CPU) thay cho scikit-learn, vì scikit-learn không có mạng nhiều đầu ra với hai hàm mất mát khác loại, mặt nạ nhãn và tích chập. Hai cách dùng chung trọng số khởi tạo và thứ tự lô nên phép đối chiếu kiểm tra trực tiếp phần lan truyền ngược tự viết.
- **Ngưỡng đối chiếu** lấy theo mức của Logistic (accuracy ≤ 2 điểm %) và Linear (R² ≤ 0,01) vì đề bài không đặt ngưỡng cho mạng nơ-ron.
- **Chọn siêu tham số**: giữ quy tắc của giai đoạn 5 (`pick`), coi số epoch là một siêu tham số thay cho dừng sớm. Mạng nhiều đầu ra chọn theo trung bình của F1 macro và R².
- **Lưới dò được sửa hai lần, chỉ dựa vào CV và Validation.** Lúc đầu mạng chưa học xong ở mốc epoch lớn nhất, nên learning rate tăng từ 0,001 lên 0,003 (thử trên một fold của Train: chất lượng ổn định từ khoảng 20 epoch) và lưới λ được dời lên. Ô Test của notebook cũng chạy lại theo mỗi lần sửa nhưng không được dùng để chọn.
- **Mô hình đa phương thức chính là "Bảng + chuỗi"**, chọn bằng quy tắc 1 sai số chuẩn trên 5-fold: mạng dùng thêm bảng đầy đủ không tốt hơn nên lấy mạng đơn giản hơn.
- **Khoảng tin cậy trên Test** lấy mẫu lại theo sinh viên, vì một người có thể có nhiều lượt đăng ký.
- **Demo Streamlit không đổi.** Cảnh báo nguy cơ của mạng mới ngang Random Forest, còn nhánh chuỗi cần nhật ký từng ngày mà người dùng không thể nhập tay.
- **Gradient check dùng bias ngẫu nhiên.** Với bias bằng 0, các tuần không hoạt động cho giá trị trước ReLU đúng bằng 0, là điểm không có đạo hàm; sai phân trung tâm ở đó lệch dù gradient trùng với autograd của PyTorch.
