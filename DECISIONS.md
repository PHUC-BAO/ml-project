# Nhật ký quyết định

Mỗi mục ghi: quyết định → lý do. Số liệu dẫn ở đây đều có trong output của notebook được nêu tên.

## Giai đoạn 1 – Kế hoạch

### Dữ liệu cho từng bài toán

| Bài toán | Mô hình | Dữ liệu | Biến mục tiêu |
|---|---|---|---|
| Hồi quy | Linear, Ridge | OULAD | `score_after`: điểm trung bình có trọng số (0–100) của các bài TMA/CMA đến hạn **sau** ngày 90 |
| Phân loại nhị phân | Logistic, Decision Tree, Random Forest | OULAD | `at_risk`: 1 = Fail/Withdrawn, 0 = Pass/Distinction |
| Phân loại 4 lớp | Softmax (so với cây và rừng) | OULAD | `final_result` |
| Phân cụm | K-Means, K-Means++ | OULAD (ẩn nhãn) | không có; `final_result` chỉ để tính ARI sau khi huấn luyện |
| Hai việc cùng lúc | Multi-task (mạng nơ-ron) | OULAD | `at_risk` và `score_after` |

- **Dùng OULAD thay cho Ames / Adult / Dry Bean.** Đề bài ưu tiên dữ liệu cùng chủ đề và OULAD đủ cho cả hồi quy, phân loại lẫn phân cụm.

### Chỉ số

Hồi quy: MAE, RMSE, R² (chọn mô hình theo RMSE). Phân loại: accuracy, precision, recall, F1 macro, ROC-AUC (chọn theo F1 macro vì lớp lệch). Phân cụm: inertia, silhouette, Davies-Bouldin, ARI, tỉ lệ nhiễu.

### Số lượng mô hình và notebook

Mỗi mô hình một notebook. K-Means và K-Means++ nằm chung một notebook để so sánh trực tiếp hai cách khởi tạo qua nhiều seed. Danh sách mô hình được rút gọn ở giai đoạn 9.

### Cấu trúc thư mục

Thêm ba thư mục ngoài mục 4: `app/` (demo Streamlit), `models/` (mô hình phục vụ demo), `scripts/` (tải dữ liệu, chạy toàn bộ notebook). Dữ liệu không đưa vào Git vì nhật ký VLE nặng 454 MB; `scripts/download_data.py` tải lại và kiểm mã SHA-256.

## Giai đoạn 2–3 – Dữ liệu và EDA (notebook 01_eda)

- **Ngày cắt = 90.** Mốc sớm nhất trong 30/60/90/120 mà mọi khóa đều có ít nhất một bài đến hạn. Mọi đặc trưng chỉ dùng sự kiện đến hết ngày 90.
- **Quần thể = sinh viên còn học ở ngày 90.** Loại người đã rút trước đó (kết quả đã biết) và 93 lượt Withdrawn không rõ ngày rút.
- **`score_after`** chỉ tính bài đến hạn và nộp sau ngày 90, có trọng số; môn GGG có trọng số bằng 0 nên tính trung bình đều. Không dùng điểm thi vì chỉ CCC và DDD có ghi. Sinh viên không nộp bài nào sau ngày 90 không có giá trị này.
- **Nhật ký VLE trùng dòng được cộng dồn, không loại**, vì cùng khóa (sinh viên, học liệu, ngày) thường có nhiều dòng với số nhấp khác nhau.
- **Bài banked** (điểm chuyển từ lần học trước) tách thành `n_banked`.

## Giai đoạn 4 – Tiền xử lý (notebook 02_preprocessing)

- **Chia tập theo `id_student`.** 3 538 sinh viên có nhiều lượt đăng ký; chia theo dòng sẽ để lộ cùng một người ở cả Train và Test. Dùng `StratifiedGroupKFold` 20 phần (14/3/3) để vẫn giữ 70/15/15 và tỉ lệ lớp.
- **Outlier**: giữ mọi dòng; `log1p` cho cột không âm có độ lệch > 1, rồi cắt tại Q3 + 3·IQR của Train. Cận dưới chỉ áp cho cột có giá trị âm, vì số 0 ở cột không âm mang nghĩa thật (chưa nộp bài, không hoạt động).
- **One-hot giữ đủ các mức** (trừ biến hai mức). Phần đa cộng tuyến này vô hại với cây; với Linear dùng `lstsq` để có nghiệm chuẩn nhỏ nhất.
- **Kết hợp Validation và 5-fold CV** (mục 6–7 yêu cầu Validation, phần mở rộng yêu cầu CV): CV trên Train giữ lại các ứng viên trong 1 sai số chuẩn của ứng viên tốt nhất, sau đó Validation chọn trong nhóm này. Bộ tiền xử lý được fit lại trong từng fold.
- **Phân cụm** chỉ dùng 7 biến VLE mô tả mức tương tác chung, bỏ lượt nhấp theo từng loại học liệu để cụm không phản ánh cấu trúc riêng của môn học.

## Giai đoạn 5 – Huấn luyện (notebook 03–05)

- **Quy tắc chọn siêu tham số thống nhất** (`src/tuning.py`): 5-fold lọc ứng viên trong 1 sai số chuẩn → Validation chọn → nếu kém không quá 0,1% thì coi là hòa và lấy mô hình đơn giản hơn (chỉ khi lưới xếp theo độ phức tạp). Bước "hòa" được thêm sau lần chạy đầu của Ridge, khi quy tắc cũ chọn λ nhỏ nhất chỉ vì chênh lệch ở chữ số thập phân thứ năm.
- **Chỉ số chọn mô hình**: RMSE cho hồi quy, F1 macro cho phân loại. Ngưỡng của Logistic chọn trên Validation (bước B6); các mô hình khác dùng ngưỡng mặc định.
- **Learning rate**: Linear dùng 0,2 vì giới hạn ổn định 2/L đo được là 0,229; Logistic 0,8 và Softmax 0,4 vì Hessian của hai loss này bị chặn lần lượt bởi L/4 và L/2.
- **Random Forest khớp ba quy ước của scikit-learn 1.9**: dòng bootstrap lặp được tính bằng trọng số, cách bỏ qua đặc trưng hằng trong node, và `class_weight="balanced"` tác động vào xác suất rút bootstrap. Trước khi khớp, F1 đã đạt ngưỡng nhưng accuracy 4 lớp lệch khoảng 3–4 điểm %; sau khi khớp còn dưới 0,1 điểm %.
- **Mất cân bằng lớp**: bài nhị phân (60/40) không dùng trọng số; bài 4 lớp coi trọng số lớp là siêu tham số ở Softmax, cây và rừng.
- **K = 3 cho K-Means**: silhouette cao nhất ở K = 2, nhưng inertia giảm chậm lại sau K = 3 và ba mức có ích hơn cho việc hỗ trợ. Đây là lựa chọn nghiệp vụ.

## Giai đoạn 6 – So sánh, giải thích, demo

- **Permutation importance trên biến gốc** thay cho SHAP: không thêm thư viện, và xáo trộn trước tiền xử lý giúp gộp đúng các cột one-hot của cùng một biến.
- **Demo dùng bản scikit-learn** của mô hình nguy cơ tốt nhất theo Validation; kết quả tương đương Cách 1 nhưng phục vụ nhanh hơn. Mô hình điểm được đổi ở giai đoạn 10. Ngưỡng cảnh báo chọn theo F1 macro trên Validation, ngưỡng "cao" là mức nhỏ nhất đạt precision ≥ 85%.
- **Đề xuất hỗ trợ là quy tắc**, so sinh viên với nhóm Đạt/Xuất sắc cùng môn trong Train. Đây không phải khuyến nghị nhân quả.
- **Giao diện demo xanh biển nhạt và trắng, gọn trong một màn hình**: kết quả nằm cố định bên trái để thấy ngay thay đổi khi sửa số; đỏ chỉ dùng cho cảnh báo và luôn đi kèm biểu tượng, chữ. Dùng hai cột thay cho thanh bên của Streamlit vì trên điện thoại thanh bên bị thu gọn, làm mất phần kết quả.
- **"Nếu thay đổi"** chấm lại hồ sơ bằng chính mô hình đã huấn luyện. Mức thay đổi (thêm 8 ngày học và 60 lượt nhấp, mỗi bài 60 điểm, nâng điểm lên phân vị 25% của nhóm đạt) là giả định do người viết chọn để minh họa, không ước lượng từ dữ liệu.

## Giai đoạn 8 – Multi-task (notebook 07_multitask)

- **Multi-task gồm nguy cơ và điểm.** Không thêm bài 4 lớp vì `at_risk` suy ra trực tiếp từ `final_result`, học cả hai gần như học một nhãn hai lần.
- **Nhãn điểm thiếu dùng mặt nạ.** Khoảng 22% sinh viên ở Train không có điểm sau ngày 90. Điền giá trị giả sẽ dạy sai cho đầu điểm; bỏ hẳn các dòng này thì mất hơn nửa số sinh viên nguy cơ.
- **Cách 2 dùng PyTorch** (bản CPU) thay cho scikit-learn, vì scikit-learn không có mạng nhiều đầu ra với hai hàm mất mát khác loại và mặt nạ nhãn. Hai cách dùng chung trọng số khởi tạo và thứ tự lô nên phép đối chiếu kiểm tra trực tiếp phần lan truyền ngược tự viết.
- **Ngưỡng đối chiếu** lấy theo mức của Logistic (accuracy ≤ 2 điểm %) và Linear (R² ≤ 0,01).
- **Chọn siêu tham số**: giữ quy tắc của giai đoạn 5 (`pick`), coi số epoch là một siêu tham số thay cho dừng sớm. Mạng nhiều đầu ra chọn theo trung bình của F1 macro và R².
- **Lưới dò được sửa hai lần, chỉ dựa vào CV và Validation.** Lúc đầu mạng chưa học xong ở mốc epoch lớn nhất, nên learning rate tăng từ 0,001 lên 0,003 và lưới λ được dời lên. Ô Test của notebook cũng chạy lại theo mỗi lần sửa nhưng không được dùng để chọn.
- **Khoảng tin cậy trên Test** lấy mẫu lại theo sinh viên, vì một người có thể có nhiều lượt đăng ký.
- **Kết quả báo cáo riêng.** `load_results()` mặc định bỏ qua file kết quả của Multi-task, nên không trộn vào bảng các mô hình trước.

## Giai đoạn 9 – Rút gọn mô hình và kiểm tra độ tin cậy

Danh sách 13 mô hình ban đầu không phải yêu cầu bắt buộc của giảng viên, nên chỉ giữ những mô hình phục vụ đề tài. **Tiêu chí:** (1) trả lời được câu hỏi về kết quả học tập của sinh viên; (2) có đóng góp riêng, tức tốt nhất, dễ giải thích hoặc làm mốc so sánh; (3) khi hai mô hình cho kết quả như nhau thì giữ mô hình dễ hơn. Quyết định dựa trên 5-fold và Validation, không dựa trên Test.

| Bỏ | Lý do và bằng chứng |
|---|---|
| Multinomial NB và bộ SMS Spam | Tin nhắn rác không liên quan đề tài. Khi thử trên lượt nhấp của sinh viên, accuracy Validation 0,532, thấp hơn cả đoán lớp đa số (0,604) |
| DBSCAN | Hai cụm lớn chỉ phản ánh sinh viên có truy cập đúng ngày 90 hay không; silhouette 0,155 so với 0,298 của K-Means |
| Gaussian NB | F1 thấp nhất (0,715; kém Random Forest 0,074, khoảng 95%: 0,060–0,088). Giả định các biến độc lập không đúng vì các biến lượt nhấp tương quan mạnh |
| kNN, và notebook PCA đi kèm | F1 0,731 (kém 0,059, khoảng 95%: 0,046–0,072); mỗi lần dự đoán phải so với toàn bộ Train. PCA chỉ dùng để so kNN và K-Means trước, sau khi giảm chiều; với K-Means thì gần như không đổi |
| SVM | Khó hiểu và khó tự cài đặt nhất, huấn luyện lâu nhất ở Cách 2, nhưng không tốt hơn: F1 0,779 (RBF) và 0,774 (tuyến tính), so với 0,789 của Logistic Regression đơn giản hơn. Ở bài 4 mức, SVM tuyến tính nhỉnh hơn Softmax (0,498 so với 0,481) nhưng không hơn Random Forest (0,501) |
| LASSO | Cần thuật toán riêng (coordinate descent) nhưng RMSE 12,601, như Linear (12,594) và Ridge (12,597) |
| Multimodal | Khó hơn Multi-task (thêm chuỗi 112 ngày và tích chập), kết quả ngang nhau: F1 0,792 so với 0,783, RMSE 11,90 so với 11,91. Khi bảng đã có tổng lượt nhấp thì chuỗi không giúp thêm |

- **Giữ Decision Tree** dù kém Random Forest 0,021 F1, vì cây đọc được thành luật và là nền của Random Forest.
- **Giữ Ridge** làm phép so sánh cho đa cộng tuyến; chỉ thêm một số hạng so với Linear.
- **Giữ Multi-task** vì là mạng nhỏ, dùng chung bảng đặc trưng, trả lời đúng hai câu hỏi chính và có RMSE thấp nhất trong các mô hình được giữ.
- **Số liệu của các mô hình đã bỏ** vẫn xem lại được: bản đầy đủ ở nhánh `multitask-multimodal`; notebook so sánh đủ bảy mô hình nhị phân ở commit `86a1562`.
- **Notebook `06_comparison/03_reliability`** trả lời câu hỏi mà cách chia ngẫu nhiên không trả lời được: sang năm học mới, sang môn học mới, độ khớp của xác suất, và demo đúng đến đâu với sinh viên thật.
- **Phép thử xáo trộn nhãn lặp 20 lần.** Bản đầu chỉ lặp 5 lần và cả 5 đều trên 0,5; thử thêm 90 lần thì dao động hai phía (0,40–0,61, trung bình 0,51), nên một vài lần là không đủ để kết luận.

## Giai đoạn 10 – Cập nhật demo

- **Mô hình điểm đổi từ Linear Regression sang Multi-task.** Tiêu chí như cũ là RMSE trên Validation: 11,91 so với 12,59. Gradient Boosting mặc định đạt 11,76 nhưng chưa được tự cài đặt, dò tham số và đối chiếu như các mô hình của dự án, nên không đưa vào demo.
- **Nguy cơ vẫn dùng Random Forest**, vì F1 trên Validation cao hơn Multi-task (0,789 bản scikit-learn, 0,783 Multi-task) và xác suất đã được kiểm tra là khớp thực tế.
- **Demo chỉ mang theo trọng số**, lan truyền xuôi bằng NumPy trong `net_score`. Không cần PyTorch khi chạy; điểm trên Test trùng với mạng trong notebook 07.
- **Giới hạn đã đo của Multi-task.** Lợi thế so với Linear Regression chỉ có trong các khóa đã học. Học từ 2013 rồi chấm trên 2014 thì hai mô hình ngang nhau ở môn đã biết (RMSE 14,12 và 14,16), và Multi-task kém hơn ở môn chưa từng học (17,2 so với 15,6). Demo chỉ cho chọn 7 môn đã học nên vẫn dùng Multi-task, và ghi rõ cần huấn luyện lại cho khóa mới.
- **Phép thử "năm mới" được tách lại.** Bản đầu tính cả môn CCC, vốn chỉ mở từ 2014, nên lẫn ảnh hưởng của môn mới. Nay có thêm bảng chỉ gồm các môn đã có ở 2013.
- **Người dùng chọn được ngưỡng cảnh báo** từ 20% đến 54%, mặc định 48% (F1 cao nhất). Chọn ngưỡng nào tùy số sinh viên mà nhà trường có thể liên hệ, nên demo đưa ra cái được và cái mất thay vì chọn hộ. Mức "Cao" giữ nguyên từ 56%.
- **Số liệu của từng ngưỡng đo trên Validation**, không dùng Test. Đối chiếu sau đó với Test: tỉ lệ bắt được thấp hơn trung bình khoảng 4 điểm %, hai chỉ số kia lệch không quá khoảng 2 điểm %.

## Giai đoạn 11 – Thiết kế lại giao diện demo

- **Bố cục, màu và nút theo bản mẫu HTML của nhóm**: thanh đầu trang, thẻ dự báo cố định bên trái, năm tab dạng viên thuốc. Bản mẫu ước lượng kết quả bằng công thức JavaScript; ứng dụng chỉ lấy hình thức, mọi con số vẫn do mô hình đã huấn luyện tính.
- **Hồ sơ gồm 30 ô nhập** (6 + 5 + 8 + 11), không phải 29 như bản mẫu ghi. Hồ sơ mẫu nay chứa đủ 30 ô, nên "↺ Đặt lại" khôi phục được cả phần thông tin chung.
- **"Thử áp dụng" phải cho đúng xác suất đã mô phỏng.** Vì vậy các giá trị mô phỏng được đưa về số nguyên và giới hạn trong khoảng của ô nhập; mốc điểm cần đạt làm tròn lên. Kết quả của ba hồ sơ mẫu không đổi.
- **Phân bổ trên 100 sinh viên** suy từ ba số đo trên Validation (tỉ lệ bị cảnh báo, cảnh báo đúng, bắt được), làm tròn sao cho tổng bằng 100 và khớp với số bị cảnh báo đang hiện.
- **Việc cần cả sinh viên và giảng viên** (nộp bài còn thiếu, phụ đạo, xem lại khối lượng) hiện ở cả hai bộ lọc vai trò.
- **Phông Segoe UI của hệ thống** thay cho phông tải từ Google Fonts, để demo không cần mạng.
