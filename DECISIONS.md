# Quyết định thiết kế và cách đọc Validation

## Tách dữ liệu

Một người có thể đăng ký nhiều môn. Dùng StratifiedGroupKFold với 20 phần theo id_student, phân tầng theo final_result, seed 42. Giữ 14 phần cho Train, 3 phần cho Validation và 3 phần cho Test. Tất cả bài nộp, điểm và lượt truy cập đầu vào phải có trước hoặc trong ngày 90. Cột ngày rút học bị loại khỏi X.

Nhãn nguy cơ bằng 1 cho Fail hoặc Withdrawn. Điểm cần dự đoán là trung bình có trọng số của bài hợp lệ đến hạn và nộp sau ngày 90, không tính bài thi và bài bảo lưu. Với khóa có tổng trọng số bằng 0, dùng trung bình đều. Không thay điểm thiếu bằng 0. Dòng thiếu vẫn giúp học đầu nguy cơ.

## Quy tắc chọn tham số

Các mô hình có giám sát thử từng cấu hình bằng 5 fold trên Train. Mỗi fold tự học bộ tiền xử lý từ phần huấn luyện của fold. Giữ những cấu hình có điểm trung bình cách điểm tốt nhất tối đa một sai số chuẩn của cấu hình tốt nhất. Trong số đó, chọn điểm Validation cao nhất. Nếu lệch dưới 0,1% tương đối, ưu tiên cấu hình đứng trước trong lưới. Quy tắc này giới hạn việc chọn một cấu hình chỉ vì nó có một lần đạt điểm cao.

| Mô hình | Điều chỉnh | Kết quả được giữ |
|---|---|---|
| Multi-task | Tăng α để tăng ảnh hưởng của lỗi điểm. Nếu Train tốt lên nhưng Validation giảm, xem mốc epoch sớm hơn hoặc tăng λ. | Hai lớp ẩn 32 và 16, α = 1, λ = 0,001, 20 epoch. |
| Decision Tree | Tăng độ sâu khi cả Train và Validation cùng tăng. Khi hai tập đi ngược chiều, xem lại độ sâu và số mẫu mỗi lá. Sau khi chọn cây, thay ngưỡng riêng. | Độ sâu 7, mỗi lá tối thiểu 50 mẫu, ngưỡng 49%. |
| K-Means | Giữ K = 3 cho ba mức của giao diện. Thử 5 seed, chọn khoảng cách bình phương trung bình nhỏ nhất trên Validation. | Khởi tạo K-Means++, seed 42. Silhouette trên Train cao nhất tại K = 2. |

Mạng được chọn theo trung bình F1 macro ở ngưỡng 50% và R² trên các dòng có điểm. Cây được chọn theo F1 macro, sau đó thử các ngưỡng từ 20% đến 54%. Nếu F1 bằng nhau, lấy mốc gần 50% nhất. Mốc 56% chỉ dùng để phân biệt cảnh báo cao trên giao diện.

## Dùng kết quả

Cây quyết định cảnh báo để có thể giải thích đường đi qua các nút. Mạng có F1 Test cao hơn cây và được hiển thị như nguồn tham khảo bổ sung. Không trộn hai xác suất. Sai số và kết quả thực tế chỉ được đưa vào phần đối chiếu. Dữ liệu Test của OULAD đã được dùng ở những phiên bản trước nên đây là đánh giá trên cùng cách chia lịch sử, chưa phải kiểm định ở một khóa học mới.
