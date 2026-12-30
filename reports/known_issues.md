## 4. Những gì chưa làm được hoặc cần biết khi đọc kết quả

- **Tập Test được tính lại nhiều lần trong lúc phát triển.** Ô "Đánh giá cuối trên Test" nằm cuối notebook nên mỗi lần chạy lại notebook thì Test cũng được tính lại. Không siêu tham số, đặc trưng hay ngưỡng nào được chọn theo Test. Các lần sửa đều nhằm khớp Cách 1 với Cách 2, xử lý hội tụ, hoặc áp dụng quy tắc chọn trên CV/Validation.
- **Softmax Cách 1 dừng ở giới hạn 8 000 vòng**, chưa chạm ngưỡng dừng ε = 1e-8. Accuracy vẫn lệch dưới 1 điểm % so với scikit-learn.
- **Chất lượng giảm khi sang năm mới và môn mới** (notebook `06_comparison/03_reliability`): học từ khóa 2013, chấm trên khóa 2014 thì F1 giảm khoảng 0,02 và RMSE tăng khoảng 0,9. Với môn chưa từng học, cảnh báo nguy cơ vẫn dùng được nhưng dự đoán điểm thì không tin cậy (GGG: RMSE 24,8).
- **Bỏ sót 37% số lượt rớt/bỏ học** ở ngưỡng mặc định của demo (Test). Hạ ngưỡng bắt được nhiều hơn nhưng tăng báo nhầm.
- **Lưới của Random Forest chọn đúng giá trị ở mép** (độ sâu 16) và số cây cố định ở 100, nên có thể còn dư địa nhỏ.
- **Multi-task**: lưới siêu tham số đã được nới lại vài lần trong lúc phát triển theo kết quả CV và Validation, và ô Test chạy lại cùng notebook. Mốc 30 epoch là mép lưới. Mỗi mạng chỉ huấn luyện với một seed.
- **Cách 2 của Multi-task dùng PyTorch**, cùng trọng số khởi tạo và thứ tự lô với Cách 1. Hai cách vì thế trùng nhau tới sai số làm tròn; phép đối chiếu kiểm tra tính đúng của mã tự viết, không phải độ ổn định khi đổi khởi tạo.
- **Giải thích mô hình** dùng permutation importance, không dùng SHAP.
- Các class tự xây dựng nằm trong notebook theo yêu cầu, nên phần đối chiếu hai cách chạy bằng ô kiểm thử trong notebook; pytest kiểm tra dữ liệu, tiền xử lý, demo và kết quả của các ô đó.
