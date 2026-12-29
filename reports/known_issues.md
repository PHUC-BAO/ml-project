## 4. Những gì chưa làm được hoặc cần biết khi đọc kết quả

- **Tập Test được tính lại nhiều lần trong lúc phát triển.** Ô "Đánh giá cuối trên Test" nằm cuối notebook nên mỗi lần chạy lại notebook thì Test cũng được tính lại. Không siêu tham số, đặc trưng hay ngưỡng nào được chọn theo Test. Các lần sửa đều nhằm khớp Cách 1 với Cách 2, xử lý hội tụ, hoặc áp dụng quy tắc chọn trên CV/Validation.
- **Khác biệt duy nhất giữa hai lần chạy toàn bộ** (mục 2) là số vòng lặp của K-Means++ bản scikit-learn. Nhiều seed cho cùng inertia nên việc chọn seed từng phụ thuộc sai số làm tròn; quy tắc phá hòa đã được sửa ngay trước lần chạy thứ hai. Chạy lại notebook K-Means với mã đã sửa cho kết quả trùng khớp hoàn toàn.
- **Softmax Cách 1 dừng ở giới hạn 8 000 vòng**, chưa chạm ngưỡng dừng ε = 1e-8. Accuracy vẫn lệch dưới 1 điểm % so với scikit-learn.
- **SVM Cách 1 chưa tối ưu tuyệt đối**: sub-gradient hội tụ chậm, loss cuối cao hơn nghiệm của `SVC` khoảng 1,4%. Bài 4 lớp có chênh lệch lớn nhất giữa hai cách (1,28 điểm %, ngưỡng 2) và dùng lại λ của bài nhị phân, không dò riêng.
- **SVM RBF** được dò siêu tham số trên 30% số dòng vì SVC chậm; mô hình cuối vẫn huấn luyện trên toàn bộ Train. Kernel RBF không có bản tự xây dựng (đề bài chỉ yêu cầu ở Cách 2).
- **Multinomial NB trên lượt nhấp OULAD có accuracy thấp hơn baseline** (F1 macro thì cao hơn). Nguyên nhân được kiểm chứng trong notebook: tín hiệu nằm ở số lượng lượt nhấp, không ở cơ cấu.
- **DBSCAN không tìm ra mức tương tác có ý nghĩa trên OULAD**; hai cụm lớn chỉ phản ánh việc có truy cập đúng ngày 90 hay không.
- **Chưa kiểm tra theo thời gian**: chưa huấn luyện trên khóa 2013 rồi thử trên khóa 2014.
- **Phần Multi-task và Multimodal (thư mục 07)**: lưới siêu tham số đã được nới lại vài lần trong lúc phát triển theo kết quả CV và Validation, và ô Test chạy lại cùng notebook. Mốc 30 epoch vẫn là mép lưới với nhiều mạng, nên có thể còn dư địa cải thiện nhỏ. Mỗi mạng chỉ huấn luyện với một seed.
- **"Multimodal" là bảng + chuỗi thời gian**, không có ảnh, âm thanh hay văn bản, vì OULAD không có các loại dữ liệu này.
- **Cách 2 của phần này dùng PyTorch**, cùng trọng số khởi tạo và thứ tự lô với Cách 1. Hai cách vì thế trùng nhau tới sai số làm tròn; phép đối chiếu kiểm tra tính đúng của mã tự viết, không phải độ ổn định khi đổi khởi tạo.
- **Giải thích mô hình** dùng permutation importance, không dùng SHAP.
- Các class tự xây dựng nằm trong notebook theo yêu cầu, nên phần đối chiếu hai cách chạy bằng ô kiểm thử trong notebook; pytest kiểm tra dữ liệu, tiền xử lý, demo và kết quả của các ô đó.
