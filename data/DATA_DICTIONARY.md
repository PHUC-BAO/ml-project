# Từ điển dữ liệu

## Open University Learning Analytics Dataset

- Nguồn: https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset
- Giấy phép: CC BY 4.0
- Trích dẫn: Kuzilek J., Hlosta M., Zdrahal Z. (2017). Open University Learning Analytics dataset. Scientific Data 4:170171.

### courses (22 dòng × 3 cột)

| Cột | Ý nghĩa |
|---|---|
| `code_module` | Mã môn học (AAA–GGG) |
| `code_presentation` | Lần mở môn: năm + B (khai giảng tháng 2) hoặc J (tháng 10) |
| `module_presentation_length` | Độ dài khóa học (ngày) |

### assessments (206 dòng × 6 cột)

| Cột | Ý nghĩa |
|---|---|
| `code_module` | Mã môn học (AAA–GGG) |
| `code_presentation` | Lần mở môn: năm + B (khai giảng tháng 2) hoặc J (tháng 10) |
| `id_assessment` | Mã bài đánh giá |
| `assessment_type` | Loại bài: TMA (giảng viên chấm), CMA (máy chấm), Exam (thi cuối kỳ) |
| `date` | Hạn nộp, tính bằng số ngày từ khai giảng |
| `weight` | Trọng số (%); bài thi tính riêng 100% |

### vle (6 364 dòng × 6 cột)

| Cột | Ý nghĩa |
|---|---|
| `id_site` | Mã học liệu trên hệ thống học trực tuyến (VLE) |
| `code_module` | Mã môn học (AAA–GGG) |
| `code_presentation` | Lần mở môn: năm + B (khai giảng tháng 2) hoặc J (tháng 10) |
| `activity_type` | Loại học liệu (oucontent, forumng, quiz…) |
| `week_from` | Tuần dự kiến bắt đầu dùng học liệu |
| `week_to` | Tuần dự kiến ngừng dùng học liệu |

### studentInfo (32 593 dòng × 12 cột)

| Cột | Ý nghĩa |
|---|---|
| `code_module` | Mã môn học (AAA–GGG) |
| `code_presentation` | Lần mở môn: năm + B (khai giảng tháng 2) hoặc J (tháng 10) |
| `id_student` | Mã định danh sinh viên |
| `gender` | Giới tính (M/F) |
| `region` | Vùng cư trú khi học |
| `highest_education` | Trình độ cao nhất khi nhập học (có thứ tự) |
| `imd_band` | Nhóm chỉ số thiếu thốn IMD của nơi ở (có thứ tự; 0-10% là khó khăn nhất) |
| `age_band` | Nhóm tuổi (có thứ tự) |
| `num_of_prev_attempts` | Số lần đã học môn này trước đó |
| `studied_credits` | Tổng số tín chỉ đang học |
| `disability` | Có khai báo khuyết tật (Y/N) |
| `final_result` | BIẾN MỤC TIÊU: Pass, Distinction, Fail, Withdrawn |

### studentRegistration (32 593 dòng × 5 cột)

| Cột | Ý nghĩa |
|---|---|
| `code_module` | Mã môn học (AAA–GGG) |
| `code_presentation` | Lần mở môn: năm + B (khai giảng tháng 2) hoặc J (tháng 10) |
| `id_student` | Mã định danh sinh viên |
| `date_registration` | Ngày đăng ký so với khai giảng (âm = đăng ký trước) |
| `date_unregistration` | Ngày rút khỏi môn (trống = không rút). LÀM LỘ mục tiêu |

### studentAssessment (173 912 dòng × 5 cột)

| Cột | Ý nghĩa |
|---|---|
| `id_assessment` | Mã bài đánh giá |
| `id_student` | Mã định danh sinh viên |
| `date_submitted` | Ngày nộp so với khai giảng |
| `is_banked` | 1 = điểm được chuyển từ lần học trước |
| `score` | Điểm 0–100, dưới 40 là rớt. NGUỒN của mục tiêu hồi quy score_after |

### studentVle (10 655 280 dòng × 6 cột)

| Cột | Ý nghĩa |
|---|---|
| `code_module` | Mã môn học (AAA–GGG) |
| `code_presentation` | Lần mở môn: năm + B (khai giảng tháng 2) hoặc J (tháng 10) |
| `id_student` | Mã định danh sinh viên |
| `id_site` | Mã học liệu |
| `date` | Ngày tương tác so với khai giảng |
| `sum_click` | Số lượt nhấp vào học liệu trong ngày |

## SMS Spam Collection v.1

- Nguồn: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- Giấy phép: CC BY 4.0
- Trích dẫn: Almeida T.A., Gómez Hidalgo J.M., Yamakami A. (2011). Contributions to the study of SMS Spam Filtering. ACM DocEng'11.

### sms (5 574 dòng × 2 cột)

| Cột | Ý nghĩa |
|---|---|
| `label` | BIẾN MỤC TIÊU: ham (hợp lệ) hoặc spam |
| `text` | Nội dung tin nhắn tiếng Anh |
