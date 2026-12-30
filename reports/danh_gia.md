# Đánh giá dự án

Trả lời từng câu hỏi đánh giá. Mọi con số lấy từ output của notebook được ghi kèm; "Validation" và "Test" là hai tập mô hình không được học.

**Tóm tắt**

| Mục | Đánh giá | Điểm cần nhớ |
|---|---|---|
| 1. Tiền xử lý | Đạt | Không thấy rò rỉ dữ liệu |
| 2. Mô hình | Đạt | Giữ 8 thuật toán cơ bản và Multi-task, bỏ 7 mô hình không phù hợp |
| 3. Thực nghiệm | Đạt | Tốt trong cùng các khóa đã học; giảm khi sang năm mới, môn mới |
| 4. Demo | Đạt, còn hạn chế | Đúng 78,7% số lượt, sai số điểm trung bình 8,9; ngưỡng mặc định bỏ sót 37% số lượt rớt/bỏ học |
| 5. Phân tích | Đạt | Muốn tốt hơn cần thêm thông tin, không phải thêm thuật toán |

## 1. Tiền xử lý dữ liệu

**Dữ liệu đã được mô tả đặc điểm, phân bố chưa?** Rồi. [DATA_DICTIONARY.md](../data/DATA_DICTIONARY.md) ghi nguồn, giấy phép, số dòng và ý nghĩa từng cột của 7 bảng. Notebook `01_eda` mô tả phân bố từng biến, độ lệch, tương quan và tỉ lệ lớp: Đạt 48,5%, Rớt 27,7%, Bỏ học 11,9%, Xuất sắc 11,9%.

**Trực quan hóa đã tốt chưa?** Tốt. Mỗi biểu đồ trả lời một câu hỏi và có nhận xét kèm cách xử lý ngay bên dưới; cuối notebook có bảng Phát hiện → Quyết định.

| Câu hỏi | Biểu đồ |
|---|---|
| Thiếu dữ liệu ở đâu? | [Tỉ lệ thiếu](figures/eda_missing_rate.png), [ma trận thiếu](figures/eda_missing_matrix.png) |
| Biến phân bố ra sao, có ngoại lai không? | [Histogram](figures/eda_numeric_hist.png), [boxplot ngoại lai](figures/eda_outliers.png) |
| Lớp có cân bằng không? | [Biến mục tiêu](figures/eda_targets.png), [biến phân loại](figures/eda_categorical.png) |
| Biến nào phân biệt được sinh viên nguy cơ? | [Boxplot theo kết quả](figures/eda_box_by_class.png), [tương quan](figures/eda_correlation.png) |

**Giá trị thiếu, nhiễu, ngoại lai đã xử lý chưa?** Rồi.

| Vấn đề | Tìm thấy | Cách xử lý |
|---|---|---|
| Thiếu, ghi bằng dấu `?` | `imd_band` 1 111 dòng (3,4%), điểm 173, ngày đăng ký 45 | Đổi thành NaN, điền median hoặc mode của Train, thêm cột đánh dấu "bị thiếu" |
| Nhiễu, không nhất quán | Mức `10-20` thiếu dấu %; cột số bị đọc thành chữ; 93 lượt bỏ học không rõ ngày rút | Sửa, ép kiểu; loại 93 lượt này |
| Ngoại lai | Lượt nhấp rất lớn, là sinh viên học nhiều chứ không phải lỗi | Giữ mọi dòng; lấy log rồi cắt tại Q3 + 3·IQR của Train |
| Trùng lặp | Bảng chính không trùng; nhật ký có nhiều phiên trong ngày | Cộng dồn lượt nhấp |

**Chuẩn hóa bằng cách nào?** Min-Max về [0, 1]: x' = (x − min) / (max − min), với min và max **chỉ lấy từ Train**. Trước đó lấy `log(1 + x)` cho các cột lệch mạnh. Biến không thứ tự dùng one-hot, biến có thứ tự mã hóa theo bậc. Hình [trước và sau](figures/prep_before_after.png).

**Chia Train, Validation, Test có hợp lý không? Có rò rỉ không?** Hợp lý, và không thấy dấu hiệu rò rỉ.

Chia 70/15/15 (17 826, 3 819, 3 820 dòng) **theo sinh viên**, vì 3 538 người học nhiều môn; chia theo dòng sẽ để cùng một người ở cả Train lẫn Test. Tỉ lệ lớp ở ba tập gần như bằng nhau. Mỗi sinh viên chỉ được mô tả bằng thông tin đến ngày 90.

| Phép thử rò rỉ (`06_comparison/03_reliability`) | Kết quả | Nếu có rò rỉ sẽ thấy |
|---|---|---|
| Sinh viên nằm ở hai tập | 0 | lớn hơn 0 |
| Học trên nhãn xáo trộn, 20 lần | ROC-AUC trung bình 0,511, dao động 0,469–0,591 | cao hơn 0,5 rõ rệt |
| Đoán một dòng thuộc Train hay Test | ROC-AUC lệch 0,007 so với 0,5 | xa 0,5 |
| Biến mạnh nhất khi đứng riêng | ROC-AUC 0,740 (lượt nhấp 28 ngày cuối) | gần 1 |

## 2. Xây dựng và triển khai mô hình

**Thuật toán nào giữ, thuật toán nào bỏ?** Tiêu chí: trả lời câu hỏi về sinh viên; có đóng góp riêng; khi kết quả như nhau thì giữ mô hình dễ hơn. Quyết định dựa trên 5-fold và Validation, không dùng Test.

| Giữ | Dùng để | Vì sao |
|---|---|---|
| Linear Regression, Ridge | dự đoán điểm | dễ hiểu; Ridge kiểm tra ảnh hưởng của các biến tương quan |
| Logistic Regression | cảnh báo nguy cơ | F1 ngang Random Forest, dễ giải thích |
| Decision Tree | cảnh báo nguy cơ | đọc được thành luật; là nền của Random Forest |
| Random Forest | cảnh báo nguy cơ, 4 mức | F1 Validation cao nhất; cảnh báo nguy cơ trong demo |
| Softmax Regression | 4 mức kết quả | bản nhiều lớp của Logistic |
| K-Means, K-Means++ | nhóm tương tác | ba nhóm có tỉ lệ rớt/bỏ học 77%, 38%, 20% |
| Multi-task | nguy cơ và điểm cùng lúc | một mạng nhỏ, sai số điểm thấp nhất; dự đoán điểm trong demo |

| Đã bỏ | Vì sao |
|---|---|
| Multinomial NB và dữ liệu SMS Spam | không liên quan đề tài; trên dữ liệu sinh viên còn kém hơn đoán lớp đa số |
| DBSCAN | không tìm ra nhóm có ý nghĩa |
| Gaussian NB, kNN | kém Random Forest rõ rệt: 0,074 và 0,059 F1 |
| SVM | khó nhất; cảnh báo nguy cơ không tốt hơn Logistic Regression, dự đoán 4 mức không tốt hơn Random Forest |
| LASSO | khó hơn Ridge, sai số như nhau |
| Multimodal | khó hơn Multi-task, kết quả ngang nhau |

Số liệu đầy đủ ở [DECISIONS.md](../DECISIONS.md), giai đoạn 9. Các mô hình đã bỏ vẫn còn ở nhánh `multitask-multimodal`.

**Các thuật toán đã triển khai và huấn luyện đúng chưa?** Đúng, theo hai loại bằng chứng:

- Mỗi thuật toán làm hai cách, tự viết bằng NumPy và dùng thư viện, trên cùng dữ liệu. **Cả 43 phép kiểm tra đều đạt** ([báo cáo kiểm thử](test_report.md)), gồm đối chiếu hai cách, kiểm tra đạo hàm, loss giảm dần và chạy hai lần cho cùng kết quả.
- Mọi mô hình phân loại và hồi quy đều hơn mức đoán đơn giản trên Test.

"Đúng" ở đây nghĩa là cài đặt đúng, không phải dự đoán lúc nào cũng trúng; độ chính xác nằm ở mục 3 và 4.

**Siêu tham số đã được tối ưu chưa?** Rồi, theo một quy tắc chung: 5-fold trên Train lọc ứng viên, Validation chọn, gần hòa thì lấy mô hình đơn giản hơn.

| Mô hình | Đã thử | Được chọn |
|---|---|---|
| Ridge | 13 giá trị λ từ 10⁻⁶ đến 1 | λ = 10⁻⁴ |
| Logistic Regression | 11 giá trị λ và ngưỡng phân lớp | λ = 10⁻⁴, ngưỡng 0,42 |
| Decision Tree | 10 độ sâu × 2 tiêu chí | sâu 7, Gini |
| Random Forest | 4 độ sâu × 2 cỡ lá | sâu 16, lá tối thiểu 5, 100 cây |
| Softmax | 7 giá trị λ × 2 cách đặt trọng số lớp | λ = 3,2·10⁻⁵, có trọng số lớp |
| K-Means | K từ 2 đến 10 | K = 3; silhouette cao nhất ở K = 2, nhưng ba mức mới đủ để hỗ trợ khác nhau |
| Multi-task | cỡ mạng, λ, trọng số hai nhiệm vụ, số epoch | 32–16 nơ-ron, λ = 10⁻³, 30 epoch |

Điểm chưa trọn vẹn: Random Forest và Multi-task chọn đúng giá trị ở mép lưới (sâu 16, 30 epoch), nên có thể còn cải thiện nhỏ.

**Triển khai từng bước và công cụ**

| Bước | Việc làm | Công cụ | Ở đâu |
|---|---|---|---|
| 1 | Tải dữ liệu, kiểm mã SHA-256 | Python | `scripts/download_data.py` |
| 2 | Kiểm tra chất lượng, chọn ngày cắt 90, chia tập, EDA | pandas, matplotlib, seaborn | `notebooks/01_eda` |
| 3 | Điền thiếu → log → cắt ngoại lai → mã hóa → Min-Max | NumPy, pandas | `notebooks/02_preprocessing` |
| 4 | Huấn luyện, dò siêu tham số, đối chiếu hai cách | NumPy, scikit-learn, PyTorch | `notebooks/03` đến `05`, `07` |
| 5 | So sánh, giải thích, đo độ tin cậy, đóng gói mô hình | scikit-learn, joblib | `notebooks/06_comparison` |
| 6 | Demo | Streamlit | `app/streamlit_app.py` |
| 7 | Kiểm thử, quản lý phiên bản | pytest, nbconvert, Git | `tests`, `scripts/acceptance.py` |

## 3. Thực nghiệm và đánh giá

**Chỉ số có phù hợp không?** Phù hợp.

| Bài toán | Chỉ số | Vì sao |
|---|---|---|
| Phân loại | F1 macro là chính; thêm accuracy, precision, recall, ROC-AUC | lớp lệch nhau, chỉ nhìn accuracy sẽ đánh giá quá cao |
| Hồi quy | RMSE là chính; thêm MAE, R² | MAE đọc trực tiếp là "lệch bao nhiêu điểm" |
| Phân cụm | silhouette, inertia, Davies-Bouldin | không cần nhãn |

**Kết quả có bảng biểu, biểu đồ không? Đã so sánh các mô hình chưa?** Có cả hai. Bảng đầy đủ ở [summary.md](summary.md) và [multitask.md](multitask.md), sinh tự động từ code. Kết quả trên Test:

| Nguy cơ rớt/bỏ học | F1 macro | ROC-AUC |
|---|---|---|
| Random Forest | 0,769 | 0,848 |
| Multi-task | 0,764 | 0,850 |
| Logistic Regression | 0,760 | 0,843 |
| Decision Tree | 0,740 | 0,820 |
| Đoán lớp đa số | 0,377 | 0,500 |

| Điểm các bài còn lại | RMSE | R² |
|---|---|---|
| Multi-task | 12,23 | 0,50 |
| Linear Regression | 13,17 | 0,42 |
| Ridge | 13,17 | 0,42 |
| Đoán điểm trung bình | 17,31 | 0,00 |

Với 4 mức kết quả, Random Forest tốt nhất nhưng F1 macro chỉ 0,489: Rớt và Bỏ học rất giống nhau ở ngày 90.

![So sánh F1 trên Test](figures/compare_f1.png)

**Phân tích kết quả có cơ sở không?** Có. Chênh lệch giữa các mô hình được kiểm tra bằng khoảng tin cậy 95%, lấy mẫu lại theo sinh viên 1 000 lần:

- Random Forest và Logistic Regression **chưa phân biệt được**: mức chênh trên Test nằm trong khoảng −0,016 đến 0,004.
- Decision Tree **kém rõ rệt**: −0,036 đến −0,015.
- Multi-task giảm RMSE **rõ rệt** so với Linear Regression: 0,74 đến 1,15 điểm.
- Multi-task **chưa hơn** hai mạng riêng cho từng việc (chênh F1 −0,014 đến 0,002; chênh RMSE −0,17 đến 0,02). Lợi ích đến từ mạng nơ-ron, còn việc học chung chỉ giúp gọn lại thành một mạng.
- Biến ảnh hưởng nhất tới nguy cơ là tỉ lệ nộp bài, điểm các bài đầu và lượt nhấp 28 ngày cuối ([hình](figures/permutation_importance.png)). Bỏ hết biến nhân khẩu học, ROC-AUC chỉ giảm từ 0,869 xuống 0,867.

**Khả năng tổng quát hóa và độ tin cậy ra sao?** Ổn định với sinh viên mới trong các khóa đã biết, giảm khi đi xa hơn.

| Thay đổi | Ảnh hưởng | Kết luận |
|---|---|---|
| Đổi seed 10 lần | F1 0,789 ± 0,002 | ổn định |
| Đổi cách chia 5 lần | F1 0,778 ± 0,001; RMSE của Linear Regression 13,07 ± 0,16 | ổn định |
| Học khóa 2013, chấm khóa 2014, nguy cơ | F1 giảm 0,015 ở môn đã biết; 0,02 nếu tính cả môn mới | giảm nhẹ |
| Học khóa 2013, chấm khóa 2014, điểm (môn đã biết) | RMSE Multi-task 12,2 → 14,1; Linear Regression 13,0 → 14,2 | hai mô hình ngang nhau; cần huấn luyện lại mỗi khóa |
| Môn chưa từng học, nguy cơ | ROC-AUC 0,864 → 0,846 | vẫn dùng được |
| Môn chưa từng học, điểm | RMSE Multi-task 11,8 → 17,2; Linear Regression 12,5 → 15,6 | không nên dùng |
| Tăng dữ liệu từ 70% lên 100% | F1 tăng chưa tới 0,002 | thêm sinh viên cùng loại không giúp nhiều |

Như vậy, lợi thế của Multi-task khi dự đoán điểm chỉ đúng với các khóa đã có dữ liệu.

Random Forest khớp Train chặt (F1 0,887 so với 0,795 trên Validation), nhưng kết quả trên dữ liệu mới vẫn cao nhất. Ở bài 4 mức, khoảng cách này lớn (0,801 so với 0,503) và là dấu hiệu overfitting rõ.

## 4. Demo và đánh giá sau demo

**Demo có đủ chức năng, đúng yêu cầu đề tài không?** Đủ các chức năng đã đề ra:

| Yêu cầu | Trong demo |
|---|---|
| Nhập thông tin học tập | Tab "Hồ sơ sinh viên" (30 ô nhập), báo lỗi khi số liệu mâu thuẫn |
| Dự đoán điểm số | Điểm trung bình các bài còn lại, do Multi-task dự đoán |
| Cảnh báo nguy cơ rớt môn | Xác suất và ba mức Thấp, Cần theo dõi, Cao; chọn được ngưỡng ở tab "Ngưỡng cảnh báo" |
| Phân nhóm theo tương tác | Ba nhóm thấp, trung bình, cao |
| Đề xuất hỗ trợ | Tab "Khuyến nghị" (lọc theo vai trò, sao chép phiếu tư vấn), thêm tab "Mô phỏng thay đổi" |

Chưa có trong demo: dự đoán 4 mức kết quả và nhập cả danh sách lớp từ file.

**Dự đoán của demo so với thực tế.** Đưa toàn bộ 3 820 lượt đăng ký của tập Test qua đúng mô hình trong demo, với ngưỡng mặc định 48%:

| Mức demo báo | Số lượt | Rớt/bỏ học thật |
|---|---|---|
| Thấp | 2 609 | 21,4% |
| Cần theo dõi | 206 | 51,5% |
| Cao | 1 005 | 84,4% |

- **Nguy cơ:** đúng 78,7% số lượt. Trong các cảnh báo, 78,8% là đúng. Bắt được 63,1% số lượt rớt/bỏ học, bỏ sót 558 lượt; báo nhầm 11,1% số lượt đạt.
- **Xác suất đáng tin:** lệch trung bình khoảng 1 điểm % so với tần suất thật ([hình](figures/reliability_calibration.png)).
- **Điểm số:** sai lệch trung bình 8,9 điểm; 67,2% số lượt lệch không quá 10 điểm; 9,4% lệch trên 20 điểm. Trước khi đổi sang Multi-task, ba con số này là 10,1 điểm; 59,7%; 11,7%.

**Đổi ngưỡng cảnh báo được gì, mất gì?** Demo hiển thị số đo trên Validation; đo lại trên Test cho cùng xu hướng, riêng tỉ lệ bắt được thấp hơn trung bình khoảng 4 điểm %.

| Ngưỡng (Test) | Bị cảnh báo | Cảnh báo đúng | Bắt được số lượt rớt/bỏ học |
|---|---|---|---|
| 30% | 50,2% | 63,5% | 80,4% |
| 36% | 43,3% | 68,4% | 74,7% |
| 48% (mặc định) | 31,7% | 78,8% | 63,1% |
| 54% | 27,6% | 82,9% | 57,9% |

Năm trong tám sinh viên lấy ngẫu nhiên từ tập Test:

| Môn | Bài đã nộp | Demo báo | Kết quả thật | Điểm dự đoán | Điểm thật |
|---|---|---|---|---|---|
| CCC | 3/3 | 24%, Thấp | Đạt | 82 | 76 |
| DDD | 3/3 | 38%, Thấp | Đạt | 65 | 67 |
| GGG | 1/1 | 17%, Thấp | Xuất sắc | 78 | 85 |
| CCC | 3/3 | 84%, Cao | Bỏ học | 26 | không nộp |
| FFF | 2/2 | 13%, Thấp | **Bỏ học** (bỏ sót) | 82 | không nộp |

**Tính ổn định, ứng dụng, hạn chế**

- **Ổn định:** 300 hồ sơ ngẫu nhiên hợp lệ đều cho kết quả hợp lệ; mỗi lần dự đoán chưa tới 0,1 giây; giao diện cho đúng kết quả của mô hình trên 200 sinh viên Test.
- **Ứng dụng:** giúp cố vấn học tập biết nên liên hệ ai trước vào khoảng 1/3 khóa học.
- **Hạn chế:** chỉ dùng cho sinh viên còn học ở ngày 90; dữ liệu là 7 môn học từ xa của một trường ở Anh, 2013–2014, chưa kiểm tra trên sinh viên Việt Nam; khóa mới cần huấn luyện lại, môn mới không dùng được phần dự đoán điểm; báo nhầm cao hơn ở sinh viên có khai báo khuyết tật và ở vùng khó khăn nhất, nên chỉ dùng để mời hỗ trợ.

## 5. Phân tích kết quả

**Ưu, nhược điểm của từng mô hình**

| Mô hình | Ưu điểm | Nhược điểm |
|---|---|---|
| Linear, Ridge | nhanh, dễ giải thích | chỉ học quan hệ tuyến tính, sai số cao hơn Multi-task trong các khóa đã học |
| Logistic Regression | F1 ngang mô hình tốt nhất, hệ số đọc được | không tự học tương tác giữa các biến |
| Decision Tree | đọc được thành luật | kém nhất trong các mô hình nguy cơ được giữ |
| Random Forest | F1 cao nhất, xác suất khớp thực tế | khó giải thích từng trường hợp, khớp Train chặt |
| Softmax | cho xác suất cả 4 mức | nhận diện lớp Bỏ học kém |
| K-Means | nhóm dễ hiểu, gắn rõ với nguy cơ | ranh giới là mức trên một dải liên tục (silhouette 0,298) |
| Multi-task | một mạng cho hai việc, sai số điểm thấp nhất trong các khóa đã học | khó giải thích; sang khóa mới chỉ ngang Linear Regression, môn mới còn kém hơn |

**Vì sao đạt được**

- Hành vi học tập ở ngày 90 đã nói lên nhiều điều: nộp bài, điểm đầu và mức hoạt động gần đây tách được hai nhóm.
- Quan hệ giữa hành vi học tập và điểm số không hoàn toàn tuyến tính, nên Multi-task dự đoán điểm tốt hơn Linear Regression.

**Vì sao chưa đạt cao hơn**

- **Thiếu thông tin, không phải thiếu dữ liệu hay thuật toán.** Đổi sang Gradient Boosting, F1 vẫn là 0,788; thêm dữ liệu cũng gần như không tăng.
- **558 lượt bị bỏ sót trông giống sinh viên đạt** ở ngày 90: nộp đủ bài, điểm trung vị 78 (nhóm đạt 82), 32 ngày học (nhóm đạt 35). Nguyên nhân rớt của họ đến sau ngày 90 hoặc nằm ngoài dữ liệu, như công việc, sức khỏe.
- **Mỗi môn có thang điểm và số bài riêng**, nên mô hình điểm không chuyển sang môn mới được.

**Đã cải tiến sau khi đánh giá**

- Mô hình điểm trong demo đổi từ Linear Regression sang Multi-task: sai số trung bình trên Test giảm từ 10,1 xuống 8,9 điểm.
- Demo cho chọn ngưỡng cảnh báo và cho thấy cái giá của từng ngưỡng.
- Giao diện demo được thiết kế lại: kết quả luôn hiện bên trái, thêm Đặt lại, phiếu tư vấn, Thử áp dụng kịch bản và phân bổ trên 100 sinh viên.

**Đề xuất tiếp theo, theo thứ tự nên làm**

1. **Dự đoán lại nhiều lần trong khóa**, ví dụ ngày 60, 90, 120, để bắt nhóm chỉ sa sút về sau. Đây là cách bớt bỏ sót mà không phải tăng báo nhầm.
2. **Huấn luyện lại sau mỗi khóa** và chỉ dự đoán điểm cho môn đã có dữ liệu.
3. **Cho nhập cả danh sách lớp từ file**, để cố vấn xếp thứ tự liên hệ thay vì nhập từng người.
4. **Thu thập dữ liệu của trường mình** trước khi dùng thật.
