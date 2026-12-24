"""Logic của ứng dụng demo: dựng dòng đặc trưng, dự đoán, đề xuất hỗ trợ. Không phụ thuộc Streamlit."""
import joblib
import numpy as np
import pandas as pd

from .config import CLICK_TYPES, CUTOFF, MODELS

CLICK_COLS = [f"clicks_{k}" for k in CLICK_TYPES] + ["clicks_other"]

# Ba hồ sơ mẫu do người viết đặt ra để thử nhanh, không phải sinh viên có thật.
PRESETS = {
    "Học đều": dict(zip(CLICK_COLS, [420, 260, 230, 130, 35, 20, 180, 30])) | dict(active_days=52, n_sites=65, clicks_last_28d=260, clicks_before_start=60, days_since_last_active=1, n_submitted=3, mean_=82, min_=75, delay=-1),
    "Đang chững lại": dict(zip(CLICK_COLS, [90, 50, 70, 30, 12, 4, 30, 4])) | dict(active_days=18, n_sites=26, clicks_last_28d=15, clicks_before_start=25, days_since_last_active=16, n_submitted=2, mean_=58, min_=48, delay=3),
    "Gần như ngưng học": dict(zip(CLICK_COLS, [15, 8, 25, 8, 5, 1, 0, 0])) | dict(active_days=5, n_sites=10, clicks_last_28d=0, clicks_before_start=10, days_since_last_active=60, n_submitted=0, mean_=0, min_=0, delay=0),
}


def load_bundle():
    return joblib.load(MODELS / "demo.joblib"), joblib.load(MODELS / "clusters.joblib")


def validate(v):
    """Trả về danh sách lỗi mâu thuẫn trong dữ liệu nhập."""
    total, e = sum(v[c] for c in CLICK_COLS), []
    if v["clicks_last_28d"] > total:
        e.append("Lượt nhấp 28 ngày gần đây không thể lớn hơn tổng lượt nhấp.")
    if v["clicks_before_start"] + v["clicks_last_28d"] > total:
        e.append("Lượt nhấp trước khai giảng cộng 28 ngày gần đây không thể lớn hơn tổng lượt nhấp.")
    if (total > 0) != (v["active_days"] > 0):
        e.append("Số ngày hoạt động và tổng lượt nhấp phải cùng bằng 0 hoặc cùng lớn hơn 0.")
    if (total > 0) != (v["n_sites"] > 0):
        e.append("Số học liệu đã mở và tổng lượt nhấp phải cùng bằng 0 hoặc cùng lớn hơn 0.")
    if v["days_since_last_active"] >= 28 and v["clicks_last_28d"] > 0:
        e.append("Đã ngưng hoạt động từ 28 ngày trở lên thì lượt nhấp 28 ngày gần đây phải bằng 0.")
    if v["n_submitted"] + v["n_banked"] > v["n_due"]:
        e.append("Số bài đã nộp và bài chuyển điểm không thể vượt số bài đến hạn.")
    if v["n_submitted"] > 0 and v["early_score_min"] > v["early_score_mean"]:
        e.append("Điểm thấp nhất không thể lớn hơn điểm trung bình.")
    return e


def build_row(v):
    """Suy ra các đặc trưng dẫn xuất đúng như khi huấn luyện (src/data.py)."""
    r = dict(v)
    r["total_clicks"] = float(sum(v[c] for c in CLICK_COLS))
    r["clicks_per_active_day"] = r["total_clicks"] / max(v["active_days"], 1)
    r["submit_rate"] = min((v["n_submitted"] + v["n_banked"]) / max(v["n_due"], 1), 1.0)
    r["semester"] = "J" if v["module_presentation_length"] > 250 else "B"
    if r["total_clicks"] == 0:
        r["days_since_last_active"] = CUTOFF + 30
    if v["n_submitted"] == 0:
        r["early_score_mean"] = r["early_score_min"] = r["mean_delay"] = np.nan
    return pd.DataFrame([r])


def predict(bundle, clusters, row):
    p = float(bundle["risk_model"].predict_proba(bundle["risk_prep"].transform(row))[0, 1])
    score = float(np.clip(bundle["score_model"].predict(bundle["score_prep"].transform(row))[0], 0, 100))
    z = clusters["preprocessor"].transform(row)
    g = int(((z - clusters["centers"]) ** 2).sum(1).argmin())
    level = "Cao" if p >= bundle["high"] else "Cần theo dõi" if p >= bundle["threshold"] else "Thấp"
    return {"risk": p, "at_risk": p >= bundle["threshold"], "level": level, "score": score, "group": clusters["names"][g], "group_id": g}


def advise(row, result, ref):
    """Đề xuất theo quy tắc: so với nhóm sinh viên Đạt/Xuất sắc cùng môn trong tập Train.

    ref: bảng phân vị {đặc trưng: (q25, median)} của môn. Trả về [(mức ưu tiên, tiêu đề, giải thích)]:
    1 = ưu tiên cao, 2 = nên làm, 3 = cân nhắc, 4 = không có vấn đề cụ thể.
    """
    r, out = row.iloc[0], []
    q25 = lambda c: ref[c][0]
    med = lambda c: ref[c][1]
    if r["submit_rate"] < 1:
        miss = int(r["n_due"] - r["n_submitted"] - r["n_banked"])
        out.append((1, "Hoàn thành các bài còn thiếu", f"Còn {miss} trên {int(r['n_due'])} bài đến hạn chưa nộp. Liên hệ giảng viên về việc nộp muộn hoặc nộp bù."))
    if r["days_since_last_active"] >= 14:
        when = "Chưa từng truy cập hệ thống" if r["total_clicks"] == 0 else f"Đã {int(r['days_since_last_active'])} ngày không truy cập hệ thống"
        out.append((1, "Liên hệ trực tiếp với sinh viên", f"{when}. Cố vấn học tập nên gọi hoặc nhắn tin để tìm hiểu khó khăn."))
    if r["n_submitted"] > 0 and r["early_score_mean"] < 40:
        out.append((1, "Phụ đạo kiến thức nền", f"Điểm trung bình các bài đầu là {r['early_score_mean']:.0f}, dưới mức đạt 40."))
    elif r["n_submitted"] > 0 and r["early_score_mean"] < q25("early_score_mean"):
        out.append((2, "Ôn lại phần đã học", f"Điểm trung bình {r['early_score_mean']:.0f}, thấp hơn 75% sinh viên đạt cùng môn (mốc {q25('early_score_mean'):.0f})."))
    if r["active_days"] < q25("active_days"):
        out.append((2, "Lập lịch học đều đặn", f"Mới học {int(r['active_days'])} ngày; sinh viên đạt cùng môn thường học khoảng {med('active_days'):.0f} ngày trong cùng giai đoạn."))
    if r["n_submitted"] > 0 and r["mean_delay"] > 1:
        out.append((2, "Quản lý thời hạn", f"Trung bình nộp trễ {r['mean_delay']:.0f} ngày. Nên đặt mốc hoàn thành trước hạn 2–3 ngày."))
    if r["total_clicks"] > 0 and r["clicks_forumng"] < q25("clicks_forumng"):
        out.append((3, "Tham gia diễn đàn môn học", "Mức dùng diễn đàn thấp hơn phần lớn sinh viên đạt cùng môn."))
    if r["studied_credits"] >= 120:
        out.append((3, "Xem lại khối lượng đăng ký", f"Đang học {int(r['studied_credits'])} tín chỉ cùng lúc. Nên trao đổi với cố vấn về khả năng theo kịp."))
    if not out:
        text = ("Các chỉ số đầu vào đều ngang nhóm sinh viên đạt, nhưng mô hình vẫn báo nguy cơ: nên trao đổi trực tiếp để tìm nguyên nhân ngoài dữ liệu."
                if result["at_risk"] else "Các chỉ số ngang nhóm sinh viên đạt cùng môn. Có thể thử bài nâng cao hoặc hỗ trợ bạn học.")
        out.append((4, "Duy trì nhịp học hiện tại" if not result["at_risk"] else "Trao đổi trực tiếp", text))
    return sorted(out, key=lambda t: t[0])
