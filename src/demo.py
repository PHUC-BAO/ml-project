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


def net_score(net, X):
    """Đầu điểm của mạng Multi-task: chỉ lan truyền xuôi, trọng số học ở notebook 07_multitask/01. Giới hạn trong 0–100."""
    P = net["P"]
    H = np.maximum(X @ P["W1"] + P["b1"], 0)
    H = np.maximum(H @ P["W2"] + P["b2"], 0)
    return np.clip(net["mu"] + net["sd"] * (H @ P["Ws"] + P["bs"])[:, 0], 0, 100)


def with_threshold(bundle, watch):
    """Bản sao của bundle với ngưỡng cảnh báo do người dùng chọn; mô hình và ngưỡng nguy cơ cao giữ nguyên."""
    assert watch < bundle["high"]
    return bundle | {"threshold": watch}


def predict(bundle, clusters, row):
    X = bundle["prep"].transform(row)
    p = float(bundle["risk_model"].predict_proba(X)[0, 1])
    score = float(net_score(bundle["score_net"], X)[0])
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


def verdict(row, result):
    """Một câu kết luận cho người đọc, theo mức nguy cơ và tình trạng hoạt động."""
    r = row.iloc[0]
    if result["level"] == "Cao":
        return ("Sinh viên gần như đã ngưng học, cần liên hệ ngay." if r["days_since_last_active"] >= 28
                else "Sinh viên đang tụt lại, nên liên hệ trong tuần này.")
    if result["level"] == "Cần theo dõi":
        return "Nguy cơ ở mức cần chú ý, nên hỏi thăm sớm."
    return "Sinh viên đang theo kịp môn học." if r["submit_rate"] == 1 else "Nguy cơ còn thấp, nhưng có bài chưa nộp."


def compare(row, ref):
    """So với nhóm sinh viên Đạt/Xuất sắc cùng môn. width, mid: phần trăm chiều dài thanh; low: dưới mốc cần chú ý."""
    r = row.iloc[0]
    done, due = int(r["n_submitted"] + r["n_banked"]), int(r["n_due"])
    med = ref["submit_rate"][1]
    out = [dict(label="Bài đã nộp", value=f"{done} / {due}", width=100 * r["submit_rate"], mid=100 * med, low=done < due,
                note=f"Còn thiếu {due - done} bài" if done < due else "Đã nộp đủ", ref="đủ bài" if med == 1 else f"{med:.0%}")]
    for col, label, scale in [("early_score_mean", "Điểm trung bình", 100), ("active_days", "Số ngày có truy cập", 60),
                              ("clicks_forumng", "Lượt nhấp diễn đàn", 300)]:
        (q25, med), x = ref[col], r[col]
        scale = max(scale, 1.2 * med) if col != "early_score_mean" else 100
        if np.isnan(x):
            out.append(dict(label=label, value="–", width=0, mid=100 * med / scale, low=False, note="Chưa có bài nào được chấm", ref=f"{med:.0f}"))
            continue
        note = "Thấp hơn 75% nhóm đạt" if x < q25 else "Trong khoảng thường gặp" if x < med else "Từ mức giữa trở lên"
        out.append(dict(label=label, value=f"{x:.0f}", width=min(100 * x / scale, 100), mid=100 * med / scale, low=bool(x < q25), note=note, ref=f"{med:.0f}"))
    return out


def scenarios(v, ref, at_risk):
    """Các thay đổi giả định trên hồ sơ v: cải thiện nếu đang có nguy cơ, xấu đi nếu đang ổn. Trả về [(tên, cách đổi, {cột: giá trị mới})]."""
    out, total = [], sum(v[c] for c in CLICK_COLS)
    if at_risk:
        due, miss = int(v["n_due"]), int(v["n_due"] - v["n_submitted"] - v["n_banked"])
        if miss > 0 and v["n_submitted"] > 0:
            out.append(("Nộp nốt bài còn thiếu", f"Đủ {due} trên {due} bài", {"n_submitted": v["n_submitted"] + miss}))
        elif miss > 0:
            out.append((f"Nộp đủ {miss} bài", "Mỗi bài đạt 60 điểm", dict(n_submitted=float(miss), early_score_mean=60.0, early_score_min=60.0, mean_delay=0.0)))
        if v["days_since_last_active"] >= 7 or v["active_days"] < ref["active_days"][1]:
            out.append(("Học lại đều đặn", "Thêm 8 ngày học, 60 lượt nhấp", dict(
                active_days=v["active_days"] + 8, days_since_last_active=1.0, n_sites=v["n_sites"] + 5,
                clicks_last_28d=v["clicks_last_28d"] + 60, clicks_oucontent=v["clicks_oucontent"] + 60)))
        goal = ref["early_score_mean"][0]
        if v["n_submitted"] > 0 and v["early_score_mean"] < goal:
            low = max(v["early_score_min"], min(60.0, goal))
            out.append(("Nâng điểm trung bình", f"Từ {v['early_score_mean']:.0f} lên {goal:.0f}, thấp nhất {low:.0f}", dict(early_score_mean=goal, early_score_min=low)))
    else:
        if v["n_submitted"] > 0:
            left = v["n_submitted"] - 1
            out.append(("Bỏ lỡ 1 bài", f"Nộp {left + v['n_banked']:.0f} trên {v['n_due']:.0f} bài", {"n_submitted": left}))
        if v["clicks_last_28d"] > 0:
            keep = 1 - v["clicks_last_28d"] / total  # bỏ phần hoạt động của 28 ngày cuối, coi như trải đều trên mọi loại học liệu
            out.append(("Nghỉ học 28 ngày", "Không truy cập trong 4 tuần cuối", {c: v[c] * keep for c in CLICK_COLS} | dict(
                clicks_last_28d=0.0, days_since_last_active=28.0, active_days=max(1.0, round(v["active_days"] * keep)) if keep > 0 else 0.0,
                n_sites=v["n_sites"] if keep > 0 else 0.0)))
    return out


def what_if(bundle, clusters, v, result):
    """Cho mô hình chấm lại hồ sơ theo từng giả định và khi gộp tất cả. Trả về [{name, how, risk}], dòng đầu là hiện tại."""
    items = scenarios(v, bundle["reference"][v["code_module"]], result["at_risk"])
    risk = lambda new: predict(bundle, clusters, build_row(v | new))["risk"]
    out = [dict(name="Hiện tại", how="Hồ sơ đang xem", risk=result["risk"])] + [dict(name=n, how=h, risk=risk(new)) for n, h, new in items]
    if len(items) > 1:
        p = risk({k: x for _, _, new in items for k, x in new.items()})
        how = ("Xuống dưới" if p < bundle["threshold"] else "Vẫn trên") + " ngưỡng cảnh báo" if result["at_risk"] else "Bỏ bài và nghỉ học"
        out.append(dict(name=("Làm cả hai việc" if len(items) == 2 else "Làm cả ba việc") if result["at_risk"] else "Cả hai cùng lúc", how=how, risk=p))
    return out
