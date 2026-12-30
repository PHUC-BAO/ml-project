"""Demo: cảnh báo sớm kết quả học tập tại ngày 90 của khóa học.

Chạy:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import demo_ui as ui  # noqa: E402
from src.demo import CLICK_COLS, PRESETS, advise, build_row, compare, load_bundle, predict, validate, verdict, what_if, with_threshold  # noqa: E402
from src.preprocess import ORDINAL  # noqa: E402

st.set_page_config(page_title="Cảnh báo sớm kết quả học tập", page_icon="🎓", layout="wide")


@st.cache_resource
def bundle():
    return load_bundle()


try:
    B, C = bundle()
except FileNotFoundError:
    st.error("Chưa có mô hình. Hãy chạy `python scripts/run_notebooks.py` trước.")
    st.stop()

CLICK_VI = {"clicks_oucontent": "Nội dung bài học", "clicks_forumng": "Diễn đàn", "clicks_homepage": "Trang chủ môn học",
            "clicks_subpage": "Trang con", "clicks_resource": "Tài liệu", "clicks_url": "Liên kết ngoài",
            "clicks_quiz": "Bài trắc nghiệm", "clicks_other": "Khác"}
EDU_VI = {"No Formal quals": "Chưa có bằng cấp", "Lower Than A Level": "Dưới A Level", "A Level or Equivalent": "A Level hoặc tương đương",
          "HE Qualification": "Có chứng chỉ đại học", "Post Graduate Qualification": "Sau đại học"}
AGE_VI = {"0-35": "Dưới 35", "35-55": "35–55", "55<=": "Từ 55"}

DEFAULT = "Đang chững lại"
for k, x in {"preset": DEFAULT, **PRESETS[DEFAULT]}.items():
    st.session_state.setdefault(k, x)


def apply_preset():
    if st.session_state.preset:
        st.session_state.update(PRESETS[st.session_state.preset])


def clear_preset():
    """Sửa số thì hồ sơ không còn là hồ sơ mẫu nữa; bỏ chọn để bấm lại nút là nạp lại được."""
    st.session_state.preset = None


def student_form():
    """Bốn nhóm ô nhập; trả về hồ sơ v theo tên cột của dữ liệu huấn luyện."""
    v = {}
    st.subheader("Bài đánh giá", anchor=False)
    a, b, c = st.columns(3)
    v["n_due"] = float(a.number_input("Số bài đã đến hạn", 1, 6, 3))
    v["n_submitted"] = float(b.number_input("Số bài đã nộp", 0, 6, key="n_submitted", on_change=clear_preset))
    v["n_banked"] = float(c.number_input("Bài chuyển điểm từ lần trước", 0, 6, 0))
    off = v["n_submitted"] == 0
    v["early_score_mean"] = float(a.number_input("Điểm trung bình", 0, 100, key="mean_", on_change=clear_preset, disabled=off))
    v["early_score_min"] = float(b.number_input("Điểm thấp nhất", 0, 100, key="min_", on_change=clear_preset, disabled=off))
    v["mean_delay"] = float(c.number_input("Nộp trễ trung bình (ngày)", -60, 60, key="delay", on_change=clear_preset, disabled=off, help="Số âm nghĩa là nộp sớm."))

    st.subheader("Hoạt động trực tuyến", anchor=False)
    a, b, c = st.columns(3)
    v["active_days"] = float(a.number_input("Số ngày có truy cập", 0, 116, key="active_days", on_change=clear_preset))
    v["days_since_last_active"] = float(b.number_input("Số ngày từ lần truy cập cuối", 0, 120, key="days_since_last_active", on_change=clear_preset))
    v["n_sites"] = float(c.number_input("Số học liệu đã mở", 0, 400, key="n_sites", on_change=clear_preset))
    v["clicks_last_28d"] = float(a.number_input("Lượt nhấp 28 ngày gần đây", 0, 10000, key="clicks_last_28d", on_change=clear_preset))
    v["clicks_before_start"] = float(b.number_input("Lượt nhấp trước khai giảng", 0, 10000, key="clicks_before_start", on_change=clear_preset))

    st.subheader("Lượt nhấp theo loại học liệu", anchor=False, help="Cộng dồn từ đầu khóa đến ngày 90.")
    cols = st.columns(4)
    for i, col in enumerate(CLICK_COLS):
        v[col] = float(cols[i % 4].number_input(CLICK_VI[col], 0, 20000, key=col, on_change=clear_preset))

    st.subheader("Thông tin chung", anchor=False)
    a, b, c = st.columns(3)
    v["code_module"] = a.selectbox("Môn học (mã OULAD)", list(B["reference"]), index=1)
    v["module_presentation_length"] = float(b.selectbox("Kỳ khai giảng", [268, 241], format_func=lambda x: "Tháng 10" if x == 268 else "Tháng 2"))
    v["highest_education"] = c.selectbox("Trình độ đầu vào", ORDINAL["highest_education"], index=2, format_func=EDU_VI.get)
    v["age_band"] = a.selectbox("Nhóm tuổi", ORDINAL["age_band"], format_func=AGE_VI.get)
    v["studied_credits"] = float(b.number_input("Tổng tín chỉ đang học", 30, 655, 60, 10))
    v["num_of_prev_attempts"] = float(c.number_input("Số lần đã học môn này", 0, 6, 0))
    v["date_registration"] = -float(a.number_input("Đăng ký trước khai giảng (ngày)", 0, 320, 50))
    v["region"] = b.selectbox("Vùng cư trú", B["regions"])
    v["imd_band"] = c.selectbox("Nhóm IMD của nơi ở", [None, *ORDINAL["imd_band"]], format_func=lambda x: "Không rõ" if x is None else x,
                                help="0-10% là nơi khó khăn nhất, 90-100% là ít khó khăn nhất.")
    v["gender"] = a.selectbox("Giới tính", ["F", "M"], format_func={"F": "Nữ", "M": "Nam"}.get)
    v["disability"] = "Y" if st.checkbox("Có khai báo khuyết tật") else "N"
    return v


def threshold_form():
    """Thanh chọn ngưỡng cảnh báo; trả về bundle dùng ngưỡng đó."""
    st.html(ui.threshold_intro())
    options = {round(100 * o["t"]): o for o in B["options"]}
    default = round(100 * B["threshold"])
    watch = st.select_slider("Cảnh báo khi xác suất từ", list(options), default, format_func="{}%".format, key="watch")
    st.html(ui.tradeoff(options[watch], options[default], B["n_val"]))
    return with_threshold(B, options[watch]["t"])


st.html(ui.CSS)
left, right = st.columns([1, 2.6])
with left, st.container(key="result"):
    title = st.container()
    st.pills("Hồ sơ mẫu", list(PRESETS), key="preset", on_change=apply_preset)
    summary = st.container()
with right, st.container(key="detail"):
    alert = st.container()
    tab_compare, tab_advice, tab_sim, tab_form, tab_watch = st.tabs(["So sánh", "Nên làm gì", "Nếu thay đổi", "Thông tin sinh viên", "Ngưỡng cảnh báo"])
    foot = st.container()

# Hai tab cuối chứa ô nhập nên phải đọc trước, vì mọi phần còn lại đều tính từ đó.
with tab_form:
    v = student_form()
with tab_watch:
    M = threshold_form()
title.html(ui.header(v["code_module"]))
foot.html(ui.footer(B["risk_name"], B["val_auc"], B["score_name"]))

errors = validate(v)
if errors:
    alert.error("Dữ liệu nhập chưa hợp lý, hãy sửa ở tab **Thông tin sinh viên**:\n\n" + "\n".join(f"- {e}" for e in errors))
    summary.html(ui.message("Chưa thể dự đoán vì số liệu nhập mâu thuẫn nhau."))
    st.stop()

row, ref = build_row(v), B["reference"][v["code_module"]]
out = predict(M, C, row)
note = "Chưa có bài được chấm, độ tin cậy thấp" if v["n_submitted"] == 0 else f"Trung bình các bài còn lại, sai số khoảng {B['score_mae']:.0f} điểm"
summary.html(ui.result(out, verdict(row, out), note, M["threshold"], M["high"]))
with tab_compare:
    st.html(ui.bars(compare(row, ref)))
    st.html(ui.groups(list(C["profile"]["ty_le_nguy_co"].items()), out["group"]))
tab_advice.html(ui.advice(advise(row, out, ref)))
tab_sim.html(ui.simulation(what_if(M, C, v, out), out["at_risk"], M["threshold"], M["high"]))
