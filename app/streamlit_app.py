"""Demo: cảnh báo sớm kết quả học tập tại ngày 90 của khóa học.

Chạy:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.demo import CLICK_COLS, PRESETS, advise, build_row, load_bundle, predict, validate  # noqa: E402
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
for k, v in {"preset": DEFAULT, **PRESETS[DEFAULT]}.items():
    st.session_state.setdefault(k, v)


def apply_preset():
    if st.session_state.preset:
        st.session_state.update(PRESETS[st.session_state.preset])


st.title("Cảnh báo sớm kết quả học tập")
st.caption("Nhập tình hình của sinh viên tính đến hết ngày 90 của khóa học. Mô hình huấn luyện trên dữ liệu OULAD (The Open University, 2013–2014).")

left, right = st.columns([1.15, 1], gap="large")

with left:
    st.pills("Hồ sơ mẫu", list(PRESETS), key="preset", on_change=apply_preset)
    tab1, tab2, tab3 = st.tabs(["Bài đánh giá", "Hoạt động trực tuyến", "Thông tin chung"])
    v = {}
    with tab3:
        a, b = st.columns(2)
        v["code_module"] = a.selectbox("Môn học (mã OULAD)", list(B["reference"]), index=1)
        v["module_presentation_length"] = float(b.selectbox("Kỳ khai giảng", [268, 241], format_func=lambda x: "Tháng 10" if x == 268 else "Tháng 2"))
        v["highest_education"] = a.selectbox("Trình độ đầu vào", ORDINAL["highest_education"], index=2, format_func=EDU_VI.get)
        v["age_band"] = b.selectbox("Nhóm tuổi", ORDINAL["age_band"], format_func=AGE_VI.get)
        v["studied_credits"] = float(a.number_input("Tổng tín chỉ đang học", 30, 655, 60, 10))
        v["num_of_prev_attempts"] = float(b.number_input("Số lần đã học môn này", 0, 6, 0))
        v["date_registration"] = -float(a.number_input("Đăng ký trước khai giảng (ngày)", 0, 320, 50))
        v["region"] = b.selectbox("Vùng cư trú", B["regions"])
        v["imd_band"] = a.selectbox("Nhóm IMD của nơi ở", [None, *ORDINAL["imd_band"]], format_func=lambda x: "Không rõ" if x is None else x, help="0-10% là nơi khó khăn nhất, 90-100% là ít khó khăn nhất.")
        v["gender"] = b.selectbox("Giới tính", ["F", "M"], format_func={"F": "Nữ", "M": "Nam"}.get)
        v["disability"] = "Y" if st.checkbox("Có khai báo khuyết tật") else "N"
    with tab1:
        a, b = st.columns(2)
        v["n_due"] = float(a.number_input("Số bài đã đến hạn", 1, 6, 3))
        v["n_submitted"] = float(b.number_input("Số bài đã nộp", 0, 6, key="n_submitted"))
        off = v["n_submitted"] == 0
        v["early_score_mean"] = float(a.slider("Điểm trung bình các bài đã nộp", 0, 100, key="mean_", disabled=off))
        v["early_score_min"] = float(b.slider("Điểm thấp nhất", 0, 100, key="min_", disabled=off))
        v["mean_delay"] = float(a.number_input("Nộp trễ trung bình (ngày, âm = nộp sớm)", -60, 60, key="delay", disabled=off))
        v["n_banked"] = float(b.number_input("Số bài chuyển điểm từ lần học trước", 0, 6, 0))
    with tab2:
        a, b = st.columns(2)
        v["active_days"] = float(a.number_input("Số ngày có truy cập", 0, 116, key="active_days"))
        v["days_since_last_active"] = float(b.number_input("Số ngày kể từ lần truy cập cuối", 0, 120, key="days_since_last_active"))
        v["n_sites"] = float(a.number_input("Số học liệu khác nhau đã mở", 0, 400, key="n_sites"))
        v["clicks_last_28d"] = float(b.number_input("Lượt nhấp 28 ngày gần đây", 0, 10000, key="clicks_last_28d"))
        v["clicks_before_start"] = float(a.number_input("Lượt nhấp trước khai giảng", 0, 10000, key="clicks_before_start"))
        st.markdown("**Lượt nhấp theo loại học liệu (cộng dồn)**")
        cols = st.columns(4)
        for i, c in enumerate(CLICK_COLS):
            v[c] = float(cols[i % 4].number_input(CLICK_VI[c], 0, 20000, key=c))

with right:
    errors = validate(v)
    if errors:
        st.error("Dữ liệu nhập chưa hợp lý:\n\n" + "\n".join(f"- {e}" for e in errors))
        st.stop()
    row = build_row(v)
    out = predict(B, C, row)
    icon, box = {"Cao": ("🔴", st.error), "Cần theo dõi": ("🟠", st.warning), "Thấp": ("🟢", st.success)}[out["level"]]
    box(f"{icon} **Nguy cơ rớt hoặc bỏ học: {out['level']}**")
    a, b = st.columns(2)
    a.metric("Xác suất nguy cơ", "> 99%" if out["risk"] > 0.99 else "< 1%" if out["risk"] < 0.01 else f"{out['risk']:.0%}", help=f"Ngưỡng cảnh báo {B['threshold']:.0%}, ngưỡng cao {B['high']:.0%}.")
    b.metric("Điểm dự đoán", f"{out['score']:.0f} / 100", help=f"Điểm trung bình các bài còn lại. Sai số tuyệt đối trung bình trên Validation: {B['score_mae']:.1f} điểm.")
    st.progress(out["risk"])
    if off:
        st.caption("Chưa có bài nào được chấm nên điểm dự đoán chỉ xoay quanh mức trung bình chung, độ tin cậy thấp.")
    elif out["at_risk"]:
        st.caption("Điểm dự đoán giả định sinh viên tiếp tục nộp bài. Với sinh viên có nguy cơ, hãy ưu tiên cảnh báo hơn con số này.")

    prof = C["profile"].loc[out["group"]]
    st.subheader(f"Nhóm: {out['group'].lower()}")
    st.write(f"Nhóm này thường có khoảng **{prof.total_clicks:.0f}** lượt nhấp và **{prof.active_days:.0f}** ngày hoạt động tính đến ngày 90; "
             f"**{prof.ty_le_nguy_co:.0%}** sinh viên trong nhóm rớt hoặc bỏ học.")

    st.subheader("Đề xuất hỗ trợ")
    for level, title, text in advise(row, out, B["reference"][v["code_module"]]):
        tag = {1: " · ưu tiên cao", 2: " · nên làm", 3: " · cân nhắc"}.get(level, "")
        st.markdown(f"**{title}**{tag}  \n{text}")

    st.caption(f"Mô hình nguy cơ: {B['risk_name']} (ROC-AUC Validation {B['val_auc']:.2f}). Mô hình điểm: {B['score_name']}. "
               "Kết quả là tương quan thống kê, chỉ dùng để gợi ý hỗ trợ, không thay cho đánh giá của giảng viên.")
