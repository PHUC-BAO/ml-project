"""Demo: cảnh báo sớm kết quả học tập tại ngày 90 của khóa học.

Chạy:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.student_view import show_test
from src import demo_ui as ui  # noqa: E402
from src.demo import (ADVISOR, CLICK_COLS, FIELDS, LIMITS, PRESETS, ROLES, STUDENT, UNKNOWN, advise, build_row, compare, from_form,  # noqa: E402
                      load_bundle, note, per_hundred, predict, validate, verdict, what_if, with_threshold)
from src.preprocess import ORDINAL  # noqa: E402

st.set_page_config(page_title="Cảnh báo sớm kết quả học tập", page_icon="🎓", layout="wide")


@st.cache_resource
def bundle(version):
    return load_bundle()


try:
    from src.config import MODELS, PROCESSED
    files = list(MODELS.glob("*.joblib")) + list(PROCESSED.glob("*"))
    B, C = bundle(tuple((f.name, f.stat().st_mtime_ns) for f in files))
except FileNotFoundError:
    st.error("Chưa có mô hình. Hãy chạy `python scripts/run_notebooks.py` trước.")
    st.stop()

mode = st.radio("Nguồn dữ liệu", ["Hồ sơ mẫu / Nhập tay", "Sinh viên tập Test"], horizontal=True)
if mode == "Sinh viên tập Test":
    show_test(B, C)
    st.stop()

CLICK_VI = {"clicks_oucontent": "Nội dung bài học", "clicks_forumng": "Diễn đàn", "clicks_homepage": "Trang chủ môn học",
            "clicks_subpage": "Trang con", "clicks_resource": "Tài liệu", "clicks_url": "Liên kết ngoài",
            "clicks_quiz": "Bài trắc nghiệm", "clicks_other": "Khác"}
EDU_VI = {"No Formal quals": "Chưa có bằng cấp", "Lower Than A Level": "Dưới A Level", "A Level or Equivalent": "A Level hoặc tương đương",
          "HE Qualification": "Có chứng chỉ đại học", "Post Graduate Qualification": "Sau đại học"}
AGE_VI = {"0-35": "Dưới 35", "35-55": "35–55", "55<=": "Từ 55"}
TERM_VI = {268: "Tháng 10", 241: "Tháng 2"}
ICONS = dict(zip(PRESETS, "🟢🟠🔴"))
TABS = ["📊 Đối chiếu", "🎯 Khuyến nghị", "🧪 Mô phỏng thay đổi", "📝 Hồ sơ sinh viên", "⚙️ Ngưỡng cảnh báo"]
WHO = {"Tất cả": {ADVISOR, STUDENT}, "👩‍🏫 Cố vấn / Giảng viên": {ADVISOR}, "🧑‍🎓 Sinh viên": {STUDENT}}
WATCH = {round(100 * o["t"]): o for o in B["options"]}
DEFAULT_WATCH = round(100 * B["threshold"])
QUICK = {30: "🛡️ Ưu tiên không bỏ sót (30%)", DEFAULT_WATCH: f"⚖️ Cân bằng – Mặc định ({DEFAULT_WATCH}%)", 54: "🎯 Ưu tiên độ chính xác (54%)"}

# Mọi ô nhập lấy giá trị từ session_state (khóa trùng tên trong FIELDS), nên có thể tính kết quả trước khi vẽ các ô.
S = st.session_state
for k, x in {"base": "Đang chững lại", "watch": DEFAULT_WATCH, "who": "Tất cả", "guide": False, "planned": set(), "jumps": 0, **PRESETS["Đang chững lại"]}.items():
    S.setdefault(k, x)
copy_button = st.components.v2.component("copy_note", html=ui.COPY_HTML, css=ui.COPY_CSS, js=ui.COPY_JS)


def load_preset(name):
    """Đưa cả 30 ô về hồ sơ mẫu; kế hoạch đã tick thuộc về hồ sơ cũ nên bỏ đi."""
    S.update(PRESETS[name], base=name, planned=set())


def apply_scenario(new):
    S.update({k: int(x) for k, x in new.items()})


def put(key, value):
    S[key] = value


def go(tab):
    S.tab = tab
    S.jumps += 1
    S.jumping = True


def toggle_plan(title):
    S.planned = S.planned ^ {title}


def number(col, key, label, **kw):
    lo, hi = LIMITS[key]
    col.number_input(label, lo, hi, key=key, **kw)


def choice(col, key, label, options, names=str, **kw):
    col.selectbox(label, options, key=key, format_func=names, **kw)


def advice_tab(items):
    with st.container(key="tools_advice", horizontal=True, vertical_alignment="center"):
        st.html(ui.heading("Nên làm gì tiếp theo?", "Việc cần ưu tiên nằm trên cùng. Tick những việc sẽ đưa vào kế hoạch hỗ trợ."))
        copy_button(data=note(v, out, items, M["threshold"], S.planned), key="copy", width="content")
    with st.container(key="roles", horizontal=True, gap="small"):
        for name in WHO:
            st.button(name, key=f"who_{name}", type="primary" if S.who == name else "secondary", on_click=put, args=("who", name))
    shown = [i for i in items if WHO[S.who] & set(ROLES[i[1]][1])]
    for i, (level, title, text) in enumerate(shown):
        with st.container(key=f"tile_todo_{i}", gap="xsmall"):
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                S[f"todo_{title}"] = title in S.planned
                st.checkbox(title, key=f"todo_{title}", on_change=toggle_plan, args=(title,))
                st.html(ui.advice_tags(level, ROLES[title][0]), width="content")
            st.html(ui.text(text, 28))
    if not shown:
        st.html(ui.text("Hiện không có việc nào dành cho nhóm này."))


def simulation_tab(items):
    watch, high = M["threshold"], M["high"]
    with st.container(key="tools_sim"):
        st.html(ui.heading("Nếu cải thiện thì sao?" if out["at_risk"] else "Điều gì có thể làm nguy cơ tăng?",
                           f"Mô hình chấm lại hồ sơ sau khi thay đổi từng mục. Bên trái vạch đứng ({watch:.0%}) là vùng nguy cơ thấp."))
    for i, q in enumerate(items):
        with st.container(key=f"tile_sim_{i}", gap=None):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.html(ui.scenario(q["name"], q["how"], q["risk"], out["risk"], watch, high))
                if q["new"]:
                    st.button("Thử áp dụng", key=f"apply_{i}", on_click=apply_scenario, args=(q["new"],), help="Đưa thay đổi này vào hồ sơ. Bấm ↺ Đặt lại để quay về hồ sơ mẫu.")
            st.html(ui.scenario_bar(q["risk"], watch, high))
    if len(items) == 1:
        st.html(ui.text("Các chỉ số đã ngang nhóm sinh viên đạt nên không có mục nào để mô phỏng. Nên trao đổi trực tiếp để tìm nguyên nhân ngoài dữ liệu."
                        if out["at_risk"] else "Chưa có hoạt động nào để mô phỏng."))
    st.html(ui.text("Đây là ước tính theo tương quan trong dữ liệu lịch sử, không phải cam kết chắc chắn về kết quả của từng sinh viên."))


def student_tab():
    with st.container(horizontal=True, vertical_alignment="center"):
        st.html(ui.heading(f"Thông tin chi tiết sinh viên ({len(FIELDS)} chỉ số OULAD)", "Thay đổi bất kỳ thông số nào để cập nhật ngay đồng hồ dự báo."))
        st.button("↺ Khôi phục mẫu gốc", key="restore", on_click=load_preset, args=(S.base,))
    off = S.n_submitted == 0
    with st.container(key="tile_form_1"):
        st.html(ui.card_title("📝 1. Bài đánh giá (6 chỉ số)", f"Đã nộp {S.n_submitted + S.n_banked}/{S.n_due} bài" + ("" if off else f" • Trễ TB: {S.mean_delay} ngày")))
        a, b, c = st.columns(3)
        number(a, "n_due", "Số bài đã đến hạn (1–6)")
        number(b, "n_submitted", "Số bài đã nộp (0–6)")
        number(c, "n_banked", "Bài chuyển điểm từ lần trước")
        number(a, "early_score_mean", "Điểm trung bình (0–100)", disabled=off)
        number(b, "early_score_min", "Điểm thấp nhất (0–100)", disabled=off)
        number(c, "mean_delay", "Nộp trễ TB (ngày, âm = sớm)", disabled=off)
    with st.container(key="tile_form_2"):
        st.html(ui.card_title("💻 2. Hoạt động trực tuyến (5 chỉ số)", f"Truy cập {S.active_days} ngày • Vắng {S.days_since_last_active} ngày"))
        a, b, c = st.columns(3)
        number(a, "active_days", "Số ngày có truy cập (0–116)")
        number(b, "days_since_last_active", "Số ngày từ lần truy cập cuối")
        number(c, "n_sites", "Số học liệu đã mở (0–400)")
        number(a, "clicks_last_28d", "Lượt nhấp 28 ngày gần đây")
        number(b, "clicks_before_start", "Lượt nhấp trước khai giảng")
    with st.container(key="tile_form_3"):
        st.html(ui.card_title("📚 3. Lượt nhấp theo loại học liệu (8 chỉ số, cộng dồn đến ngày 90)", f"Tổng: {ui.thousands(sum(S[k] for k in CLICK_COLS))} lượt"))
        cols = st.columns(4)
        for i, k in enumerate(CLICK_COLS):
            number(cols[i % 4], k, CLICK_VI[k])
    with st.container(key="tile_form_4"):
        st.html(ui.card_title("👤 4. Thông tin chung (11 chỉ số)", f"Môn {S.code_module} • Kỳ {TERM_VI[S.module_presentation_length]}"))
        a, b, c = st.columns(3)
        choice(a, "code_module", "Môn học (mã OULAD)", list(B["reference"]))
        choice(b, "module_presentation_length", "Kỳ khai giảng", list(TERM_VI), TERM_VI.get)
        choice(c, "highest_education", "Trình độ đầu vào", ORDINAL["highest_education"], EDU_VI.get)
        choice(a, "age_band", "Nhóm tuổi", ORDINAL["age_band"], AGE_VI.get)
        number(b, "studied_credits", "Tổng tín chỉ đang học", step=10)
        number(c, "num_of_prev_attempts", "Số lần đã học môn này")
        number(a, "days_registered", "Đăng ký trước khai giảng (ngày)")
        choice(b, "region", "Vùng cư trú", B["regions"])
        choice(c, "imd_band", "Nhóm IMD của nơi ở", [UNKNOWN, *ORDINAL["imd_band"]], help="0-10% là nơi khó khăn nhất, 90-100% là ít khó khăn nhất.")
        choice(a, "gender", "Giới tính", ["F", "M"], {"F": "Nữ", "M": "Nam"}.get)
        st.checkbox("Có khai báo khuyết tật", key="disability")


def threshold_tab():
    with st.container(key="tools_watch"):
        st.html(ui.heading("Cảnh báo từ mức nào?", "Hạ ngưỡng giúp ít bỏ sót hơn nhưng báo nhầm nhiều hơn. Chọn theo số sinh viên mà cố vấn có thể liên hệ."))
        with st.container(horizontal=True, gap="small"):
            for t, label in QUICK.items():
                st.button(label, key=f"quick_{t}", type="primary" if S.watch == t else "secondary", on_click=put, args=("watch", t))
    with st.container(key="tile_slider", gap="xsmall"):
        st.html(ui.watch_title(S.watch / 100))
        st.select_slider("Cảnh báo khi xác suất từ", list(WATCH), format_func="{}%".format, key="watch", label_visibility="collapsed")
        st.html(ui.watch_scale(min(WATCH) / 100, B["threshold"], max(WATCH) / 100))
    st.html(ui.tradeoff(WATCH[S.watch], WATCH[DEFAULT_WATCH], B["n_val"]))
    st.html(ui.hundred(per_hundred(WATCH[S.watch]), B["n_val"]))


v, M = from_form(S), with_threshold(B, WATCH[S.watch]["t"])
errors = validate(v)
custom = any(S[k] != x for k, x in PRESETS[S.base].items())

st.html(ui.CSS)
with st.container(key="header", horizontal=True, vertical_alignment="center"):
    with st.container(key="context"):
        st.html(ui.header(v["code_module"], TERM_VI[S.module_presentation_length], M["threshold"], custom))
    with st.container(key="controls", horizontal=True, vertical_alignment="center", gap="small", width="content"):
        with st.container(key="presets", horizontal=True, gap="xxsmall", width="content"):
            for name in PRESETS:
                st.button(f"{ICONS[name]} {name}", key=f"preset_{name}", type="primary" if name == S.base and not custom else "secondary", on_click=load_preset, args=(name,))
        st.button("↺ Đặt lại", key="reset", on_click=load_preset, args=(S.base,), help=f"Đưa mọi ô về hồ sơ mẫu “{S.base}”.")
        st.button("🔍 Ẩn số chú thích" if S.guide else "🔍 Bật số chú thích", key="guide_button", on_click=put, args=("guide", not S.guide))
if S.guide:
    st.html(ui.guide())

if not errors:
    row, ref = build_row(v), B["reference"][v["code_module"]]
    out = predict(M, C, row)
left, right = st.columns([4, 8])
with left, st.container(key="forecast", gap="small"):
    if errors:
        st.html(ui.forecast())
        st.html(ui.message("Chưa thể dự đoán vì số liệu nhập mâu thuẫn nhau."))
    else:
        st.html(ui.forecast(out["level"]))
        absent = "chưa truy cập" if row["total_clicks"].item() == 0 else f"{S.days_since_last_active} ngày"
        chips = [("Bài nộp", f"{S.n_submitted + S.n_banked}/{S.n_due}"), ("Điểm TB", f"{S.early_score_mean}" if S.n_submitted else "–"),
                 ("Ngày học", f"{S.active_days} ngày"), ("Vắng mặt", absent)]
        score_note = f"MAE Validation ≈ {B['score_mae']:.0f} điểm" if S.n_submitted else "Chưa có bài chấm, độ tin cậy thấp"
        st.html(ui.result(out, verdict(row, out), score_note, C["profile"]["ty_le_nguy_co"][out["group"]], chips, M["threshold"], M["high"]))
    with st.container(key="shortcuts", horizontal=True, gap="small"):
        st.button("🎯 Việc cần làm →", key="go_advice", on_click=go, args=(TABS[1],), width="stretch")
        st.button("📝 Sửa hồ sơ →", key="go_form", on_click=go, args=(TABS[3],), width="stretch")

with right, st.container(key="detail"):
    if errors:
        st.error("Dữ liệu nhập chưa hợp lý, hãy sửa ở tab **Hồ sơ sinh viên** hoặc bấm **↺ Đặt lại**:\n\n" + "\n".join(f"- {e}" for e in errors))
    tab_compare, tab_advice, tab_sim, tab_form, tab_watch = st.tabs(TABS, key="tab", on_change="rerun")
    with tab_form:
        student_tab()
    with tab_watch:
        threshold_tab()
    if errors:
        for tab in (tab_compare, tab_advice, tab_sim):
            tab.html(ui.text("Phần này hiện lại khi số liệu nhập hợp lý."))
    else:
        with tab_compare:
            st.html(ui.heading("Khác sinh viên đạt môn ở đâu?", "Đối chiếu trực tiếp với mức trung vị (vạch đứng màu xanh đậm) của những sinh viên đã đạt môn này."))
            st.html(ui.bars(compare(row, ref)))
            st.html(ui.groups(list(C["profile"]["ty_le_nguy_co"].items()), out["group"]))
        with tab_advice:
            advice_tab(advise(row, out, ref))
        with tab_sim:
            simulation_tab(what_if(M, C, v, out))
    st.html(ui.footer(B["risk_name"], B["val_auc"], B["score_name"], B["n_val"]))
if S.pop("jumping", False):
    st.html(ui.scroll_to_detail(S.jumps), unsafe_allow_javascript=True)
