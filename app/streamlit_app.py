"""Demo: cảnh báo sớm kết quả học tập tại ngày 90 của khóa học.

Chạy:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.student_view import show_test  # noqa: E402
from src import demo_ui as ui  # noqa: E402
from src.config import MODELS  # noqa: E402
from src.demo import (ADVISOR, CLICK_COLS, FIELDS, LIMITS, PRESETS, ROLES, STUDENT, UNKNOWN, advise, build_row, compare, from_form,  # noqa: E402
                      load_bundle, note, per_hundred, predict, validate, verdict, what_if, with_threshold)
from src.preprocess import ORDINAL  # noqa: E402

st.set_page_config(page_title="Cảnh báo sớm kết quả học tập", page_icon="🎓", layout="wide")


@st.cache_resource
def cached_models(version):
    """Nạp lại mô hình khi thời gian cập nhật của một trong hai tệp thay đổi."""
    return load_bundle()


try:
    version = tuple((path.name, path.stat().st_mtime_ns) for path in sorted(MODELS.glob("*.joblib")))
    bundle, clusters = cached_models(version)
except FileNotFoundError:
    st.error("Chưa có mô hình. Hãy chạy `python scripts/run_notebooks.py` trước.")
    st.stop()

st.html(ui.CSS)
mode = st.radio("Nguồn dữ liệu", ["Hồ sơ mẫu / Nhập tay", "Sinh viên tập Test"], horizontal=True, key="source")
if mode == "Sinh viên tập Test":
    show_test(bundle, clusters)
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
THRESHOLDS = {round(100 * option["t"]): option for option in bundle["options"]}
DEFAULT_PERCENT = round(100 * bundle["threshold"])
QUICK_THRESHOLDS = {
    30: "🛡️ Ưu tiên không bỏ sót (30%)",
    DEFAULT_PERCENT: f"⚖️ Cân bằng – Mặc định ({DEFAULT_PERCENT}%)",
    54: "🎯 Ưu tiên độ chính xác (54%)",
}

state = st.session_state
for k, x in {"base": "Đang chững lại", "who": "Tất cả", "guide": False, "planned": set(), "jumps": 0}.items():
    state.setdefault(k, x)

# Khi đổi nguồn hoặc mở lại tab, Streamlit có thể tạo lại các ô nhập.
# Dùng cùng một hồ sơ cho dự đoán và giá trị ban đầu của từng ô.
previous = state.get("manual", PRESETS[state.base] | {"watch": DEFAULT_PERCENT})
form = {k: state.get(k, default) for k, default in previous.items()}
state.manual = form
threshold_percent = form["watch"]
copy_button = st.components.v2.component("copy_note", html=ui.COPY_HTML, css=ui.COPY_CSS, js=ui.COPY_JS)


def load_preset(name):
    """Đưa cả 30 ô về hồ sơ mẫu; kế hoạch đã tick thuộc về hồ sơ cũ nên bỏ đi."""
    state.update(PRESETS[name], base=name, planned=set())


def apply_scenario(new):
    state.update({k: int(x) for k, x in new.items()})


def put(key, value):
    state[key] = value


def go(tab):
    state.tab = tab
    state.jumps += 1
    state.jumping = True


def toggle_plan(title):
    state.planned = state.planned ^ {title}


def number(col, key, label, **kw):
    lo, hi = LIMITS[key]
    col.number_input(label, lo, hi, value=form[key], key=key, **kw)


def choice(col, key, label, options, names=str, **kw):
    col.selectbox(label, options, index=options.index(form[key]), key=key, format_func=names, **kw)


def advice_tab(items):
    with st.container(key="tools_advice", horizontal=True, vertical_alignment="center"):
        st.html(ui.heading("Nên làm gì tiếp theo?", "Việc cần ưu tiên nằm trên cùng. Tick những việc sẽ đưa vào kế hoạch hỗ trợ."))
        copy_button(data=note(profile, prediction, items, active_bundle["threshold"], state.planned), key="copy", width="content")
    with st.container(key="roles", horizontal=True, gap="small"):
        for name in WHO:
            st.button(name, key=f"who_{name}", type="primary" if state.who == name else "secondary", on_click=put, args=("who", name))
    shown = [i for i in items if WHO[state.who] & set(ROLES[i[1]][1])]
    for i, (level, title, text) in enumerate(shown):
        with st.container(key=f"tile_todo_{i}", gap="xsmall"):
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                state[f"todo_{title}"] = title in state.planned
                st.checkbox(title, key=f"todo_{title}", on_change=toggle_plan, args=(title,))
                st.html(ui.advice_tags(level, ROLES[title][0]), width="content")
            st.html(ui.text(text, 28))
    if not shown:
        st.html(ui.text("Hiện không có việc nào dành cho nhóm này."))


def simulation_tab(items):
    watch, high = active_bundle["threshold"], active_bundle["high"]
    with st.container(key="tools_sim"):
        st.html(ui.heading("Nếu cải thiện thì sao?" if prediction["at_risk"] else "Điều gì có thể làm nguy cơ tăng?",
                           f"Mô hình chấm lại hồ sơ sau khi thay đổi từng mục. Bên trái vạch đứng ({watch:.0%}) là vùng nguy cơ thấp."))
    for i, q in enumerate(items):
        with st.container(key=f"tile_sim_{i}", gap=None):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.html(ui.scenario(q["name"], q["how"], q["risk"], prediction["risk"], watch, high))
                if q["new"]:
                    st.button("Thử áp dụng", key=f"apply_{i}", on_click=apply_scenario, args=(q["new"],), help="Đưa thay đổi này vào hồ sơ. Bấm ↺ Đặt lại để quay về hồ sơ mẫu.")
            st.html(ui.scenario_bar(q["risk"], watch, high))
    if len(items) == 1:
        st.html(ui.text("Các chỉ số đã ngang nhóm sinh viên đạt nên không có mục nào để mô phỏng. Nên trao đổi trực tiếp để tìm nguyên nhân ngoài dữ liệu."
                        if prediction["at_risk"] else "Chưa có hoạt động nào để mô phỏng."))
    st.html(ui.text("Đây là ước tính theo tương quan trong dữ liệu lịch sử, không phải cam kết chắc chắn về kết quả của từng sinh viên."))


def student_tab():
    with st.container(horizontal=True, vertical_alignment="center"):
        st.html(ui.heading(f"Thông tin chi tiết sinh viên ({len(FIELDS)} chỉ số OULAD)", "Thay đổi bất kỳ thông số nào để cập nhật ngay đồng hồ dự báo."))
        st.button("↺ Khôi phục mẫu gốc", key="restore", on_click=load_preset, args=(state.base,))
    no_submissions = form["n_submitted"] == 0
    with st.container(key="tile_form_1"):
        st.html(ui.card_title("📝 1. Bài đánh giá (6 chỉ số)", f"Đã nộp {submitted} bài" + ("" if no_submissions else f" • Trễ TB: {form['mean_delay']} ngày")))
        a, b, c = st.columns(3)
        number(a, "n_due", "Số bài đã đến hạn (1–6)")
        number(b, "n_submitted", "Số bài đã nộp (0–6)")
        number(c, "n_banked", "Bài chuyển điểm từ lần trước")
        number(a, "early_score_mean", "Điểm trung bình (0–100)", disabled=no_submissions)
        number(b, "early_score_min", "Điểm thấp nhất (0–100)", disabled=no_submissions)
        number(c, "mean_delay", "Nộp trễ TB (ngày, âm = sớm)", disabled=no_submissions)
    with st.container(key="tile_form_2"):
        st.html(ui.card_title("💻 2. Hoạt động trực tuyến (5 chỉ số)", f"Truy cập {form['active_days']} ngày • Vắng {form['days_since_last_active']} ngày"))
        a, b, c = st.columns(3)
        number(a, "active_days", "Số ngày có truy cập (0–116)")
        number(b, "days_since_last_active", "Số ngày từ lần truy cập cuối")
        number(c, "n_sites", "Số học liệu đã mở (0–400)")
        number(a, "clicks_last_28d", "Lượt nhấp 28 ngày gần đây")
        number(b, "clicks_before_start", "Lượt nhấp trước khai giảng")
    with st.container(key="tile_form_3"):
        st.html(ui.card_title("📚 3. Lượt nhấp theo loại học liệu (8 chỉ số, cộng dồn đến ngày 90)", f"Tổng: {ui.thousands(sum(form[k] for k in CLICK_COLS))} lượt"))
        cols = st.columns(4)
        for i, k in enumerate(CLICK_COLS):
            number(cols[i % 4], k, CLICK_VI[k])
    with st.container(key="tile_form_4"):
        st.html(ui.card_title("👤 4. Thông tin chung (11 chỉ số)", f"Môn {form['code_module']} • Kỳ {TERM_VI[form['module_presentation_length']]}"))
        a, b, c = st.columns(3)
        choice(a, "code_module", "Môn học (mã OULAD)", list(bundle["reference"]))
        choice(b, "module_presentation_length", "Kỳ khai giảng", list(TERM_VI), TERM_VI.get)
        choice(c, "highest_education", "Trình độ đầu vào", ORDINAL["highest_education"], EDU_VI.get)
        choice(a, "age_band", "Nhóm tuổi", ORDINAL["age_band"], AGE_VI.get)
        number(b, "studied_credits", "Tổng tín chỉ đang học", step=10)
        number(c, "num_of_prev_attempts", "Số lần đã học môn này")
        number(a, "days_registered", "Đăng ký trước khai giảng (ngày)")
        choice(b, "region", "Vùng cư trú", bundle["regions"])
        choice(c, "imd_band", "Nhóm IMD của nơi ở", [UNKNOWN, *ORDINAL["imd_band"]], help="0-10% là nơi khó khăn nhất, 90-100% là ít khó khăn nhất.")
        choice(a, "gender", "Giới tính", ["F", "M"], {"F": "Nữ", "M": "Nam"}.get)
        st.checkbox("Có khai báo khuyết tật", value=form["disability"], key="disability")


def threshold_tab():
    with st.container(key="tools_watch"):
        st.html(ui.heading("Cảnh báo từ mức nào?", "Hạ ngưỡng giúp ít bỏ sót hơn nhưng báo nhầm nhiều hơn. Chọn theo số sinh viên mà cố vấn có thể liên hệ."))
        with st.container(horizontal=True, gap="small"):
            for t, label in QUICK_THRESHOLDS.items():
                st.button(label, key=f"quick_{t}", type="primary" if threshold_percent == t else "secondary", on_click=put, args=("watch", t))
    with st.container(key="tile_slider", gap="xsmall"):
        st.html(ui.watch_title(threshold_percent / 100))
        st.select_slider("Cảnh báo khi xác suất từ", list(THRESHOLDS), value=threshold_percent, format_func="{}%".format, key="watch", label_visibility="collapsed")
        st.html(ui.watch_scale(min(THRESHOLDS) / 100, bundle["threshold"], max(THRESHOLDS) / 100))
    st.html(ui.tradeoff(THRESHOLDS[threshold_percent], THRESHOLDS[DEFAULT_PERCENT], bundle["n_val"]))
    st.html(ui.hundred(per_hundred(THRESHOLDS[threshold_percent]), bundle["n_val"]))


# Áp dụng ngưỡng riêng của hồ sơ nhập tay, giữ nguyên ngưỡng đã chốt cho tập Test.
profile = from_form(form)
active_bundle = with_threshold(bundle, THRESHOLDS[threshold_percent]["t"])
errors = validate(profile)
custom = any(form[k] != x for k, x in PRESETS[state.base].items())
submitted = f"{form['n_submitted'] + form['n_banked']}/{form['n_due']}"

with st.container(key="header", horizontal=True, vertical_alignment="center"):
    with st.container(key="context"):
        st.html(ui.header(profile["code_module"], TERM_VI[form["module_presentation_length"]], active_bundle["threshold"], custom))
    with st.container(key="controls", horizontal=True, vertical_alignment="center", gap="small", width="content"):
        with st.container(key="presets", horizontal=True, gap="xxsmall", width="content"):
            for name in PRESETS:
                st.button(f"{ICONS[name]} {name}", key=f"preset_{name}", type="primary" if name == state.base and not custom else "secondary", on_click=load_preset, args=(name,))
        st.button("↺ Đặt lại", key="reset", on_click=load_preset, args=(state.base,), help=f"Đưa mọi ô về hồ sơ mẫu “{state.base}”.")
        st.button("🔍 Ẩn số chú thích" if state.guide else "🔍 Bật số chú thích", key="guide_button", on_click=put, args=("guide", not state.guide))
if state.guide:
    st.html(ui.guide())

if not errors:
    row = build_row(profile)
    reference = bundle["reference"][profile["code_module"]]
    prediction = predict(active_bundle, clusters, row)
    group_risk = clusters["profile"]["ty_le_nguy_co"]

left, right = st.columns([4, 8])
with left, st.container(key="forecast", gap="small"):
    if errors:
        st.html(ui.forecast())
        st.html(ui.message("Chưa thể dự đoán vì số liệu nhập mâu thuẫn nhau."))
    else:
        st.html(ui.forecast(prediction["level"]))
        absent = "chưa truy cập" if row["total_clicks"].item() == 0 else f"{form['days_since_last_active']} ngày"
        chips = [("Bài nộp", submitted), ("Điểm TB", str(form["early_score_mean"]) if form["n_submitted"] else "–"),
                 ("Ngày học", f"{form['active_days']} ngày"), ("Vắng mặt", absent)]
        score_note = f"MAE Validation ≈ {bundle['score_mae']:.0f} điểm" if form["n_submitted"] else "Chưa có bài chấm, độ tin cậy thấp"
        st.html(ui.result(prediction, verdict(row, prediction), score_note, group_risk[prediction["group"]],
                          chips, active_bundle["threshold"], active_bundle["high"]))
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
            st.html(ui.bars(compare(row, reference)))
            st.html(ui.groups(list(group_risk.items()), prediction["group"]))
        with tab_advice:
            advice_tab(advise(row, prediction, reference))
        with tab_sim:
            simulation_tab(what_if(active_bundle, clusters, profile, prediction))
    st.html(ui.footer(bundle["risk_name"], bundle["val_auc"], bundle["score_name"], bundle["n_val"]))
if state.pop("jumping", False):
    st.html(ui.scroll_to_detail(state.jumps), unsafe_allow_javascript=True)
