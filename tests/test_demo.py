"""Demo: kiểm tra dữ liệu nhập, dựng đặc trưng, dự đoán, đề xuất, mô phỏng và giao diện."""
import re

import numpy as np
import pytest

from src.config import MODELS, PROCESSED, ROOT
from src import demo_ui as ui
from src.demo import (ADVISOR, CLICK_COLS, FIELDS, LIMITS, PRESETS, ROLES, STUDENT, TAGS, advise, build_row, compare, from_form, load_bundle, net_score,
                      note, per_hundred, percent, predict, scenarios, validate, verdict, what_if, with_threshold)
from src.preprocess import FEATURES, load_features

pytestmark = pytest.mark.skipif(not (MODELS / "demo.joblib").exists(), reason="Chưa chạy notebook 06")
CLICK_DERIVED = ["total_clicks", "clicks_per_active_day", "submit_rate"]


def student(**kw):
    v = dict.fromkeys(CLICK_COLS, 50.0) | dict(
        code_module="BBB", module_presentation_length=268.0, highest_education="A Level or Equivalent", age_band="0-35",
        studied_credits=60.0, num_of_prev_attempts=0.0, date_registration=-50.0, region="Wales", imd_band=None, gender="F",
        disability="N", n_due=3.0, n_submitted=3.0, n_banked=0.0, early_score_mean=80.0, early_score_min=70.0, mean_delay=0.0,
        active_days=40.0, days_since_last_active=1.0, n_sites=40.0, clicks_last_28d=100.0, clicks_before_start=20.0)
    return v | kw


INACTIVE = dict.fromkeys(CLICK_COLS, 0.0) | dict(active_days=0.0, n_sites=0.0, clicks_last_28d=0.0, clicks_before_start=0.0, n_submitted=0.0)


@pytest.fixture(scope="module")
def models():
    return load_bundle()


@pytest.mark.skipif(not (PROCESSED / "features.pkl").exists(), reason="Chưa chạy notebook 01–02")
def test_row_matches_training_features():
    """Dựng lại đặc trưng từ dữ liệu thật phải cho đúng giá trị đã dùng khi huấn luyện."""
    df = load_features().sample(300, random_state=0)
    for _, r in df.iterrows():
        got = build_row(r.to_dict()).iloc[0]
        for c in CLICK_DERIVED + ["semester", "days_since_last_active"]:
            assert got[c] == pytest.approx(r[c]) if c != "semester" else got[c] == r[c], c


def test_row_has_all_features():
    assert set(FEATURES) <= set(build_row(student()).columns)


def test_active_student_safer_than_inactive(models):
    good, bad = (predict(*models, build_row(student(**k))) for k in ({}, INACTIVE))
    assert good["risk"] < 0.3 < 0.8 < bad["risk"]
    assert good["level"] == "Thấp" and bad["level"] == "Cao"
    assert bad["group_id"] == 0 and 0 <= bad["score"] <= 100


def test_net_score_by_hand():
    """Mạng 1 đầu vào, mỗi lớp 1 nơ-ron: điểm = 50 + 10·(3·relu(2·relu(x) + 1) − 2), giới hạn trong 0–100."""
    P = {"W1": [[1.0]], "b1": [0.0], "W2": [[2.0]], "b2": [1.0], "Ws": [[3.0]], "bs": [-2.0]}
    net = {"P": {k: np.array(v) for k, v in P.items()}, "mu": 50.0, "sd": 10.0}
    assert net_score(net, np.array([[-5.0], [0.0], [0.5], [9.0]])).tolist() == [60.0, 60.0, 90.0, 100.0]


def test_score_follows_grades(models):
    assert models[0]["score_name"] == "Multi-task"
    got = [predict(*models, build_row(student(early_score_mean=m, early_score_min=m - 5)))["score"] for m in (45.0, 60.0, 75.0, 90.0)]
    assert got == sorted(got) and got[-1] - got[0] > 10


def test_threshold_options(models):
    """Hạ ngưỡng thì cảnh báo nhiều hơn và bắt được nhiều hơn; ngưỡng mặc định nằm trong danh sách và cho F1 cao nhất."""
    b, opt = models[0], models[0]["options"]
    t, flagged, recall = ([o[k] for o in opt] for k in ("t", "flagged", "recall"))
    assert t == sorted(t) and t[-1] < b["high"] and b["threshold"] in t
    assert flagged == sorted(flagged, reverse=True) and recall == sorted(recall, reverse=True)
    assert all(0 < o[k] < 1 for o in opt for k in ("flagged", "precision", "recall"))


def test_threshold_changes_level_not_risk(models):
    b, c = models
    rows = [build_row(student(**k)) for k in ({}, WEAK, INACTIVE, {"n_submitted": 2.0}, {"early_score_mean": 55.0, "early_score_min": 45.0})]
    for row in rows:
        base = predict(b, c, row)
        for t in (0.2, 0.36, 0.54):
            new = predict(with_threshold(b, t), c, row)
            assert (new["risk"], new["score"], new["group"]) == (base["risk"], base["score"], base["group"])
            assert new["at_risk"] == (base["risk"] >= t) and (new["level"] == "Thấp") == (base["risk"] < t)
            assert (new["level"] == "Cao") == (base["level"] == "Cao")
    assert b["threshold"] == load_bundle()[0]["threshold"]  # bản gốc không bị sửa


@pytest.mark.parametrize("change,n", [({}, 0), (INACTIVE, 0), ({"clicks_last_28d": 1e4}, 2), ({"active_days": 0.0}, 1),
                                      ({"n_submitted": 5.0}, 1), ({"early_score_min": 90.0}, 1), ({"days_since_last_active": 40.0}, 1)])
def test_validation(change, n):
    assert len(validate(student(**change))) == n


def test_advice(models):
    def titles(**kw):
        row = build_row(student(**kw))
        return [t for _, t, _ in advise(row, predict(*models, row), models[0]["reference"]["BBB"])]
    assert "Hoàn thành các bài còn thiếu" in titles(n_submitted=1.0)
    assert "Liên hệ trực tiếp với sinh viên" in titles(**INACTIVE)
    assert "Phụ đạo kiến thức nền" in titles(early_score_mean=30.0, early_score_min=20.0)
    assert len(titles()) >= 1
    p = [a[0] for a in advise(build_row(student(**INACTIVE)), {"at_risk": True}, models[0]["reference"]["BBB"])]
    assert p == sorted(p)


WEAK = dict(n_submitted=2.0, early_score_mean=58.0, early_score_min=48.0, days_since_last_active=16.0, active_days=18.0, clicks_last_28d=15.0)


@pytest.mark.parametrize("change", [{}, WEAK, INACTIVE, {"clicks_last_28d": 380.0}, {"n_submitted": 1.0}, {"n_submitted": 0.0},
                                    {"active_days": 114.0, "n_sites": 400.0, "days_since_last_active": 20.0}, {"clicks_last_28d": 7.0, "clicks_url": 3.0}])
@pytest.mark.parametrize("module", ["AAA", "BBB", "GGG"])
def test_scenarios_are_valid_students(models, module, change):
    """Mọi hồ sơ giả định, kể cả khi gộp, phải hợp lệ và chỉ đổi các cột đã nêu; hồ sơ gốc giữ nguyên."""
    v = student(code_module=module, **change)
    before = dict(v)
    for at_risk in (True, False):
        items = scenarios(v, models[0]["reference"][module], at_risk)
        for new in [n for _, _, n in items] + [{k: x for _, _, n in items for k, x in n.items()}]:
            assert set(new) <= set(v) and validate(v | new) == []
            assert all(x == int(x) and LIMITS[k][0] <= x <= LIMITS[k][1] for k, x in new.items())  # đưa thẳng vào ô nhập được
    assert v == before


def test_what_if_uses_model(models):
    v = student(**WEAK)
    out = predict(*models, build_row(v))
    items = what_if(*models, v, out)
    assert out["at_risk"] and [i["name"] for i in items] == ["Hiện tại", "Nộp nốt bài còn thiếu", "Học lại đều đặn", "Nâng điểm trung bình", "Làm cả ba việc"]
    assert items[0]["risk"] == out["risk"]
    assert items[1]["risk"] == predict(*models, build_row(v | {"n_submitted": 3.0}))["risk"]
    below = items[-1]["risk"] < models[0]["threshold"]
    assert items[-1]["how"].startswith("Xuống dưới" if below else "Vẫn trên")


def test_what_if_for_safe_and_flagged_without_weakness(models):
    v = student()
    safe = predict(*models, build_row(v))
    assert [i["name"] for i in what_if(*models, v, safe)] == ["Hiện tại", "Bỏ lỡ 1 bài", "Nghỉ học 28 ngày", "Cả hai cùng lúc"]
    only = what_if(*models, v, safe | {"at_risk": True})  # bị cảnh báo dù mọi chỉ số đều ổn: không có gì để mô phỏng
    assert len(only) == 1 and only[0]["new"] == {}


def test_idle_scenario_removes_recent_clicks(models):
    """Nghỉ 28 ngày: tổng lượt nhấp giảm đúng bằng số lượt của 28 ngày cuối, không loại học liệu nào tăng."""
    v = student(clicks_forumng=333.0, clicks_url=1.0)
    new = next(n for name, _, n in scenarios(v, models[0]["reference"]["BBB"], False) if name == "Nghỉ học 28 ngày")
    assert sum(v[c] for c in CLICK_COLS) - sum(new[c] for c in CLICK_COLS) == v["clicks_last_28d"]
    assert all(0 <= new[c] <= v[c] for c in CLICK_COLS)


def test_presets_fill_the_whole_form(models):
    assert all(list(p) == FIELDS for p in PRESETS.values()) and set(LIMITS) <= set(FIELDS)
    for p in PRESETS.values():
        v = from_form(p)
        assert validate(v) == [] and set(FEATURES) <= set(build_row(v).columns)
        assert v["date_registration"] == -50 and v["imd_band"] is None and v["disability"] == "N"


def test_per_hundred_matches_options(models):
    """Bốn phần cộng lại đúng 100, khớp số bị cảnh báo đang hiện và lệch giá trị thật chưa tới 1 sinh viên."""
    for o in models[0]["options"]:
        hit, false, miss, safe = per_hundred(o)
        assert hit + false + miss + safe == 100 and hit + false == round(100 * o["flagged"])
        at_risk = 100 * o["flagged"] * o["precision"] / o["recall"]
        exact = (100 * o["flagged"] * o["precision"], 100 * o["flagged"] * (1 - o["precision"]), at_risk * (1 - o["recall"]))
        assert all(abs(a - b) < 1 for a, b in zip((hit, false, miss), exact))


def test_every_advice_has_role_and_goes_into_note(models):
    seen = set()
    for change in ({}, WEAK, INACTIVE, dict(early_score_mean=30.0, early_score_min=20.0), dict(studied_credits=120.0), dict(mean_delay=5.0), dict(clicks_forumng=5.0)):
        for at_risk in (True, False):
            v = student(**change)
            row = build_row(v)
            out = predict(*models, row)
            items = advise(row, out | {"at_risk": at_risk}, models[0]["reference"]["BBB"])
            content = note(v, out, items, 0.36, {items[0][1]})
            assert percent(out["risk"]) in content and "36%" in content and content.count("đã đưa vào kế hoạch") == 1
            for level, title, text in items:
                assert set(ROLES[title][1]) <= {ADVISOR, STUDENT} and ROLES[title][1]
                assert f"[{TAGS[level]}] {title}: {text}" in content
                seen.add(title)
    assert seen == set(ROLES)


def test_compare_and_verdict(models):
    ref = models[0]["reference"]["BBB"]
    weak, none = build_row(student(**WEAK)), build_row(student(**INACTIVE))
    assert [r["low"] for r in compare(weak, ref)] == [True, True, False, False]
    assert compare(none, ref)[1]["value"] == "–" and compare(none, ref)[1]["width"] == 0
    for row in (weak, none, build_row(student(clicks_forumng=9000.0, active_days=116.0))):
        assert all(0 <= r["width"] <= 100 and 0 <= r["mid"] <= 100 for r in compare(row, ref))
    texts = {verdict(r, {"level": k}) for r in (weak, none) for k in ("Thấp", "Cần theo dõi", "Cao")}
    assert len(texts) == 4 and "ngưng học" in verdict(none, {"level": "Cao"})


@pytest.mark.parametrize("p,text", [(0.0, "<1%"), (0.1, "10%"), (0.855, "86%"), (0.997, ">99%"), (1.0, ">99%")])
def test_gauge(p, text):
    html = ui.gauge(p, 0.48, 0.56)
    assert ui.escape(text) in html and f"rotate%28{180 * p:.1f}%20150%20148%29" in html and "<svg" not in html


APP = str(ROOT / "app" / "streamlit_app.py")


TABS = ["📊 Đối chiếu", "🎯 Khuyến nghị", "🧪 Mô phỏng thay đổi", "📝 Hồ sơ sinh viên", "⚙️ Ngưỡng cảnh báo"]


def run_app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(APP, default_timeout=60).run()


def html(at):
    return "".join(h.value for h in at.get("html"))


def shown_risk(at):
    """Xác suất hiện trên đồng hồ nguy cơ."""
    found = re.findall(r"Xác suất rớt hoặc bỏ học (?:&gt;|&lt;)?(\d+)%", html(at))
    assert len(found) == 1
    return float(found[0])


def selected(at, group):
    """Các nút đang được tô đậm trong một nhóm (theo tiền tố của khóa)."""
    return [b.key.removeprefix(group) for b in at.button if b.key.startswith(group) and b.proto.type == "primary"]


def form(at):
    return {k: at.session_state[k] for k in FIELDS}


def test_app_shows_model_numbers_for_every_preset(models):
    at = run_app()
    assert not at.exception and not at.error
    assert [t.label for t in at.tabs] == TABS and selected(at, "preset_") == ["Đang chững lại"]
    for part in ("Môn BBB", "Kỳ Tháng 10", "Điểm dự đoán", "Khác sinh viên đạt môn ở đâu?", "Nhóm tương tác", "Nên làm gì tiếp theo?", "Nếu cải thiện thì sao?", "(30 chỉ số OULAD)",
                 "Cảnh báo từ mức nào?", "Mô hình điểm:</strong> Multi-task", "3.819 lượt đăng ký", "không thay cho đánh giá của giảng viên"):
        assert part in html(at), part
    for name, p in PRESETS.items():
        at.button(key=f"preset_{name}").click().run()
        out = predict(*models, build_row(from_form(p)))
        assert not at.exception and form(at) == p and selected(at, "preset_") == [name]
        for part in (f"Xác suất rớt hoặc bỏ học {ui.escape(percent(out['risk']))}", f">{out['score']:.0f}<span", ui.LEVELS[out["level"]][0], out["group"].removeprefix("Tương tác ").capitalize()):
            assert part in html(at), (name, part)
    assert len(FIELDS) == 30 == len({w.key for w in [*at.number_input, *at.selectbox, *at.checkbox] if w.key in FIELDS})


def test_app_edit_then_reset():
    """Sửa số: kết quả đổi, hiện nhãn đã tùy chỉnh. Đặt lại: mọi ô, kể cả thông tin chung, về đúng hồ sơ mẫu gốc."""
    at = run_app()
    before = shown_risk(at)
    assert "Đã tùy chỉnh" not in html(at)
    at.number_input(key="n_submitted").set_value(3).run()
    assert not at.exception and shown_risk(at) < before and "Đã tùy chỉnh" in html(at) and selected(at, "preset_") == []
    for key in ("reset", "restore"):
        at.selectbox(key="code_module").set_value("FFF").run()
        at.number_input(key="n_due").set_value(5).run()
        assert "Môn FFF" in html(at)
        at.button(key=key).click().run()
        assert form(at) == PRESETS["Đang chững lại"] and shown_risk(at) == before and "Đã tùy chỉnh" not in html(at)


def test_app_apply_scenario(models):
    """Thử áp dụng từng kịch bản: đồng hồ phải hiện đúng xác suất đã mô phỏng."""
    v = from_form(PRESETS["Đang chững lại"])
    items = what_if(*models, v, predict(*models, build_row(v)))
    at = run_app()
    assert [b.key for b in at.button if b.key.startswith("apply_")] == [f"apply_{i}" for i in range(1, len(items))]
    for i, q in enumerate(items[1:], 1):
        at.button(key=f"apply_{i}").click().run()
        assert not at.exception and shown_risk(at) == round(100 * q["risk"]) and "Đã tùy chỉnh" in html(at)
        at.button(key="reset").click().run()
    for q in items[1:]:
        delta = round(100 * q["risk"]) - round(100 * items[0]["risk"])
        tag = f"{delta:+d}%".replace("-", "−") if delta else "0%"
        assert f">{tag}</span>" in html(at)


def test_app_role_filter_and_plan():
    at = run_app()
    todo = lambda: [c.label for c in at.checkbox if c.key.startswith("todo_")]
    everything = todo()
    assert everything == ["Hoàn thành các bài còn thiếu", "Liên hệ trực tiếp với sinh viên", "Ôn lại phần đã học", "Quản lý thời hạn"]
    at.checkbox(key="todo_Quản lý thời hạn").check().run()
    for name, role in (("👩‍🏫 Cố vấn / Giảng viên", ADVISOR), ("🧑‍🎓 Sinh viên", STUDENT)):
        at.button(key=f"who_{name}").click().run()
        assert not at.exception and todo() == [t for t in everything if role in ROLES[t][1]] and selected(at, "who_") == [name]
    at.button(key="who_Tất cả").click().run()
    assert at.checkbox(key="todo_Quản lý thời hạn").value and at.session_state["planned"] == {"Quản lý thời hạn"}  # tick còn nguyên sau khi lọc
    at.button(key="preset_Học đều").click().run()
    assert at.session_state["planned"] == set()


def test_app_shortcuts_and_guide():
    at = run_app()
    for key, tab in (("go_advice", TABS[1]), ("go_form", TABS[3])):
        at.button(key=key).click().run()
        assert not at.exception and at.session_state["tab"] == tab
    assert "Ghi chú nhanh" not in html(at)
    at.button(key="guide_button").click().run()
    assert "Ghi chú nhanh" in html(at) and all(f"{i}. {name}" in html(at) for i, (name, _) in enumerate(ui.GUIDE, 1))


def test_app_threshold(models):
    """Đổi ngưỡng: đồng hồ, phần mô phỏng và số liệu được-mất đổi theo; xác suất và hồ sơ mẫu giữ nguyên."""
    at = run_app()
    before = shown_risk(at)
    default = round(models[0]["threshold"] * 100)
    assert f"Theo dõi từ {default}%" in html(at) and selected(at, "quick_") == [str(default)]

    def check(watch):
        now = next(o for o in models[0]["options"] if round(100 * o["t"]) == watch)
        assert not at.exception and shown_risk(at) == before and selected(at, "preset_") == ["Đang chững lại"] and at.session_state["watch"] == watch
        hit, false, miss, safe = per_hundred(now)
        for part in (f"Ngưỡng theo dõi: {watch}%", f"Theo dõi từ {watch}%", f"Bên trái vạch đứng ({watch}%)", f"Bỏ sót {100 - round(100 * now['recall'])} trong 100", f"ngưỡng mặc định {default}%",
                     f"báo đúng {hit}, báo nhầm {false}, bỏ sót {miss}, an toàn {safe}"):
            assert part in html(at), part

    at.select_slider(key="watch").set_value(36).run()
    check(36)
    for t in (30, 54, default):
        at.button(key=f"quick_{t}").click().run()
        check(t)
        assert selected(at, "quick_") == [str(t)]


def test_app_reports_inconsistent_input(models):
    at = run_app()
    at.session_state["clicks_last_28d"] = 9999
    at.run()
    assert not at.exception and at.error
    assert "Xác suất rớt hoặc bỏ học" not in html(at) and "Điểm dự đoán" not in html(at)
    at.button(key="reset").click().run()
    assert not at.exception and not at.error and shown_risk(at) == round(100 * predict(*models, build_row(from_form(PRESETS["Đang chững lại"])))["risk"])


@pytest.mark.skipif(not (PROCESSED / "features.pkl").exists(), reason="Chưa chạy EDA")
def test_real_test_student(models):
    at = run_app()
    at.radio(key="source").set_value("Sinh viên tập Test").run()
    test = load_features().query("split == 'test'")
    assert len(at.selectbox[0].options) == len(test)
    assert ui.thousands(len(test)) in at.caption[0].value
    for missing in (False, True):
        i = int(np.flatnonzero(test.score_after.isna() == missing)[0])
        at.selectbox[0].select_index(i).run()
        assert not at.exception and len(at.metric) == 4
        at.button[0].click().run()
        assert not at.exception and len(at.metric) == 7
        assert ui.CSS in html(at) and html(at).count('class="bar"') == 4
        out = predict(*models, test.iloc[[i]][FEATURES])
        assert at.metric[4].value == f"{out['score']:.1f}/100"
        assert at.metric[5].value == percent(out["risk"])
        assert at.metric[6].value == out["group"]
        assert bool(at.info) == missing
        assert bool(at.success) == (out["at_risk"] == bool(test.iloc[i].at_risk))
    # Quay lại hồ sơ vừa dự đoán sau khi chọn hồ sơ khác vẫn phải bấm Dự đoán.
    for idx in ((i + 1) % len(test), i):
        at.selectbox[0].select_index(idx).run()
        assert not at.exception and len(at.metric) == 4
        assert not at.success and not at.warning and not at.info
    at.radio(key="source").set_value("Hồ sơ mẫu / Nhập tay").run()
    assert not at.exception and not at.error


def test_manual_inputs_survive_source_change():
    at = run_app()
    at.number_input(key="active_days").set_value(27)
    at.selectbox(key="code_module").set_value("FFF")
    at.checkbox(key="disability").check()
    at.select_slider(key="watch").set_value(30).run()
    expected = form(at)
    at.radio(key="source").set_value("Sinh viên tập Test").run()
    at.radio(key="source").set_value("Hồ sơ mẫu / Nhập tay").run()
    assert not at.exception and not at.error and form(at) == expected
    # Trình duyệt dùng các giá trị mặc định này khi tạo lại ô ở tab đang ẩn.
    assert at.number_input(key="active_days").proto.default == 27
    course = at.selectbox(key="code_module").proto
    assert course.options[course.default] == "FFF"
    assert at.checkbox(key="disability").proto.default
    slider = at.select_slider(key="watch").proto
    assert slider.options[int(slider.default[0])] == "30%" and "Theo dõi từ 30%" in html(at)


def test_missing_or_empty_test_set(monkeypatch, tmp_path):
    import pandas as pd
    from app import student_view

    monkeypatch.setattr(student_view, "PROCESSED", tmp_path)
    at = run_app()
    at.radio(key="source").set_value("Sinh viên tập Test").run()
    assert not at.exception and at.warning and not at.selectbox
    pd.DataFrame({"split": ["train"]}).to_pickle(tmp_path / "features.pkl")
    at.run()
    assert not at.exception and "Chưa có lượt học" in at.warning[0].value
    assert not at.selectbox and not at.button
