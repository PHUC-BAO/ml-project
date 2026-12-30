"""Demo: kiểm tra dữ liệu nhập, dựng đặc trưng, dự đoán, đề xuất, mô phỏng và giao diện."""
import re

import numpy as np
import pytest

from src.config import MODELS, PROCESSED, ROOT
from src import demo_ui as ui
from src.demo import CLICK_COLS, PRESETS, advise, build_row, compare, load_bundle, net_score, predict, scenarios, validate, verdict, what_if, with_threshold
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


@pytest.mark.parametrize("change", [{}, WEAK, INACTIVE, {"clicks_last_28d": 380.0}, {"n_submitted": 1.0}, {"n_submitted": 0.0}])
@pytest.mark.parametrize("module", ["AAA", "BBB", "GGG"])
def test_scenarios_are_valid_students(models, module, change):
    """Mọi hồ sơ giả định, kể cả khi gộp, phải hợp lệ và chỉ đổi các cột đã nêu; hồ sơ gốc giữ nguyên."""
    v = student(code_module=module, **change)
    before = dict(v)
    for at_risk in (True, False):
        items = scenarios(v, models[0]["reference"][module], at_risk)
        for new in [n for _, _, n in items] + [{k: x for _, _, n in items for k, x in n.items()}]:
            assert set(new) <= set(v) and validate(v | new) == []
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
    assert len(only) == 1 and "trao đổi trực tiếp" in ui.simulation(only, True, 0.48, 0.56)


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
    assert ui.escape(text) in html and f"rotate%28{180 * p:.1f}%20160%20158%29" in html and "<svg" not in html


APP = str(ROOT / "app" / "streamlit_app.py")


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


def test_app_runs_and_presets_change_result():
    at = run_app()
    assert not at.exception and not at.error
    assert [t.label for t in at.tabs] == ["So sánh", "Nên làm gì", "Nếu thay đổi", "Thông tin sinh viên", "Ngưỡng cảnh báo"]
    for part in ("Điểm dự đoán", "Khác sinh viên đạt môn ở đâu?", "Nhóm tương tác", "Nên làm gì?", "Nếu cải thiện thì sao?", "Cảnh báo từ mức nào?", "Mô hình điểm: Multi-task", "không thay cho đánh giá của giảng viên"):
        assert part in html(at), part
    risks = {}
    for name in ("Học đều", "Gần như ngưng học"):
        at.session_state["preset"] = name
        for k, v in PRESETS[name].items():
            at.session_state[k] = v
        at.run()
        assert not at.exception
        risks[name] = shown_risk(at)
    assert risks["Học đều"] < 30 < 80 < risks["Gần như ngưng học"]


def test_app_edit_updates_result_and_clears_preset():
    at = run_app()
    before = shown_risk(at)
    assert at.session_state["preset"] == "Đang chững lại"
    at.number_input(key="n_submitted").set_value(3).run()
    assert not at.exception and shown_risk(at) < before and at.session_state["preset"] is None


def test_app_threshold(models):
    """Đổi ngưỡng: đồng hồ, phần mô phỏng và số liệu được-mất đổi theo; xác suất và hồ sơ mẫu giữ nguyên."""
    at = run_app()
    before = shown_risk(at)
    assert "theo dõi từ 48%" in html(at)
    at.select_slider(key="watch").set_value(36).run()
    now = next(o for o in models[0]["options"] if o["t"] == 0.36)
    assert not at.exception and shown_risk(at) == before and at.session_state["preset"] == "Đang chững lại"
    for part in ("theo dõi từ 36%", "Bên trái vạch đứng (36%)", f"Bỏ sót {100 - round(100 * now['recall'])} trong 100", "ngưỡng mặc định 48%"):
        assert part in html(at), part


def test_app_reports_inconsistent_input():
    at = run_app()
    at.session_state["clicks_last_28d"] = 9999
    at.run()
    assert not at.exception and at.error
    assert "Xác suất rớt hoặc bỏ học" not in html(at) and "Điểm dự đoán" not in html(at)
