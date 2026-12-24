"""Demo: kiểm tra dữ liệu nhập, dựng đặc trưng, dự đoán, đề xuất và giao diện."""
import numpy as np
import pytest

from src.config import MODELS, ROOT
from src.demo import CLICK_COLS, PRESETS, advise, build_row, load_bundle, predict, validate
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


def test_app_runs_and_presets_change_result():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception and len(at.metric) == 2
    risks = {}
    for name in ("Học đều", "Gần như ngưng học"):
        at.session_state["preset"] = name
        for k, v in PRESETS[name].items():
            at.session_state[k] = v
        at.run()
        assert not at.exception
        risks[name] = float(at.metric[0].value.strip("<>% "))
    assert risks["Học đều"] < 30 < 80 < risks["Gần như ngưng học"]


def test_app_reports_inconsistent_input():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    at.session_state["clicks_last_28d"] = 9999
    at.run()
    assert not at.exception and at.error and len(at.metric) == 0
