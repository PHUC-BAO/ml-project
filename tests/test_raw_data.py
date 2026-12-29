"""Giai đoạn 2: dữ liệu thô đọc được, mô tả đủ cột, làm sạch đúng."""
import numpy as np
import pandas as pd
import pytest

from src import data, schema
from src.config import CLICK_KINDS, CUTOFF, KEY, SEQ_DAYS

EXPECTED_ROWS = {"courses": 22, "assessments": 206, "vle": 6364, "studentInfo": 32593,
                 "studentRegistration": 32593, "studentAssessment": 173912, "studentVle": 10655280, "sms": 5574}


def test_row_counts():
    assert schema.raw_shapes()["Số dòng"].to_dict() == EXPECTED_ROWS


@pytest.mark.parametrize("table", list(schema.COLUMNS))
def test_every_column_described(table):
    if table == "sms":
        cols = data.load_sms().columns
    elif table == "studentVle":
        cols = pd.read_csv(data.OULAD / "studentVle.csv", nrows=1).columns
    else:
        cols = data.load_table(table, clean=False).columns
    assert list(cols) == list(schema.COLUMNS[table])


def test_clean_removes_disguised_missing_and_fixes_types():
    info = data.load_table("studentInfo")
    assert not (info.select_dtypes(exclude="number") == "?").any().any()
    assert info["imd_band"].isna().sum() == 1111
    assert "10-20" not in set(info["imd_band"].dropna())
    reg = data.load_table("studentRegistration")
    assert reg["date_registration"].dtype == float and reg["date_unregistration"].dtype == float


def test_keys_unique():
    assert not data.load_table("studentInfo").duplicated(KEY).any()


def test_vle_features_match_naive_groupby():
    """Đối chiếu bộ tổng hợp vector hóa với groupby thông thường trên một phần dữ liệu."""
    enrol, _ = data.build_enrolments()
    sub = enrol[(enrol.code_module == "AAA") & (enrol.code_presentation == "2013J")].reset_index(drop=True)
    got = data.vle_features(sub)
    raw = pd.read_csv(data.OULAD / "studentVle.csv", nrows=400_000)
    raw = raw[(raw.code_module == "AAA") & (raw.code_presentation == "2013J") & (raw.date <= 90)]
    g = raw.groupby("id_student")
    exp = pd.DataFrame({"total_clicks": g.sum_click.sum(), "active_days": g.date.nunique(),
                        "n_sites": g.id_site.nunique(), "days_since_last_active": 90 - g.date.max()})
    exp = exp.reindex(sub.id_student)
    seen = exp["total_clicks"].notna().to_numpy()
    assert seen.sum() > 100
    for c in exp:
        np.testing.assert_allclose(got.loc[seen, c], exp.loc[seen, c])
    assert (got.loc[~seen, "total_clicks"] == 0).all()


def test_target_uses_only_assessments_after_cutoff():
    enrol, _ = data.build_enrolments()
    sub = enrol[(enrol.code_module == "AAA")].reset_index(drop=True)
    f = data.assessment_features(sub)
    a, s = data.load_table("assessments"), data.load_table("studentAssessment")
    row = int(np.flatnonzero(f["score_after"].notna())[0])
    m = s[s.id_student == sub.id_student[row]].merge(a, on="id_assessment")
    m = m[(m.code_module == "AAA") & (m.code_presentation == sub.code_presentation[row]) & (m.assessment_type != "Exam")]
    late = m[(m.date > 90) & (m.date_submitted > 90) & (m.is_banked == 0) & m.score.notna()]
    assert f["score_after"][row] == pytest.approx(np.average(late.score, weights=late.weight))
    early = m[(m.date <= 90) & (m.date_submitted <= 90) & (m.is_banked == 0)]
    assert f["early_score_mean"][row] == pytest.approx(early.score.mean())


def test_daily_clicks_match_naive_groupby():
    """Chuỗi theo ngày trùng với groupby thông thường, kết thúc đúng ngày 90 và không chứa ngày sau đó."""
    enrol, _ = data.build_enrolments()
    sub = enrol[(enrol.code_module == "AAA") & (enrol.code_presentation == "2013J")].reset_index(drop=True)
    q = data.daily_clicks(sub)
    assert q.shape == (len(sub), len(CLICK_KINDS), SEQ_DAYS)
    raw = pd.read_csv(data.OULAD / "studentVle.csv", nrows=400_000)
    raw = raw[(raw.code_module == "AAA") & (raw.code_presentation == "2013J")]
    kind = data.load_table("vle").set_index("id_site").activity_type
    raw["kind"] = kind.reindex(raw.id_site).where(lambda k: k.isin(CLICK_KINDS), "other").to_numpy()
    g = raw.groupby(["id_student", "kind", "date"]).sum_click.sum()
    start = CUTOFF - SEQ_DAYS + 1
    want = np.zeros_like(q)
    row = {s: i for i, s in enumerate(sub.id_student)}
    for (s, k, d), c in g.items():
        if s in row and start <= d <= CUTOFF:
            want[row[s], CLICK_KINDS.index(k), d - start] = c
    np.testing.assert_array_equal(q, want)
    assert (raw.date > CUTOFF).any() and q[:, :, -1].sum() > 0
