"""Giai đoạn 4: chia tập, chống rò rỉ, độ bền của bộ tiền xử lý."""
import numpy as np
import pandas as pd
import pytest

from src.config import PROCESSED, RESULT_ORDER
from src.data import load_sms, tokenize
from src.preprocess import (FEATURES, NUMERIC, CountVectorizerNP, TabularPreprocessor, load_features, load_task,
                            split_groups, target)

needs_data = pytest.mark.skipif(not (PROCESSED / "binary.joblib").exists(), reason="Chưa chạy notebook 01–02")


@pytest.fixture(scope="module")
def feats():
    return load_features()


# --- Chia tập trên dữ liệu thật ---

@needs_data
@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_ratio_70_15_15(feats, task):
    df = feats[feats.score_after.notna()] if task == "regression" else feats
    share = df.split.value_counts(normalize=True)
    for part, want in {"train": 0.70, "val": 0.15, "test": 0.15}.items():
        assert share[part] == pytest.approx(want, abs=0.01)


@needs_data
def test_splits_disjoint_by_row_and_student(feats):
    keys = {p: set(map(tuple, g[["code_module", "code_presentation", "id_student"]].to_numpy())) for p, g in feats.groupby("split")}
    ids = {p: set(g.id_student) for p, g in feats.groupby("split")}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not keys[a] & keys[b]
        assert not ids[a] & ids[b], "Một sinh viên không được nằm ở hai tập"
    assert sum(map(len, keys.values())) == len(feats)


@needs_data
def test_class_ratio_preserved(feats):
    overall = feats.final_result.value_counts(normalize=True)
    for _, g in feats.groupby("split"):
        assert (g.final_result.value_counts(normalize=True) - overall).abs().max() < 0.01


@needs_data
def test_split_is_reproducible(feats):
    again = split_groups(feats.final_result, feats.id_student)
    assert (again == feats.split.to_numpy()).all()


@needs_data
@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_processed_matrices_clean_and_scaled(task):
    d = load_task(task, with_test=True)
    for p in ("train", "val", "test"):
        assert np.isfinite(d[f"X_{p}"]).all() and np.isfinite(d[f"y_{p}"]).all()
        assert d[f"X_{p}"].shape == (len(d[f"y_{p}"]), len(d["names"]))
    assert d["X_train"].min() >= 0 and d["X_train"].max() <= 1
    assert not any(w in n for n in d["names"] for w in ("score_after", "at_risk", "final_result", "unregistration", "id_student"))


@needs_data
@pytest.mark.parametrize("task", ["binary", "regression"])
def test_saved_data_equals_preprocessor_fit_on_train_only(feats, task):
    df = feats[feats.score_after.notna()] if task == "regression" else feats
    pre = TabularPreprocessor().fit(df[df.split == "train"])
    d = load_task(task, with_test=True)
    for p in ("train", "val", "test"):
        np.testing.assert_allclose(pre.transform(df[df.split == p]), d[f"X_{p}"])
        np.testing.assert_array_equal(target(df[df.split == p], task), d[f"y_{p}"])


@needs_data
def test_cv_folds_come_from_train_only(feats):
    tr = feats[feats.split == "train"]
    d = load_task("binary")
    assert len(d["folds"]) == 5
    assert sum(len(f[3]) for f in d["folds"]) == len(tr)


# --- Dữ liệu giả ---

def fake(n=200, seed=0):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({c: r.gamma(2, 5, n) for c in NUMERIC})
    df["code_module"] = r.choice(["AAA", "BBB", "CCC"], n)
    df["semester"] = r.choice(["B", "J"], n)
    df["region"] = r.choice(["Wales", "Scotland"], n)
    df["gender"] = r.choice(["M", "F"], n)
    df["disability"] = "N"  # cột hằng
    df["age_band"] = r.choice(["0-35", "35-55", "55<="], n)
    df["highest_education"] = r.choice(["Lower Than A Level", "HE Qualification"], n)
    df["imd_band"] = r.choice(["0-10%", "50-60%", None], n)
    df["n_due"] = 3.0  # cột hằng
    df.loc[:20, "early_score_mean"] = np.nan
    return df


def test_missing_constant_unknown_and_bad_values():
    pre = TabularPreprocessor().fit(fake())
    new = fake(50, seed=1).astype({"total_clicks": object})
    new.loc[0, "region"] = "Sao Hỏa"          # danh mục lạ
    new.loc[1, "imd_band"] = "??"             # hạng lạ
    new.loc[2, "code_module"] = None
    new.loc[3, "total_clicks"] = "không phải số"
    new.loc[4, "active_days"] = np.inf
    new.loc[5, "studied_credits"] = 1e9       # outlier bị cắt theo ngưỡng Train
    new["n_due"] = 7.0                        # hằng ở Train, khác ở tập mới -> 0
    X = pre.transform(new)
    assert np.isfinite(X).all() and len(X) == 50
    names = pre.feature_names_
    assert X[0, [i for i, n in enumerate(names) if n.startswith("region=")]].sum() == 0
    assert (X[:, names.index("n_due")] == 0).all()
    assert {"n_due", "disability=N"} <= set(pre.constant_)
    assert X[5, names.index("studied_credits")] < 10


def test_train_scaled_to_unit_interval_and_formula():
    df = fake()
    pre = TabularPreprocessor(skew_limit=np.inf, iqr_k=np.inf).fit(df)
    X = pre.transform(df)
    assert X.min() == 0 and X.max() == 1
    c = df["active_days"]
    np.testing.assert_allclose(X[:, pre.feature_names_.index("active_days")], (c - c.min()) / (c.max() - c.min()))


def test_transform_never_changes_fitted_state():
    df = fake()
    pre = TabularPreprocessor().fit(df)
    before = pre.transform(df)
    pre.transform(fake(80, seed=9).assign(total_clicks=1e6))
    np.testing.assert_array_equal(before, pre.transform(df))


def test_fit_ignores_other_splits():
    """Thay đổi Validation/Test không làm đổi bất kỳ tham số nào đã học."""
    a = TabularPreprocessor().fit(fake())
    b = TabularPreprocessor().fit(fake())
    b.transform(fake(100, seed=3) .assign(active_days=1e5))
    assert a.fill_ == b.fill_ and a.clip_ == b.clip_ and a.categories_ == b.categories_
    pd.testing.assert_series_equal(a.max_, b.max_)


def test_collinear_column_dropped():
    df = fake()
    df["clicks_quiz"] = df["total_clicks"] * 2
    assert "clicks_quiz" in TabularPreprocessor(skew_limit=np.inf).fit(df).collinear_


def test_target_encoding():
    df = pd.DataFrame({"final_result": RESULT_ORDER, "at_risk": [1, 1, 0, 0]})
    assert target(df, "multiclass").tolist() == [0, 1, 2, 3]
    assert target(df, "binary").tolist() == [1, 1, 0, 0]


def test_no_target_in_features():
    assert not {"final_result", "at_risk", "score_after", "date_unregistration", "id_student"} & set(FEATURES)


# --- Văn bản ---

def test_vocabulary_from_train_only():
    v = CountVectorizerNP(tokenize, min_df=1).fit(["free prize now", "see you now"])
    assert set(v.vocab_) == {"free", "prize", "now", "see", "you"}
    X = v.transform(["free free unknownword", ""])
    assert X[0].sum() == 2 and X[1].sum() == 0


@needs_data
def test_sms_split():
    import joblib
    d = joblib.load(PROCESSED / "sms.joblib")
    parts = {p: set(d[f"text_{p}"]) for p in ("train", "val", "test")}
    n = sum(map(len, parts.values()))
    assert n < len(load_sms())
    assert abs(len(parts["train"]) / n - 0.7) < 0.01 and abs(len(parts["val"]) / n - 0.15) < 0.01
    norm = {p: {" ".join(tokenize(t)) for t in s} for p, s in parts.items()}
    assert not norm["train"] & norm["val"] and not norm["train"] & norm["test"] and not norm["val"] & norm["test"]
    rates = [d[f"y_{p}"].mean() for p in parts]
    assert max(rates) - min(rates) < 0.01
    vocab = CountVectorizerNP(tokenize).fit(d["text_train"]).vocab_
    assert list(vocab) == d["names"]
