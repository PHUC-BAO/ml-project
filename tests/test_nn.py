"""Phần mở rộng Multi-task và Multimodal: dữ liệu hai nhãn, chuỗi lượt nhấp, công cụ huấn luyện và dò tham số."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from src import metrics, nn
from src.config import CLICK_KINDS, METRICS, PROCESSED, SEQ_DAYS
from src.preprocess import CLICK_FEATURES, FEATURES, JointData, SequenceScaler, load_features

needs_data = pytest.mark.skipif(not (PROCESSED / "joint.joblib").exists(), reason="Chưa chạy notebook 01–02")


@pytest.fixture(scope="module")
def joint():
    return JointData()


# --- Dữ liệu ---

@needs_data
@pytest.mark.parametrize("part", ["train", "val", "test"])
def test_labels_and_modalities_belong_to_the_same_student(joint, part):
    """Bảng, chuỗi và hai nhãn phải cùng thứ tự dòng, nếu không mô hình sẽ ghép dữ liệu của hai người khác nhau."""
    d = load_features().query("split == @part")
    (X, Q), y, s = joint.split(part)
    assert len(X) == len(Q) == len(y) == len(s) == len(d)
    np.testing.assert_array_equal(y, d.at_risk)
    np.testing.assert_array_equal(s, d.score_after)
    raw = joint.extra[f"q_{part}"]
    np.testing.assert_array_equal(raw[:, :, -28:].sum((1, 2)), d.clicks_last_28d)
    assert Q.shape[1:] == (len(CLICK_KINDS), SEQ_DAYS) and np.isfinite(Q).all() and Q.min() >= 0


@needs_data
def test_sequence_scaler_is_fitted_on_train_only(joint):
    np.testing.assert_array_equal(joint.scaler.max_, SequenceScaler().fit(joint.extra["q_train"]).max_)
    assert joint.split("train")[0][1].max() <= 1


@needs_data
def test_folds_are_refitted_and_disjoint_by_student(joint):
    ids = load_features().query("split == 'train'").id_student.to_numpy()
    folds = list(joint.extra["folds"])
    assert sorted(np.concatenate([b for _, b in folds])) == list(range(len(ids)))
    assert all(not set(ids[a]) & set(ids[b]) for a, b in folds)
    (Xa, Qa), ya, sa, (Xb, Qb), yb, sb = next(joint.folds())
    a, b = folds[0]
    assert len(Xa) == len(Qa) == len(ya) == len(sa) == len(a) and len(Xb) == len(Qb) == len(yb) == len(sb) == len(b)
    np.testing.assert_array_equal(Qb, SequenceScaler().fit(joint.extra["q_train"][a]).transform(joint.extra["q_train"][b]))


def test_sequence_scaler_formula_and_empty_channel():
    q = np.zeros((2, 2, 3), np.uint16)
    q[0, 0] = [0, 3, 7]
    z = SequenceScaler().fit(q).transform(q)
    np.testing.assert_allclose(z[0, 0], np.log1p([0, 3, 7]) / np.log1p(7), rtol=1e-6)
    assert (z[:, 1] == 0).all()  # kênh không có lượt nhấp nào: không chia cho 0


def test_table_branch_can_exclude_every_click_feature():
    assert set(CLICK_FEATURES) < set(FEATURES)
    assert not [f for f in FEATURES if "click" in f and f not in CLICK_FEATURES]


# --- Công cụ huấn luyện ---

def test_adam_matches_pytorch():
    rng = np.random.default_rng(0)
    start, grads = rng.normal(size=(4, 3)), rng.normal(size=(50, 4, 3))
    P = {"W": start.copy()}
    own = nn.Adam(P, lr=0.01)
    t = torch.tensor(start, requires_grad=True)
    ref = torch.optim.Adam([t], lr=0.01)
    for g in grads:
        own.step(P, {"W": g})
        t.grad = torch.tensor(g)
        ref.step()
    np.testing.assert_allclose(P["W"], t.detach().numpy(), rtol=1e-12)


def test_batches_cover_every_row_once_and_are_reproducible():
    a, b = (list(nn.epoch_batches(1000, 256, 3)) for _ in range(2))
    for x, z in zip(a, b):
        assert [len(i) for i in x] == [256, 256, 256, 232]
        assert sorted(np.concatenate(x)) == list(range(1000))
        assert all(np.array_equal(i, j) for i, j in zip(x, z))
    assert not np.array_equal(a[0][0], a[1][0])


def test_scale_and_scores_ignore_missing_score_labels():
    s = np.array([60.0, np.nan, 80.0, 70.0])
    assert nn.score_scale(s) == (70.0, pytest.approx(np.std([60, 80, 70])))
    r = nn.joint_scores(np.array([1, 1, 0, 0]), s, np.array([0.9, 0.8, 0.1, 0.2]), np.array([60.0, -999.0, 80.0, 70.0]))
    assert r == {"risk": 1.0, "score": 1.0, "both": 1.0}


class Toy(nn.Snapshots):
    """Mạng giả: dự đoán tốt dần theo số epoch, để kiểm tra bảng dò tham số."""

    def __init__(self, noise, epochs):
        self.noise, self.epochs = noise, epochs

    def fit(self, X, y, s, keep=()):
        self.saved = {e: {"err": self.noise / e} for e in keep}
        self.P = self.saved[max(keep)]
        return self

    def predict_both(self, X):
        return X[:, 0], X[:, 1] * (1 + self.P["err"])


def test_tuning_table_and_fold_scores():
    rng = np.random.default_rng(1)
    y, s = np.arange(40) % 2, rng.normal(70, 10, 40)
    data = (np.c_[y, s], y, s) * 2
    grid = [{"noise": 0.5}, {"noise": 0.1}]
    res = nn.tune_joint(lambda p: Toy(**p), grid, (1, 2), [data] * 5, data, n_jobs=1)
    assert len(res) == 2 * 2 * 6
    tab, full = nn.summarise(res, grid, "score", lambda g: True)
    assert full[tab.cv_mean.idxmax()] == {"noise": 0.1, "epochs": 2}
    assert (tab.cv_se == 0).all() and len(nn.fold_scores(res, grid, full[0], "score")) == 5
    assert len(nn.summarise(res, grid, "score", lambda g: g["noise"] == 0.1)[1]) == 2


# --- Kết quả ---

@pytest.mark.skipif(not (METRICS / "multimodal.json").exists(), reason="Chưa chạy notebook 07")
def test_extension_is_reported_separately():
    base, _ = metrics.load_results()
    ext, checks = metrics.load_results(extension=True)
    assert not set(base.notebook) & set(metrics.EXTENSION) and set(ext.notebook) == set(metrics.EXTENSION)
    assert checks.passed.all()
    for name in ("Multi-task",):
        assert {"Cách 1", "Cách 2"} <= set(ext[ext.model == name].impl)
    assert ext[(ext.notebook == "multimodal") & (ext.impl == "Cách 2")].model.nunique() == 1


@pytest.mark.skipif(not (PROCESSED / "pred_multimodal.joblib").exists(), reason="Chưa chạy notebook 07")
def test_saved_predictions_reproduce_reported_metrics():
    d = joblib.load(PROCESSED / "pred_multimodal.joblib")
    rows = pd.DataFrame(json.loads((METRICS / "multimodal.json").read_text(encoding="utf-8"))["results"])
    rows = rows[(rows.split == "test") & (rows.impl == "Cách 1")].set_index(["task", "model"])
    m = ~np.isnan(d["s"])
    for name, (p, sc) in d["pred"].items():
        assert metrics.classification_metrics(d["y"], (p >= 0.5).astype(int), p)["ROC_AUC"] == pytest.approx(rows.loc[("binary", name), "ROC_AUC"])
        assert metrics.regression_metrics(d["s"][m], sc[m])["R2"] == pytest.approx(rows.loc[("regression", name), "R2"])
