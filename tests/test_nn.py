"""Multi-task: dữ liệu hai nhãn, công cụ huấn luyện và dò tham số, kết quả đã lưu."""
import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from src import metrics, nn
from src.config import METRICS, PROCESSED
from src.preprocess import JointData, load_features

needs_data = pytest.mark.skipif(not (PROCESSED / "binary.joblib").exists(), reason="Chưa chạy notebook 01–02")


@pytest.fixture(scope="module")
def joint():
    return JointData()


# --- Dữ liệu ---

@needs_data
@pytest.mark.parametrize("part", ["train", "val", "test"])
def test_features_and_both_labels_belong_to_the_same_student(joint, part):
    """Bảng và hai nhãn phải cùng thứ tự dòng, nếu không mạng sẽ học điểm của người khác."""
    d = load_features().query("split == @part")
    X, y, s = joint.split(part)
    assert len(X) == len(y) == len(s) == len(d)
    np.testing.assert_array_equal(y, d.at_risk)
    np.testing.assert_array_equal(s, d.score_after)


@needs_data
def test_folds_are_disjoint_by_student_and_match_the_classifiers(joint):
    d = load_features().query("split == 'train'")
    ids, y, s = d.id_student.to_numpy(), d.at_risk.to_numpy(), d.score_after.to_numpy()
    assert sorted(np.concatenate([b for _, b in joint.index])) == list(range(len(ids)))
    for (a, b), (Xa, ya, sa, Xb, yb, sb) in zip(joint.index, joint.folds()):
        assert not set(ids[a]) & set(ids[b])
        assert len(Xa) == len(a) and len(Xb) == len(b)
        for got, want in [(ya, y[a]), (yb, y[b]), (sa, s[a]), (sb, s[b])]:
            np.testing.assert_array_equal(got, want)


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

@pytest.mark.skipif(not (METRICS / "multitask.json").exists(), reason="Chưa chạy notebook 07")
def test_multitask_is_reported_separately():
    base, _ = metrics.load_results()
    ext, checks = metrics.load_results(extension=True)
    assert not set(base.notebook) & {*metrics.EXTENSION, *metrics.AUDIT} and set(ext.notebook) == set(metrics.EXTENSION)
    assert checks.passed.all() and {"Cách 1", "Cách 2"} <= set(ext[ext.model == "Multi-task"].impl)


@pytest.mark.skipif(not (PROCESSED / "pred_multitask.joblib").exists(), reason="Chưa chạy notebook 07")
def test_saved_predictions_reproduce_reported_metrics(joint):
    _, y, s = joint.split("test")
    out, m = joblib.load(PROCESSED / "pred_multitask.joblib")["Multi-task"], ~np.isnan(s)
    ext, _ = metrics.load_results(extension=True)
    rows = ext[(ext.split == "test") & (ext.impl == "Cách 1") & (ext.model == "Multi-task")].set_index("task")
    assert metrics.classification_metrics(y, (out["risk"] >= 0.5).astype(int), out["risk"])["ROC_AUC"] == pytest.approx(rows.loc["binary", "ROC_AUC"])
    assert metrics.regression_metrics(s[m], out["score"][m])["R2"] == pytest.approx(rows.loc["regression", "R2"])
