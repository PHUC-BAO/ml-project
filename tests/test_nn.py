"""Multi-task: dữ liệu hai nhãn, công cụ huấn luyện và dò tham số, kết quả đã lưu."""
import joblib
import numpy as np
import pandas as pd
import pytest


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

def test_first_adam_step():
    params = {"W": np.array([1.0, 2.0])}
    opt = nn.Adam(params, lr=0.01)
    opt.step(params, {"W": np.array([0.5, -0.25])})
    np.testing.assert_allclose(params["W"], [0.99, 2.01])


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


@needs_data
def test_saved_predictions_reproduce_reported_metrics(joint):
    from src.demo import load_bundle, net_risk, net_score, tree_risk
    b, _ = load_bundle()
    X, y, s = joint.split("test")
    scores = pd.read_csv(METRICS / "summary.csv").query("split == 'Test'").set_index("model")
    p = net_risk(b["score_net"], X)
    pred = net_score(b["score_net"], X)
    q = tree_risk(b["risk_model"], X)
    assert metrics.auc_score(y, p) == pytest.approx(scores.loc["Multi-task · nguy cơ", "ROC_AUC"])
    assert np.nanmean(abs(pred - s)) == pytest.approx(scores.loc["Multi-task · điểm", "MAE"])
    assert np.mean((q >= b["threshold"]) == y) == pytest.approx(scores.loc["Decision Tree", "Accuracy"])
