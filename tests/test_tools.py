"""Hàm dùng chung: quy tắc chọn siêu tham số, chỉ số, gradient check."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.metrics import Recorder, auc_score, classification_metrics, cluster_metrics, relative_gradient_error
from src.tuning import pick


def table(cv, val, se=0.01):
    return pd.DataFrame({"cv_mean": cv, "cv_se": se, "val": val})


def test_pick_ignores_candidates_outside_one_se():
    grid = [{"k": i} for i in range(3)]
    assert pick(table([0.80, 0.795, 0.70], [0.80, 0.81, 0.99]), grid) == {"k": 1}


def test_pick_prefers_simpler_when_tied():
    grid = [{"k": i} for i in range(4)]
    t = table([0.80] * 4, [0.8000, 0.7999, 0.7997, 0.7900])
    assert pick(t, grid) == {"k": 0}
    assert pick(t, grid, simpler="last") == {"k": 2}
    assert pick(table([-13.0] * 3, [-12.600, -12.605, -12.700]), grid, simpler="last") == {"k": 1}  # điểm âm (−RMSE)


def test_auc_binary_and_multiclass():
    r = np.random.default_rng(0)
    y, p = r.integers(0, 2, 200), r.random(200)
    assert auc_score(y, p) == auc_score(y, np.c_[1 - p, p]) == roc_auc_score(y, p)
    y4, P = r.integers(0, 4, 400), r.dirichlet(np.ones(4), 400)
    assert auc_score(y4, P) == pytest.approx(roc_auc_score(y4, P, multi_class="ovr", average="macro"))


def test_classification_metrics_on_known_case():
    m = classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
    assert m["Accuracy"] == 0.75 and m["Recall"] == 0.75 and m["Precision"] == pytest.approx((1 + 2 / 3) / 2)


def test_gradient_check_detects_wrong_gradient():
    x = np.array([1.0, -2.0, 3.0])
    f = lambda t: (t ** 2).sum()
    assert relative_gradient_error(f, x, 2 * x) < 1e-8
    assert relative_gradient_error(f, x, 2.1 * x) > 1e-3


def test_cluster_metrics_handles_noise():
    X = np.r_[np.zeros((20, 2)), np.ones((20, 2)), [[9.0, 9.0]]] + np.random.default_rng(0).normal(0, 0.01, (41, 2))
    m = cluster_metrics(X, np.r_[np.zeros(20), np.ones(20), -1].astype(int))
    assert m["n_clusters"] == 2 and m["noise_ratio"] == pytest.approx(1 / 41) and m["Silhouette"] > 0.9


def test_recorder_check_raises_when_failed():
    with pytest.raises(AssertionError):
        Recorder("x").check("m", "tiêu chí", 1.0, "<= 0", False)
