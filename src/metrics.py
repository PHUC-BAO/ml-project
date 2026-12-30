"""Chỉ số đánh giá, bảng ghi kết quả và ghi ra reports/metrics."""
import json
import time

import numpy as np
import pandas as pd
from sklearn import metrics as sk

from .config import METRICS


def regression_metrics(y, pred):
    return {"MAE": sk.mean_absolute_error(y, pred), "RMSE": sk.root_mean_squared_error(y, pred), "R2": sk.r2_score(y, pred)}


def auc_score(y, score):
    """ROC-AUC; nhiều lớp dùng trung bình macro One-vs-Rest tính trên từng cột điểm."""
    score = np.asarray(score, float)
    if score.ndim == 1:
        return sk.roc_auc_score(y, score)
    if score.shape[1] == 2:
        return sk.roc_auc_score(y, score[:, 1])
    return float(np.mean([sk.roc_auc_score(y == k, score[:, k]) for k in range(score.shape[1])]))


def classification_metrics(y, pred, score=None):
    kw = {"average": "macro", "zero_division": 0}
    return {"Accuracy": sk.accuracy_score(y, pred), "Precision": sk.precision_score(y, pred, **kw),
            "Recall": sk.recall_score(y, pred, **kw), "F1_macro": sk.f1_score(y, pred, **kw),
            "ROC_AUC": np.nan if score is None else auc_score(y, score)}


def cluster_metrics(X, labels, reference=None, sample=5000, seed=42):
    """Silhouette tính trên mẫu cố định; nhiễu (-1) bị loại khỏi silhouette/Davies-Bouldin."""
    m = labels >= 0
    out = {"n_clusters": int(len(np.unique(labels[m]))), "noise_ratio": float(1 - m.mean()),
           "Silhouette": np.nan, "Davies_Bouldin": np.nan}
    if out["n_clusters"] >= 2:
        n = min(sample, int(m.sum()))
        out["Silhouette"] = sk.silhouette_score(X[m], labels[m], sample_size=n, random_state=seed)
        out["Davies_Bouldin"] = sk.davies_bouldin_score(X[m], labels[m])
    if reference is not None:
        out["ARI"] = sk.adjusted_rand_score(reference, labels)
    return out


def timed(fn, *args):
    t = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t


class Recorder:
    """Ghi kết quả của một notebook ra reports/metrics/<name>.json để notebook so sánh đọc lại."""

    def __init__(self, name):
        self.name, self.rows, self.checks = name, [], []

    def add(self, task, model, impl, split, values, params=None, fit_time=None, predict_time=None):
        self.rows.append({"task": task, "model": model, "impl": impl, "split": split, "params": params or {},
                          "fit_time": fit_time, "predict_time": predict_time,
                          **{k: (None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)) for k, v in values.items()}})
        return values

    def check(self, model, criterion, value, threshold, passed):
        """Ghi kết quả đối chiếu Cách 1 và Cách 2, rồi assert."""
        self.checks.append({"model": model, "criterion": criterion, "value": float(value),
                            "threshold": threshold, "passed": bool(passed)})
        print(f"[{'ĐẠT' if passed else 'HỎNG'}] {model} – {criterion}: {value:.6g} (ngưỡng {threshold})")
        assert passed, f"{model}: {criterion} = {value}, ngưỡng {threshold}"

    def table(self, split=None):
        d = pd.DataFrame([r for r in self.rows if split is None or r["split"] == split])
        return d.drop(columns=["params"]).dropna(axis=1, how="all").round(4)

    def save(self):
        METRICS.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"results": self.rows, "checks": self.checks}, ensure_ascii=False, indent=1, default=float)
        (METRICS / f"{self.name}.json").write_text(text, encoding="utf-8")
        print("Đã ghi", f"reports/metrics/{self.name}.json")


def scores_of(model, X):
    """Điểm dùng cho ROC-AUC: xác suất nếu có, ngược lại là khoảng cách có dấu tới biên."""
    return model.predict_proba(X) if hasattr(model, "predict_proba") else model.decision_function(X)


def record_classifiers(rec, task, name, runs, sets, params):
    """runs: [(cách, model, thời gian fit, thời gian predict)]; sets: [(tên tập, X, y)]."""
    for impl, m, tf, tp in runs:
        for split, X, y in sets:
            rec.add(task, name, impl, split, classification_metrics(y, m.predict(X), scores_of(m, X)), params, tf, tp)


EXTENSION = ("multitask", "multimodal")  # notebook 07: báo cáo riêng, không trộn vào bảng các mô hình trước
AUDIT = ("reliability",)  # notebook 06/04: chỉ có phép kiểm tra, không có kết quả mô hình


def load_results(extension=False):
    """extension=True: chỉ đọc kết quả của phần mở rộng Multi-task và Multimodal."""
    rows, checks = [], []
    for p in sorted(METRICS.glob("*.json")):
        if p.stem in AUDIT or (p.stem in EXTENSION) != extension:
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        rows += [{"notebook": p.stem, **r} for r in d["results"]]
        checks += [{"notebook": p.stem, **c} for c in d["checks"]]
    return pd.DataFrame(rows), pd.DataFrame(checks)


def relative_gradient_error(loss, theta, grad, eps=1e-6):
    """So gradient giải tích với sai phân trung tâm: ‖g − ĝ‖ / (‖g‖ + ‖ĝ‖)."""
    theta = np.asarray(theta, float)
    num = np.zeros_like(theta)
    for i in np.ndindex(theta.shape):
        up, down = theta.copy(), theta.copy()
        up[i] += eps
        down[i] -= eps
        num[i] = (loss(up) - loss(down)) / (2 * eps)
    return float(np.linalg.norm(num - grad) / (np.linalg.norm(num) + np.linalg.norm(grad)))
