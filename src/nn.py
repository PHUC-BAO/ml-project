"""Công cụ dùng chung cho hai notebook mạng nơ-ron: khởi tạo, Adam, thứ tự lô, đánh giá và dò siêu tham số.

Phần lõi (lan truyền xuôi, hàm mất mát, lan truyền ngược) nằm trong notebook.
"""
import copy
from itertools import chain

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import f1_score, r2_score

from .config import SEED


def glorot(rng, *shape):
    """Khởi tạo Glorot đều. Dense: (vào, ra). Conv1D: (kênh ra, kênh vào, độ rộng)."""
    fan = shape[0] + shape[1] if len(shape) == 2 else (shape[0] + shape[1]) * shape[2]
    lim = np.sqrt(6 / fan)
    return rng.uniform(-lim, lim, shape)


class Adam:
    """m ← β₁m + (1−β₁)g, v ← β₂v + (1−β₂)g², θ ← θ − η·m̂ / (√v̂ + ε)."""

    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(p) for k, p in params.items()}
        self.v = {k: np.zeros_like(p) for k, p in params.items()}

    def step(self, params, grads):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for k, g in grads.items():
            self.m[k] += (1 - self.b1) * (g - self.m[k])
            self.v[k] += (1 - self.b2) * (g * g - self.v[k])
            params[k] -= self.lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)


def epoch_batches(n, batch, epochs, seed=SEED):
    """Sinh thứ tự lô cho từng epoch. Hai cách dùng chung hàm này nên thấy dữ liệu theo cùng một thứ tự."""
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(n)
        yield [order[i:i + batch] for i in range(0, n, batch)]


def score_scale(s):
    """Trung bình và độ lệch chuẩn của điểm, chỉ tính trên các dòng huấn luyện có nhãn điểm (NaN = không có nhãn)."""
    return float(np.nanmean(s)), float(np.nanstd(s))


def joint_scores(y, s, p, s_hat):
    """F1 macro của nguy cơ, R² của điểm (chỉ trên dòng có nhãn điểm) và trung bình của hai số đó."""
    m = ~np.isnan(s)
    f1, r2 = f1_score(y, p >= 0.5, average="macro"), r2_score(s[m], s_hat[m])
    return {"risk": f1, "score": r2, "both": (f1 + r2) / 2}


def _score_config(make, params, tag, epochs, data):
    """Huấn luyện một cấu hình tới số epoch lớn nhất rồi chấm tại từng mốc."""
    i, k = tag
    Xa, ya, sa, Xb, yb, sb = data
    net, out = make({**params, "epochs": max(epochs)}).fit(Xa, ya, sa, keep=epochs), []
    for e in epochs:
        r = {"i": i, "epochs": e, "k": k, **joint_scores(yb, sb, *net.at(e).predict_both(Xb))}
        if k == "val":
            r |= {f"train_{m}": v for m, v in joint_scores(ya, sa, *net.at(e).predict_both(Xa)).items()}
        out.append(r)
    return out


def tune_joint(make, grid, epochs, folds, final, n_jobs=4):
    """Chấm mọi (cấu hình, số epoch) trên 5-fold của Train và trên Validation; trả về bảng điểm của từng fold.

    make(params) -> mạng có fit(X, y, s, keep) và at(epoch). `folds` sinh ra các bộ (Xa, ya, sa, Xb, yb, sb), `final`
    là bộ (Train, Validation) cùng dạng. Chạy bằng nhiều tiến trình, mỗi tiến trình một luồng: với lô nhỏ, chia luồng
    bên trong một phép nhân ma trận chậm hơn chạy song song nhiều cấu hình.
    """
    rows = []
    with parallel_config("loky", n_jobs=n_jobs, inner_max_num_threads=1), Parallel() as pool:
        for k, data in chain(enumerate(folds), [("val", final)]):
            for part in pool(delayed(_score_config)(make, g, (i, k), epochs, data) for i, g in enumerate(grid)):
                rows += part
    return pd.DataFrame(rows)


def summarise(res, grid, metric, where):
    """Gộp bảng của tune_joint cho các cấu hình thỏa `where` theo chỉ số `metric`; kết quả dùng được với tuning.pick.

    Thứ tự dòng: ít epoch trước, rồi theo thứ tự của lưới, nên pick(..., simpler="first") ưu tiên mô hình đơn giản hơn.
    """
    keep = [i for i, g in enumerate(grid) if where(g)]
    r = res[res.i.isin(keep)]
    key = ["epochs", "i"]
    cv, val = r[r.k != "val"].groupby(key)[metric], r[r.k == "val"].set_index(key).sort_index()
    t = pd.DataFrame({"train": val[f"train_{metric}"], "cv_mean": cv.mean(), "cv_se": cv.std() / np.sqrt(cv.size()), "val": val[metric]}).reset_index()
    full = [{**grid[i], "epochs": int(e)} for e, i in zip(t.epochs, t.i)]
    return pd.concat([pd.DataFrame(full), t[["train", "cv_mean", "cv_se", "val"]]], axis=1), full


def fold_scores(res, grid, params, metric):
    """Điểm từng fold của một cấu hình đã chọn, để so theo cặp giữa hai mô hình."""
    i = next(i for i, g in enumerate(grid) if all(params[k] == v for k, v in g.items()))
    return res[(res.i == i) & (res.epochs == params["epochs"]) & (res.k != "val")].sort_values("k")[metric].to_numpy(float)


class Snapshots:
    """Cho phép lấy lại mạng ở một epoch đã lưu: net.at(10)."""

    def at(self, epoch):
        net = copy.copy(self)
        net.P = self.saved[epoch]
        return net
