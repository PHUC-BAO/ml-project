"""Chọn siêu tham số: 5-fold trên Train lọc ứng viên, Validation quyết định trong nhóm đã lọc."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score, root_mean_squared_error


def f1_macro(y, p):
    return f1_score(y, p, average="macro")


def neg_rmse(y, p):
    return -root_mean_squared_error(y, p)


def tune(make, grid, d, score, n_jobs=4):
    """make(params, n_train) -> estimator có fit/predict. d là dict từ load_task (có folds)."""
    jobs = [(i, "cv", f) for i in range(len(grid)) for f in d["folds"]]
    jobs += [(i, "val", (d["X_train"], d["y_train"], d["X_val"], d["y_val"])) for i in range(len(grid))]

    def run(i, kind, data):
        Xa, ya, Xb, yb = data
        m = make(grid[i], len(ya)).fit(Xa, ya)
        return i, kind, score(yb, m.predict(Xb)), score(ya, m.predict(Xa)) if kind == "val" else np.nan

    res = pd.DataFrame(Parallel(n_jobs=n_jobs, prefer="threads")(delayed(run)(*j) for j in jobs),
                       columns=["i", "kind", "s", "train"])
    cv = res[res.kind == "cv"].groupby("i").s
    val = res[res.kind == "val"].set_index("i")
    out = pd.DataFrame(grid)
    out["train"], out["cv_mean"], out["cv_se"], out["val"] = val.train, cv.mean(), cv.std() / np.sqrt(len(d["folds"])), val.s
    return out


def pick(table, grid, simpler=None, tol=0.001):
    """Quy tắc chọn, áp dụng thống nhất cho mọi mô hình:

    1. Giữ ứng viên có cv_mean trong 1 sai số chuẩn của ứng viên tốt nhất (5-fold trên Train).
    2. Trong nhóm đó lấy điểm Validation cao nhất.
    3. Ứng viên kém không quá `tol` (0,1% tương đối) coi như hòa; nếu lưới được xếp theo độ phức tạp thì
       lấy mô hình đơn giản hơn: simpler="last" (cuối lưới đơn giản nhất) hoặc "first".
    """
    best = table.cv_mean.idxmax()
    ok = table.cv_mean >= table.cv_mean[best] - table.cv_se[best]
    val = table.val.where(ok)
    i = val.idxmax()
    if simpler:
        tied = val.index[val >= val[i] - tol * abs(val[i])]
        i = tied[-1] if simpler == "last" else tied[0]
    print(f"CV tốt nhất: {grid[best]} | Val tốt nhất: {grid[table.val.idxmax()]} | Chọn: {grid[i]} ({int(ok.sum())} ứng viên qua vòng CV)")
    return grid[i]
