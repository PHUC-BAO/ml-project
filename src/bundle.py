"""Chuẩn bị số liệu đối chiếu cho giao diện, không huấn luyện lại."""
import joblib
import numpy as np
import pandas as pd

from .config import MODELS, PROCESSED
from .learning import tree_predict, distances


def load_bundle():
    train = pd.read_pickle(PROCESSED / "train.pkl")
    val = pd.read_pickle(PROCESSED / "val.pkl")
    prep = joblib.load(PROCESSED / "prep.joblib")
    linear = joblib.load(MODELS / "linear.joblib")
    tree = joblib.load(MODELS / "tree.joblib")
    km = joblib.load(MODELS / "clusters.joblib")

    # Mốc đối chiếu chỉ lấy từ người đạt môn trong Train.
    reference = {}
    cols = ["submit_rate", "early_score_mean", "active_days", "clicks_forumng"]
    for course, part in train[train.at_risk == 0].groupby("code_module"):
        reference[course] = part[cols].quantile([0.25, 0.5]).to_dict("list")
    Z = km["preprocessor"].transform(train)
    groups = distances(Z, km["centers"]).argmin(axis=1)
    rates = train.groupby(groups).at_risk.mean()
    km["profile"] = {"ty_le_nguy_co": dict(zip(km["names"], rates))}

    # Đánh giá từng ngưỡng bằng các dự đoán cố định trên Validation.
    y = val.at_risk.to_numpy() == 1
    p = tree_predict(tree["tree"], prep.transform(val))
    options = []
    for percent in range(20, 55):
        flagged = p >= percent / 100
        hit = (flagged & y).sum()
        options.append(dict(t=percent / 100, flagged=flagged.mean(),
                            precision=hit / max(1, flagged.sum()), recall=hit / y.sum()))
    n = y.sum()
    ranks = pd.Series(p).rank().to_numpy()
    auc = (ranks[y].sum() - n*(n+1)/2) / (n*(len(y)-n))
    return dict(**tree, linear=linear, prep=prep, high=0.56, reference=reference,
                regions=sorted(train.region.unique()), options=options, n_val=len(val),
                val_auc=auc, score_mae=linear["mae"], risk_name="Decision Tree",
                score_name="Linear Regression"), km
