"""Chia tập, tiền xử lý bảng (chỉ học tham số từ Train) và nạp dữ liệu đã xử lý."""
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import CLICK_TYPES, PROCESSED, RESULT_ORDER, SEED

NUMERIC = ["num_of_prev_attempts", "studied_credits", "date_registration", "module_presentation_length",
           "total_clicks", *[f"clicks_{k}" for k in CLICK_TYPES], "clicks_other", "active_days",
           "clicks_per_active_day", "n_sites", "clicks_last_28d", "clicks_before_start",
           "days_since_last_active", "n_due", "n_submitted", "n_banked", "submit_rate",
           "early_score_mean", "early_score_min", "mean_delay"]
NOMINAL = ["code_module", "semester", "region", "gender", "disability"]
ORDINAL = {
    "age_band": ["0-35", "35-55", "55<="],
    "highest_education": ["No Formal quals", "Lower Than A Level", "A Level or Equivalent",
                          "HE Qualification", "Post Graduate Qualification"],
    "imd_band": [f"{i}-{i + 10}%" for i in range(0, 100, 10)],
}
FEATURES = NUMERIC + NOMINAL + list(ORDINAL)
# Đặc trưng bảng được tổng hợp từ nhật ký nhấp chuột; phần còn lại là hồ sơ, khóa học và bài đánh giá
CLICK_FEATURES = ["total_clicks", *[f"clicks_{k}" for k in CLICK_TYPES], "clicks_other", "active_days", "clicks_per_active_day",
                  "n_sites", "clicks_last_28d", "clicks_before_start", "days_since_last_active"]
CLUSTER_FEATURES = ["total_clicks", "active_days", "clicks_per_active_day", "n_sites",
                    "clicks_last_28d", "clicks_before_start", "days_since_last_active"]


# --- Chia tập ------------------------------------------------------------------------------------

def split_groups(y, groups, seed=SEED):
    """70/15/15 có phân tầng theo y; mọi dòng của cùng một sinh viên nằm trong cùng một tập.

    20 fold (mỗi fold 5%): 3 fold Test, 3 fold Validation, 14 fold Train.
    """
    part = np.empty(len(y), dtype=object)
    folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    for i, (_, idx) in enumerate(folds.split(np.zeros(len(y)), y, groups)):
        part[idx] = "test" if i < 3 else "val" if i < 6 else "train"
    return part


def cv_splits(y, groups, n_splits=5, seed=SEED):
    """5-fold trên Train, giữ nguyên nhóm sinh viên. y liên tục được chia 10 khoảng để phân tầng."""
    y = np.asarray(y)
    if y.dtype.kind == "f":
        y = pd.qcut(y, 10, labels=False, duplicates="drop")
    return list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))


# --- Tiền xử lý ----------------------------------------------------------------------------------

class TabularPreprocessor:
    """Điền thiếu -> log1p -> cắt ngưỡng IQR -> mã hóa -> Min-Max. Mọi tham số chỉ học trong fit()."""

    def __init__(self, numeric=NUMERIC, nominal=NOMINAL, ordinal=ORDINAL, skew_limit=1.0, iqr_k=3.0, corr_limit=0.95):
        self.numeric, self.nominal, self.ordinal = list(numeric), list(nominal), dict(ordinal)
        self.skew_limit, self.iqr_k, self.corr_limit = skew_limit, iqr_k, corr_limit

    def _to_numeric(self, df):
        out = pd.DataFrame(index=df.index)
        for c in self.numeric:
            out[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        for c, order in self.ordinal.items():
            out[c] = df[c].map({v: i for i, v in enumerate(order)}).astype(float)
        return out.replace([np.inf, -np.inf], np.nan)

    def _transform_numeric(self, num):
        flags = {f"{c}_missing": num[c].isna().astype(float) for c in self.missing_cols_}
        num = num.fillna(self.fill_)
        for c in self.log_cols_:
            num[c] = np.log1p(num[c].clip(lower=0))
        for c, (lo, hi) in self.clip_.items():
            num[c] = num[c].clip(lo, hi)
        return num.assign(**flags)

    def _one_hot(self, df):
        cols = {}
        for c, cats in self.categories_.items():
            for v in cats[1:] if len(cats) == 2 else cats:  # biến nhị phân chỉ cần một cột
                cols[f"{c}={v}"] = (df[c] == v).astype(float)
        return pd.DataFrame(cols, index=df.index)

    def fit(self, df):
        num = self._to_numeric(df)
        self.missing_cols_ = [c for c in num if num[c].isna().any() and not num[c].isna().all()]
        self.fill_ = {c: (num[c].mode().iloc[0] if c in self.ordinal else num[c].median())
                      if num[c].notna().any() else 0.0 for c in num}
        filled = num.fillna(self.fill_)
        self.log_cols_ = [c for c in self.numeric if filled[c].min() >= 0 and filled[c].skew() > self.skew_limit]
        filled[self.log_cols_] = np.log1p(filled[self.log_cols_])
        self.clip_ = {}
        for c in self.numeric:
            q1, q3 = filled[c].quantile([0.25, 0.75])
            if q3 > q1:  # IQR = 0 (vd. num_of_prev_attempts): ngưỡng IQR vô nghĩa, giữ nguyên
                # Cột không âm có cận dưới tự nhiên là 0 ("không hoạt động", "chưa nộp"): chỉ cắt phía trên
                low = -np.inf if num[c].min() >= 0 else q1 - self.iqr_k * (q3 - q1)
                self.clip_[c] = (low, q3 + self.iqr_k * (q3 - q1))
        self.categories_ = {c: sorted(df[c].dropna().unique()) for c in self.nominal}

        full = pd.concat([self._transform_numeric(num), self._one_hot(df)], axis=1)
        self.constant_ = [c for c in full if full[c].nunique() <= 1]
        corr = full.drop(columns=self.constant_).corr().abs()
        self.collinear_ = {}
        for j, c in enumerate(corr):
            for p in corr.columns[:j]:
                if p not in self.collinear_ and corr.loc[p, c] > self.corr_limit:
                    self.collinear_[c] = (p, round(float(corr.loc[p, c]), 3))
                    break
        keep = full.drop(columns=list(self.collinear_))
        self.min_, self.max_ = keep.min(), keep.max()
        self.feature_names_ = list(keep.columns)
        return self

    def transform(self, df):
        full = pd.concat([self._transform_numeric(self._to_numeric(df)), self._one_hot(df)], axis=1)
        x = full[self.feature_names_].to_numpy(float)
        lo, span = self.min_.to_numpy(), (self.max_ - self.min_).to_numpy()
        return np.where(span > 0, (x - lo) / np.where(span > 0, span, 1.0), 0.0)

    def fit_transform(self, df):
        return self.fit(df).transform(df)


class SequenceScaler:
    """Chuỗi lượt nhấp (dòng × kênh × ngày): log1p rồi chia cho giá trị lớn nhất của từng kênh trên Train.

    Giá trị nhỏ nhất luôn là 0 nên đây chính là Min-Max; số 0 vẫn giữ nghĩa "không hoạt động".
    """

    def fit(self, q):
        top = np.log1p(q.max(axis=(0, 2), keepdims=True).astype(np.float32))
        self.max_ = np.where(top > 0, top, 1).astype(np.float32)
        return self

    def transform(self, q):
        return np.log1p(q.astype(np.float32)) / self.max_


# --- Nạp dữ liệu đã xử lý ------------------------------------------------------------------------

def target(df, task):
    if task == "regression":
        return df["score_after"].to_numpy(float)
    if task == "binary":
        return df["at_risk"].to_numpy(int)
    return df["final_result"].map({r: i for i, r in enumerate(RESULT_ORDER)}).to_numpy(int)


def load_features():
    """Bảng đặc trưng thô (chưa chuẩn hóa) kèm cột split, do notebook EDA ghi ra."""
    return pd.read_pickle(PROCESSED / "features.pkl")


def load_task(task, with_test=False):
    """Trả về dict X/y theo tập. Test chỉ được nạp khi yêu cầu rõ ràng (ô đánh giá cuối notebook)."""
    d = joblib.load(PROCESSED / f"{task}.joblib")
    out = {k: d[k] for k in ("X_train", "y_train", "X_val", "y_val", "names", "folds")}
    if with_test:
        out.update(X_test=d["X_test"], y_test=d["y_test"])
    return out


class JointData:
    """Dữ liệu cho mạng nhiều đầu ra: bảng X, chuỗi lượt nhấp Q, nhãn nguy cơ y và điểm s (NaN = không có nhãn điểm).

    X lấy từ binary.joblib nên trùng từng dòng, từng fold với các mô hình phân loại nhị phân. Chuỗi được chuẩn hóa
    bằng SequenceScaler học trên Train; ở mỗi fold thì học lại trên phần huấn luyện của fold đó.
    """

    def __init__(self, with_seq=True):
        self.table, self.with_seq = joblib.load(PROCESSED / "binary.joblib"), with_seq
        self.extra = joblib.load(PROCESSED / "joint.joblib")
        self.names = self.table["names"]
        self.scaler = SequenceScaler().fit(self.extra["q_train"]) if with_seq else None

    def _pack(self, X, y, s, q, scaler):
        return ((X, scaler.transform(q)) if self.with_seq else X), y, s

    def split(self, part):
        """((X, Q), y, s) của "train", "val" hoặc "test"; không dùng chuỗi thì phần đầu chỉ là X."""
        return self._pack(self.table[f"X_{part}"], self.table[f"y_{part}"], self.extra[f"s_{part}"], self.extra[f"q_{part}"], self.scaler)

    def folds(self):
        """Sinh lần lượt từng fold để không giữ năm bản sao của chuỗi trong bộ nhớ."""
        s, q = self.extra["s_train"], self.extra["q_train"]
        for (a, b), (Xa, ya, Xb, yb) in zip(self.extra["folds"], self.table["folds"]):
            sc = SequenceScaler().fit(q[a]) if self.with_seq else None
            yield (*self._pack(Xa, ya, s[a], q[a], sc), *self._pack(Xb, yb, s[b], q[b], sc))


# --- Bag of Words --------------------------------------------------------------------------------

class CountVectorizerNP:
    """Từ điển lập từ Train (từ xuất hiện trong >= min_df tin), ma trận đếm; từ lạ bị bỏ qua."""

    def __init__(self, tokenizer, min_df=2):
        self.tokenizer, self.min_df = tokenizer, min_df

    def fit(self, texts):
        df = {}
        for t in texts:
            for w in set(self.tokenizer(t)):
                df[w] = df.get(w, 0) + 1
        self.vocab_ = {w: i for i, w in enumerate(sorted(w for w, c in df.items() if c >= self.min_df))}
        return self

    def transform(self, texts):
        X = np.zeros((len(texts), len(self.vocab_)), dtype=np.int32)
        for i, t in enumerate(texts):
            for w in self.tokenizer(t):
                j = self.vocab_.get(w)
                if j is not None:
                    X[i, j] += 1
        return X
