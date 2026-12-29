"""Đọc dữ liệu thô và tạo bảng đặc trưng mức (sinh viên × lần học) tại một ngày cắt.

Nguyên tắc chống rò rỉ theo thời gian: đặc trưng chỉ dùng sự kiện có ngày <= cutoff,
biến mục tiêu chỉ dùng sự kiện sau cutoff hoặc kết quả cuối khóa.
"""
import re

import numpy as np
import pandas as pd

from .config import CLICK_KINDS, CLICK_TYPES, CUTOFF, KEY, RAW, SEQ_DAYS

OULAD = RAW / "oulad"
SMS_FILE = RAW / "sms" / "SMSSpamCollection"
NUMERIC_AS_TEXT = ["date", "score", "date_registration", "date_unregistration", "week_from", "week_to"]


def load_table(name, clean=True):
    """Đọc một bảng OULAD (trừ studentVle). clean=True: '?' -> NaN và ép lại kiểu số."""
    df = pd.read_csv(OULAD / f"{name}.csv")
    if not clean:
        return df
    df = df.replace({"?": np.nan, "": np.nan})
    for c in df.columns:
        if c in NUMERIC_AS_TEXT:
            df[c] = pd.to_numeric(df[c], errors="raise").astype(float)
        elif df[c].dtype.kind not in "if":
            df[c] = df[c].str.strip()
    if "imd_band" in df:
        df["imd_band"] = df["imd_band"].replace({"10-20": "10-20%"})  # danh mục ghi thiếu dấu %
    return df


def iter_vle(chunksize=1_000_000):
    """Đọc studentVle.csv (10,6 triệu dòng) theo khối để không tràn bộ nhớ."""
    dtype = {"code_module": "category", "code_presentation": "category", "id_student": "int32",
             "id_site": "int32", "date": "int16", "sum_click": "int32"}
    yield from pd.read_csv(OULAD / "studentVle.csv", chunksize=chunksize, dtype=dtype)


def _enrolled_clicks(enrol, cutoff):
    """Duyệt nhật ký VLE đến hết ngày cutoff, chỉ giữ sinh viên có trong `enrol`.

    Trả về từng khối (dòng của enrol, loại học liệu, ngày, số lượt nhấp, mã học liệu); loại là chỉ số trong CLICK_KINDS.
    """
    pres = pd.Series(range(22), index=pd.MultiIndex.from_frame(load_table("courses")[KEY[:2]]))
    pid = pres.reindex(pd.MultiIndex.from_frame(enrol[KEY[:2]])).to_numpy()
    key = pid.astype(np.int64) * 10**8 + enrol["id_student"].to_numpy()
    order = np.argsort(key)
    skey = key[order]
    vle = load_table("vle").drop_duplicates("id_site").set_index("id_site")["activity_type"]
    site_kind = vle.map({k: i for i, k in enumerate(CLICK_TYPES)}).fillna(len(CLICK_TYPES)).astype(int)
    for ch in iter_vle():
        ch = ch[ch["date"] <= cutoff]
        if ch.empty:
            continue
        mod = ch["code_module"].cat.categories.to_numpy()[ch["code_module"].cat.codes]
        prs = ch["code_presentation"].cat.categories.to_numpy()[ch["code_presentation"].cat.codes]
        k = pd.Series(mod + "|" + prs)
        codes, uniq = pd.factorize(k)
        lookup = np.array([pres[tuple(u.split("|"))] for u in uniq])
        k = lookup[codes].astype(np.int64) * 10**8 + ch["id_student"].to_numpy()
        pos = np.searchsorted(skey, k).clip(0, len(enrol) - 1)
        ok = skey[pos] == k
        ch = ch[ok]
        kind = site_kind.reindex(ch["id_site"]).fillna(len(CLICK_TYPES)).to_numpy(int)
        yield order[pos[ok]], kind, ch["date"].to_numpy(int), ch["sum_click"].to_numpy(), ch["id_site"].to_numpy()


def daily_clicks(enrol, cutoff=CUTOFF, days=SEQ_DAYS):
    """Chuỗi lượt nhấp (sinh viên × loại học liệu × ngày) của `days` ngày cuối, ngày cuối cùng là cutoff."""
    out = np.zeros((len(enrol), len(CLICK_KINDS), days), np.float32)
    start = cutoff - days + 1
    for row, kind, date, c, _ in _enrolled_clicks(enrol, cutoff):
        m = date >= start
        np.add.at(out, (row[m], kind[m], date[m] - start), c[m].astype(np.float32))
    return out


def vle_features(enrol, cutoff=CUTOFF):
    """Tổng hợp nhật ký VLE đến hết ngày cutoff cho từng dòng của `enrol` (cột KEY)."""
    n, kinds, first = len(enrol), CLICK_KINDS, -30
    clicks = np.zeros((n, len(kinds)))
    recent, before = np.zeros(n), np.zeros(n)
    active = np.zeros((n, cutoff - first + 1), dtype=bool)
    pairs = []
    for row, kind, d, c, site in _enrolled_clicks(enrol, cutoff):
        clicks += np.bincount(row * len(kinds) + kind, c, n * len(kinds)).reshape(n, -1)
        recent += np.bincount(row, c * (d > cutoff - 28), n)
        before += np.bincount(row, c * (d < 0), n)
        active[row, d - first] = True
        pairs.append(np.unique(row.astype(np.int64) * 10**7 + site))
    sites = np.bincount(np.unique(np.concatenate(pairs)) // 10**7, minlength=n)
    out = pd.DataFrame(clicks, columns=[f"clicks_{k}" for k in kinds], index=enrol.index)
    out.insert(0, "total_clicks", clicks.sum(1))
    out["active_days"] = active.sum(1).astype(float)
    out["clicks_per_active_day"] = out["total_clicks"] / out["active_days"].clip(lower=1)
    out["n_sites"] = sites.astype(float)
    out["clicks_last_28d"] = recent
    out["clicks_before_start"] = before
    last = np.where(active.any(1), active.shape[1] - 1 - active[:, ::-1].argmax(1) + first, first)
    out["days_since_last_active"] = (cutoff - last).astype(float)
    return out


def assessment_features(enrol, cutoff=CUTOFF):
    """Đặc trưng từ bài đánh giá đến hạn và đã nộp <= cutoff; mục tiêu điểm từ bài đến hạn sau cutoff."""
    a = load_table("assessments")
    a = a[a["assessment_type"] != "Exam"]
    due = (a[a["date"] <= cutoff].groupby(KEY[:2]).size().rename("n_due").reset_index())
    s = load_table("studentAssessment").merge(a, on="id_assessment", how="inner")
    base = enrol[KEY].merge(due, on=KEY[:2], how="left")
    base["n_due"] = base["n_due"].fillna(0)

    early = s[(s["date"] <= cutoff) & (s["date_submitted"] <= cutoff)]
    own = early[early["is_banked"] == 0].copy()
    own["delay"] = own["date_submitted"] - own["date"]
    f = own.groupby(KEY).agg(n_submitted=("id_assessment", "size"), early_score_mean=("score", "mean"),
                             early_score_min=("score", "min"), mean_delay=("delay", "mean"))
    f["n_banked"] = early[early["is_banked"] == 1].groupby(KEY).size()
    f = f.reindex(pd.MultiIndex.from_frame(base[KEY]))
    banked = early[early["is_banked"] == 1].groupby(KEY).size()
    base["n_banked"] = banked.reindex(f.index).fillna(0).to_numpy(float)
    base["n_submitted"] = f["n_submitted"].fillna(0).to_numpy(float)
    base["submit_rate"] = ((base["n_submitted"] + base["n_banked"]) / base["n_due"].clip(lower=1)).clip(upper=1)
    for c in ["early_score_mean", "early_score_min", "mean_delay"]:
        base[c] = f[c].to_numpy(float)

    late = s[(s["date"] > cutoff) & (s["date_submitted"] > cutoff) & (s["is_banked"] == 0) & s["score"].notna()].copy()
    # Môn GGG có toàn bộ trọng số bằng 0 -> dùng trung bình đều cho khóa có tổng trọng số bằng 0.
    late_a = a[a["date"] > cutoff]
    total = late_a.groupby(KEY[:2])["weight"].transform("sum")
    w = pd.Series(np.where(total > 0, late_a["weight"], 1.0), index=late_a["id_assessment"])
    late["w"] = late["id_assessment"].map(w)
    late["ws"] = late["w"] * late["score"]
    g = late.groupby(KEY)[["ws", "w"]].sum()
    score = (g["ws"] / g["w"].where(g["w"] > 0)).reindex(f.index)
    base["score_after"] = score.to_numpy(float)
    return base.drop(columns=KEY).set_index(enrol.index)


def build_enrolments(cutoff=CUTOFF):
    """Quần thể: sinh viên còn đang học tại ngày cutoff. Trả về (bảng, nhật ký lọc)."""
    info = load_table("studentInfo")
    df = info.merge(load_table("studentRegistration"), on=KEY, how="left", validate="one_to_one")
    log = [("Tổng số lượt đăng ký", len(df))]
    df = df.drop_duplicates()
    log.append(("Sau khi loại dòng trùng", len(df)))
    unknown = (df["final_result"] == "Withdrawn") & df["date_unregistration"].isna()
    df = df[~unknown]
    log.append(("Sau khi loại 'Withdrawn' không rõ ngày rút", len(df)))
    df = df[~(df["date_unregistration"] <= cutoff)]
    log.append((f"Sau khi loại sinh viên đã rút trước hoặc trong ngày {cutoff}", len(df)))
    df = df[~(df["date_registration"] > cutoff)]
    log.append((f"Sau khi loại sinh viên đăng ký sau ngày {cutoff}", len(df)))
    return df.reset_index(drop=True), log


def build_features(cutoff=CUTOFF):
    """Bảng đặc trưng + mục tiêu. date_unregistration bị bỏ vì làm lộ kết quả."""
    df, log = build_enrolments(cutoff)
    df = df.merge(load_table("courses"), on=KEY[:2], how="left")
    df["semester"] = df["code_presentation"].str[-1]
    df = pd.concat([df, vle_features(df, cutoff), assessment_features(df, cutoff)], axis=1)
    df["at_risk"] = df["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
    return df.drop(columns=["date_unregistration"]), log


# --- SMS ---------------------------------------------------------------------------------------

def load_sms():
    rows = [line.split("\t", 1) for line in SMS_FILE.read_text(encoding="utf-8").split("\n") if line]
    return pd.DataFrame(rows, columns=["label", "text"])


def tokenize(text):
    """Làm sạch và tách từ: chữ thường, gom URL / tiền tệ / số thành token chung."""
    t = text.lower()
    t = re.sub(r"(https?://\S+|www\.\S+)", " _url_ ", t)
    t = re.sub(r"&(lt|gt|amp);", " ", t)
    t = re.sub(r"[£$€]", " _money_ ", t)
    t = re.sub(r"\d{5,}", " _longnum_ ", t)
    t = re.sub(r"\d+", " _num_ ", t)
    return re.findall(r"_[a-z]+_|[a-z]+(?:'[a-z]+)?|!", t)
