"""Từ điển dữ liệu: nguồn, giấy phép và ý nghĩa từng cột."""
import pandas as pd

from . import data

SOURCES = {
    "OULAD": {
        "Tên": "Open University Learning Analytics Dataset",
        "Nguồn": "https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset",
        "Giấy phép": "CC BY 4.0",
        "Trích dẫn": "Kuzilek J., Hlosta M., Zdrahal Z. (2017). Open University Learning Analytics dataset. Scientific Data 4:170171.",
    },
    "SMS": {
        "Tên": "SMS Spam Collection v.1",
        "Nguồn": "https://archive.ics.uci.edu/dataset/228/sms+spam+collection",
        "Giấy phép": "CC BY 4.0",
        "Trích dẫn": "Almeida T.A., Gómez Hidalgo J.M., Yamakami A. (2011). Contributions to the study of SMS Spam Filtering. ACM DocEng'11.",
    },
}

_COMMON = {
    "code_module": "Mã môn học (AAA–GGG)",
    "code_presentation": "Lần mở môn: năm + B (khai giảng tháng 2) hoặc J (tháng 10)",
    "id_student": "Mã định danh sinh viên",
}
COLUMNS = {
    "courses": {**{k: _COMMON[k] for k in ("code_module", "code_presentation")},
                "module_presentation_length": "Độ dài khóa học (ngày)"},
    "assessments": {**{k: _COMMON[k] for k in ("code_module", "code_presentation")},
                    "id_assessment": "Mã bài đánh giá",
                    "assessment_type": "Loại bài: TMA (giảng viên chấm), CMA (máy chấm), Exam (thi cuối kỳ)",
                    "date": "Hạn nộp, tính bằng số ngày từ khai giảng",
                    "weight": "Trọng số (%); bài thi tính riêng 100%"},
    "vle": {"id_site": "Mã học liệu trên hệ thống học trực tuyến (VLE)",
            **{k: _COMMON[k] for k in ("code_module", "code_presentation")},
            "activity_type": "Loại học liệu (oucontent, forumng, quiz…)",
            "week_from": "Tuần dự kiến bắt đầu dùng học liệu", "week_to": "Tuần dự kiến ngừng dùng học liệu"},
    "studentInfo": {**_COMMON, "gender": "Giới tính (M/F)", "region": "Vùng cư trú khi học",
                    "highest_education": "Trình độ cao nhất khi nhập học (có thứ tự)",
                    "imd_band": "Nhóm chỉ số thiếu thốn IMD của nơi ở (có thứ tự; 0-10% là khó khăn nhất)",
                    "age_band": "Nhóm tuổi (có thứ tự)", "num_of_prev_attempts": "Số lần đã học môn này trước đó",
                    "studied_credits": "Tổng số tín chỉ đang học", "disability": "Có khai báo khuyết tật (Y/N)",
                    "final_result": "BIẾN MỤC TIÊU: Pass, Distinction, Fail, Withdrawn"},
    "studentRegistration": {**_COMMON,
                            "date_registration": "Ngày đăng ký so với khai giảng (âm = đăng ký trước)",
                            "date_unregistration": "Ngày rút khỏi môn (trống = không rút). LÀM LỘ mục tiêu"},
    "studentAssessment": {"id_assessment": "Mã bài đánh giá", "id_student": _COMMON["id_student"],
                          "date_submitted": "Ngày nộp so với khai giảng",
                          "is_banked": "1 = điểm được chuyển từ lần học trước",
                          "score": "Điểm 0–100, dưới 40 là rớt. NGUỒN của mục tiêu hồi quy score_after"},
    "studentVle": {**_COMMON, "id_site": "Mã học liệu", "date": "Ngày tương tác so với khai giảng",
                   "sum_click": "Số lượt nhấp vào học liệu trong ngày"},
    "sms": {"label": "BIẾN MỤC TIÊU: ham (hợp lệ) hoặc spam", "text": "Nội dung tin nhắn tiếng Anh"},
}


def raw_shapes():
    """Số dòng, số cột thực đếm từ file (không chép từ tài liệu)."""
    shapes = {n: data.load_table(n, clean=False).shape for n in COLUMNS if n not in ("studentVle", "sms")}
    n_vle, n_col = 0, 0
    with open(data.OULAD / "studentVle.csv", "rb") as f:
        n_col = f.readline().count(b",") + 1
        for block in iter(lambda: f.read(1 << 24), b""):
            n_vle += block.count(b"\n")
    shapes["studentVle"] = (n_vle, n_col)
    shapes["sms"] = data.load_sms().shape
    return pd.DataFrame(shapes, index=["Số dòng", "Số cột"]).T


def dictionary():
    return pd.DataFrame([(t, c, d) for t, cols in COLUMNS.items() for c, d in cols.items()],
                        columns=["Bảng", "Cột", "Ý nghĩa"])


def write_markdown(path):
    """Ghi data/DATA_DICTIONARY.md. Chạy: python -m src.schema"""
    shapes, cols, out = raw_shapes(), dictionary(), ["# Từ điển dữ liệu", ""]
    for name, s in SOURCES.items():
        out += [f"## {s['Tên']}", "", *[f"- {k}: {s[k]}" for k in ("Nguồn", "Giấy phép", "Trích dẫn")], ""]
        for t in [t for t in COLUMNS if (t == "sms") == (name == "SMS")]:
            rows, n = shapes.loc[t, ["Số dòng", "Số cột"]]
            out += [f"### {t} ({rows:,} dòng × {n} cột)".replace(",", " "), "", "| Cột | Ý nghĩa |", "|---|---|"]
            out += [f"| `{c}` | {d} |" for c, d in cols.loc[cols["Bảng"] == t, ["Cột", "Ý nghĩa"]].to_numpy()] + [""]
    path.write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    write_markdown(data.RAW.parent / "DATA_DICTIONARY.md")
