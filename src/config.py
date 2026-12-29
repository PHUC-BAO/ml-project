"""Hằng số dùng chung cho toàn dự án."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"
METRICS = ROOT / "reports" / "metrics"
MODELS = ROOT / "models"

SEED = 42
CUTOFF = 90  # chỉ dùng thông tin biết được đến hết ngày thứ 90 của khóa học (xem DECISIONS.md)

KEY = ["code_module", "code_presentation", "id_student"]
RESULT_ORDER = ["Withdrawn", "Fail", "Pass", "Distinction"]
RESULT_VI = {"Withdrawn": "Bỏ học", "Fail": "Rớt", "Pass": "Đạt", "Distinction": "Xuất sắc"}
RISK_VI = {0: "An toàn (Đạt/Xuất sắc)", 1: "Nguy cơ (Rớt/Bỏ học)"}
CLICK_TYPES = ["oucontent", "forumng", "homepage", "subpage", "resource", "url", "quiz"]
CLICK_KINDS = CLICK_TYPES + ["other"]  # tám loại học liệu, cũng là tám kênh của chuỗi thời gian
SEQ_DAYS = 112  # 16 tuần: từ ngày -21 đến hết ngày 90
