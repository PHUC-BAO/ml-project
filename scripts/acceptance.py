"""Nghiệm thu: chạy lại mọi thứ từ đầu, so với lần chạy trước, chạy pytest và ghi reports/test_report.md.

    python scripts/acceptance.py            # xóa sản phẩm sinh ra, chạy lại toàn bộ notebook rồi test (khoảng 20 phút)
    python scripts/acceptance.py --tests    # chỉ chạy pytest và ghi lại báo cáo
"""
import json
import math
import platform
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import FIGURES, METRICS, MODELS, PROCESSED  # noqa: E402

STATE = METRICS / "reproducibility.txt"


def snapshot():
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in METRICS.glob("*.json")}


def compare(old, new, path="", out=None):
    """Liệt kê khác biệt, bỏ qua thời gian. Số thực cho phép sai lệch tương đối 1e-6 do làm tròn khi chạy đa luồng."""
    out = [] if out is None else out
    if isinstance(old, dict) and isinstance(new, dict):
        for k in sorted(old.keys() | new.keys()):
            if k not in ("fit_time", "predict_time"):
                compare(old.get(k), new.get(k), f"{path}/{k}", out)
    elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        for i, (a, b) in enumerate(zip(old, new)):
            compare(a, b, f"{path}[{i}]", out)
    elif isinstance(old, float) and isinstance(new, float):
        if not math.isclose(old, new, rel_tol=1e-6, abs_tol=1e-9):
            out.append(f"{path}: {old} → {new}")
    elif old != new:
        out.append(f"{path}: {old} → {new}")
    return out


def rerun():
    old = snapshot()
    for folder, pattern in [(PROCESSED, "*.*"), (METRICS, "*.*"), (FIGURES, "*.png")]:
        for p in folder.glob(pattern):
            if p.name != ".gitkeep":
                p.unlink()
    t = time.time()
    if subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "scripts" / "run_notebooks.py")], cwd=ROOT).returncode:
        sys.exit("Có notebook hỏng.")
    stale = [p.name for p in MODELS.glob("*.joblib") if p.stat().st_mtime < t]  # không xóa trước để demo đang mở không bị gián đoạn
    if stale:
        sys.exit(f"Mô hình demo chưa được tạo lại: {stale}")
    new = snapshot()
    diff = compare(old, {k: v for k, v in new.items() if k in old}) if old else None  # file mới chưa có gì để so
    added = sorted(new.keys() - old.keys())
    n = len(list((ROOT / "notebooks").glob("0*/*.ipynb")))
    lines = [f"Notebook chạy sạch từ đầu: {n}/{n}", f"Thời gian: {(time.time() - t) / 60:.1f} phút"]
    lines.append("So với lần chạy trước: chưa có lần chạy trước" if diff is None else f"So với lần chạy trước ({len(old)} file kết quả): {len(diff)} khác biệt")
    if old and added:
        lines.append(f"File kết quả mới, chưa có lần chạy trước để so: {', '.join(added)}")
    STATE.write_text("\n".join(lines + (diff or [])[:50]), encoding="utf-8")
    print("\n".join(lines + (diff or [])[:50]))


def run_tests():
    xml = METRICS / "pytest.xml"
    code = subprocess.run([sys.executable, "-m", "pytest", "-q", f"--junitxml={xml}"], cwd=ROOT).returncode
    suite = ET.parse(xml).getroot().find("testsuite")
    groups = {}
    for c in suite.iter("testcase"):
        g = groups.setdefault(c.get("classname").split(".")[-1], [0, 0, 0])
        g[1 if c.find("failure") is not None or c.find("error") is not None else 2 if c.find("skipped") is not None else 0] += 1
    xml.unlink()
    checks = [c for d in snapshot().values() for c in d["checks"]]
    total = [sum(g[i] for g in groups.values()) for i in range(3)]
    text = ["# Báo cáo kiểm thử", "", f"Sinh tự động bởi `scripts/acceptance.py` ngày {time.strftime('%Y-%m-%d %H:%M')}, Python {platform.python_version()}, {platform.system()}.", "",
            "## 1. pytest", "", "| Nhóm test | Đạt | Hỏng | Bỏ qua |", "|---|---|---|---|",
            *[f"| `{k}.py` | {a} | {b} | {c} |" for k, (a, b, c) in groups.items()], f"| **Tổng** | **{total[0]}** | **{total[1]}** | **{total[2]}** |", "",
            "## 2. Restart & Run All", "", *([f"- {s}" for s in STATE.read_text(encoding="utf-8").splitlines()] if STATE.exists() else ["- Chưa chạy"]), "",
            f"## 3. Đối chiếu Cách 1 với Cách 2 và tính đúng của thuật toán: {sum(c['passed'] for c in checks)}/{len(checks)} đạt", "",
            "| Mô hình | Tiêu chí | Giá trị | Ngưỡng | Kết quả |", "|---|---|---|---|---|",
            *[f"| {c['model']} | {c['criterion']} | {c['value']:.4g} | {c['threshold']} | {'Đạt' if c['passed'] else 'HỎNG'} |" for c in checks], "",
            (ROOT / "reports" / "known_issues.md").read_text(encoding="utf-8").strip(), ""]
    (ROOT / "reports" / "test_report.md").write_text("\n".join(text), encoding="utf-8")
    print("Đã ghi reports/test_report.md")
    return code


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "--tests" not in sys.argv:
        rerun()
    sys.exit(run_tests())
