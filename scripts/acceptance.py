"""Chạy sáu notebook và pytest, không xóa dữ liệu cũ. --tests chỉ chạy kiểm thử."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests", action="store_true")
    args = parser.parse_args()
    if not args.tests:
        subprocess.run([sys.executable, "scripts/run_notebooks.py"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
