"""Restart & Run All cho mọi notebook, ghi output tại chỗ.

    python scripts/run_notebooks.py                 # toàn bộ, đúng thứ tự
    python scripts/run_notebooks.py 03 05/01        # chỉ các notebook có đường dẫn khớp

Notebook 01–02 chạy tuần tự vì tạo dữ liệu cho phần sau; các notebook mô hình độc lập nhau nên
chạy song song (mặc định 3 tiến trình, đổi bằng biến môi trường NB_JOBS); tiếp theo là 07/01 và 07/02 (tự dùng
4 tiến trình khi dò siêu tham số nên chạy lần lượt), 06, và 07/03 vì notebook này đọc kết quả của mọi phần trước.
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nbformat
from nbconvert.preprocessors import CellExecutionError, ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]


def execute(path):
    t = time.time()
    nb = nbformat.read(path, as_version=4)
    try:
        ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(path.parent)}})
        status = "ĐẠT"
    except CellExecutionError as e:
        status = "HỎNG\n" + str(e)[-2500:]
    nbformat.write(nb, path)
    print(f"{path.relative_to(ROOT).as_posix():62s} {time.time() - t:6.0f}s  {status}", flush=True)
    return status == "ĐẠT"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    paths = sorted((ROOT / "notebooks").glob("0*/*.ipynb"))
    if sys.argv[1:]:
        paths = [p for p in paths if any(a in p.as_posix() for a in sys.argv[1:])]
    stage = {"01": [], "02": [], "models": [], "07": [], "06": [], "last": []}
    for p in paths:
        key = p.parent.name[:2]
        stage["last" if key == "07" and "comparison" in p.name else key if key in stage else "models"].append(p)
    # Notebook lâu nhất chạy trước để ba tiến trình kết thúc gần cùng lúc
    stage["models"].sort(key=lambda p: not any(s in p.name for s in ("svm", "knn", "lasso")))
    ok = True
    for name, group in stage.items():
        with ThreadPoolExecutor(int(os.environ.get("NB_JOBS", 3)) if name == "models" else 1) as ex:
            ok &= all(list(ex.map(execute, group)))
        if not ok:
            sys.exit("Dừng: có notebook hỏng.")
    print("Tất cả", len(paths), "notebook chạy sạch.")


if __name__ == "__main__":
    main()
