"""Chạy theo thứ tự 01 → 06. Ví dụ python scripts/run_notebooks.py 03 04."""
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parents[1]


def execute(path):
    print(path.name, flush=True)
    nb = nbformat.read(path, as_version=4)
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv[0] = sys.executable
    client = NotebookClient(nb, km=manager, timeout=1800)
    client.execute(cwd=str(path.parent), cleanup_kc=True)
    nbformat.write(nb, path)


if __name__ == "__main__":
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[key] = "1"
    paths = sorted((ROOT / "notebooks").glob("0*/*.ipynb"))
    if sys.argv[1:]:
        paths = [p for p in paths if p.parent.name.startswith(tuple(sys.argv[1:]))]
    if not paths:
        sys.exit("Chọn số thư mục từ 01 đến 06.")
    for path in paths:
        execute(path)
    print("OK", len(paths))
