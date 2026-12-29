"""Mọi notebook giữ output của một lần Restart & Run All sạch và có ô kiểm thử.

Việc chạy lại notebook do scripts/acceptance.py đảm nhận; test này xác nhận kết quả của lần chạy đó.
"""
import json

import nbformat
import pytest

from src.config import METRICS, ROOT

NOTEBOOKS = sorted((ROOT / "notebooks").glob("0*/*.ipynb"))
MODELS = {"01_linear_regression", "02_ridge", "03_lasso", "01_logistic_regression", "02_svm", "03_gaussian_nb", "04_knn",
          "05_decision_tree", "06_random_forest", "07_softmax_regression", "08_multinomial_nb", "01_kmeans", "02_dbscan",
          "01_multitask", "02_multimodal"}


def test_all_model_notebooks_exist():
    assert MODELS <= {p.stem for p in NOTEBOOKS}


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_ran_top_to_bottom(path):
    cells = [c for c in nbformat.read(path, 4).cells if c.cell_type == "code"]
    assert [c.execution_count for c in cells] == list(range(1, len(cells) + 1)), "Phải chạy đúng thứ tự từ đầu"
    outputs = [o for c in cells for o in c.outputs]
    assert not [o for o in outputs if o.output_type == "error"]
    noisy = [o.text for o in outputs if o.get("name") == "stderr" and "Warning" in o.text]
    assert not noisy, noisy[0][:300]
    source = "\n".join(c.source for c in cells)
    assert "assert " in source or "rec.check(" in source, "Thiếu ô kiểm thử"


@pytest.mark.parametrize("path", [p for p in NOTEBOOKS if p.stem in MODELS], ids=lambda p: p.stem)
def test_test_set_only_loaded_in_final_section(path):
    """Tập Test chỉ được nạp sau tiêu đề 'Đánh giá cuối trên Test'."""
    seen = False
    for c in nbformat.read(path, 4).cells:
        seen |= c.cell_type == "markdown" and "Đánh giá cuối trên Test" in c.source
        if c.cell_type == "code" and not seen:
            for bad in ("with_test=True", "X_test", "y_test", "s_test", "q_test", '"test"'):
                assert bad not in c.source, f"{bad} dùng trước phần đánh giá cuối"


@pytest.mark.parametrize("path", [p for p in NOTEBOOKS if p.stem in MODELS], ids=lambda p: p.stem)
def test_own_class_does_not_use_sklearn(path):
    """Trong thân các class tự xây dựng (Cách 1) không gọi scikit-learn; ở notebook mạng nơ-ron cũng không gọi PyTorch."""
    import ast
    code = "\n".join(c.source for c in nbformat.read(path, 4).cells if c.cell_type == "code")
    tree = ast.parse(code)
    imported = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("sklearn") for a in n.names}
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    own = [c for c in classes if {"fit", "predict", "labels_"} & ({f.name for f in c.body if isinstance(f, ast.FunctionDef)} | {"labels_"})]
    names = lambda c: {n.id for n in ast.walk(c) if isinstance(n, ast.Name)}
    if path.stem in ("01_multitask", "02_multimodal"):  # Cách 1 mang đuôi NP, Cách 2 mang đuôi Torch
        own = [c for c in own if c.name.endswith("NP")]
        imported |= {"torch", "nn"}
        assert not {"loss_grad", "forward", "fit"} - {f.name for c in own for f in c.body if isinstance(f, ast.FunctionDef)}
        helpers = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in ("sigmoid", "conv1d", "conv1d_back", "conv1d_input_grad")]
        assert not [f.name for f in helpers if names(f) & imported]
    assert own
    for c in own:
        assert not names(c) & imported, (c.name, names(c) & imported)


def test_all_model_checks_passed():
    files = list(METRICS.glob("*.json"))
    assert len(files) >= 16
    checks = [c for p in files for c in json.loads(p.read_text(encoding="utf-8"))["checks"]]
    assert len(checks) >= 64 and all(c["passed"] for c in checks)
