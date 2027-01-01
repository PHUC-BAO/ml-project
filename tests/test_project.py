import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from src.config import ROOT, PROCESSED
from src.demo import load_bundle, predict
from src.learning import linear_predict, tree_predict, distances


def test_splits_and_predictions():
    train, val, test = [pd.read_pickle(PROCESSED / (n + ".pkl")) for n in ("train", "val", "test")]
    assert pd.concat([train, val, test]).groupby("id_student").split.nunique().max() == 1
    b, km = load_bundle()
    X = b["prep"].transform(test)
    linear = b["linear"]
    score = linear_predict(linear["weights"], X[:, linear["cols"]])
    p = tree_predict(b["tree"], X)
    groups = distances(km["preprocessor"].transform(test), km["centers"]).argmin(axis=1)
    assert np.all((0 <= score) & (score <= 100))
    assert np.all((0 <= p) & (p <= 1))
    assert set(groups) == {0, 1, 2}
    for i in [0, 100, 200]:
        row = test.iloc[[i]].drop(columns=["score_after", "final_result", "at_risk"])
        out = predict(b, km, row)
        assert np.isclose(out["score"], score[i])
        assert out["risk"] == p[i] and out["group_id"] == groups[i]


def test_demo():
    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=60).run()
    assert not app.exception and not app.error
    app.radio[0].set_value("Sinh viên tập Test").run()
    assert not app.exception
    test = pd.read_pickle(PROCESSED / "test.pkl")
    for missing in [False, True]:
        i = np.flatnonzero(test.score_after.isna() == missing)[0]
        app.selectbox[0].select_index(int(i)).run()
        app.button[0].click().run()
        assert not app.exception and len(app.metric) == 7
        assert bool(app.info) == missing
        assert app.success or app.warning
    app.radio[0].set_value("Hồ sơ mẫu / Nhập tay").run()
    assert not app.exception
