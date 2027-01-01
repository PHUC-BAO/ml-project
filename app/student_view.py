"""Xem một lượt học thật, giữ nguyên dữ liệu ngày 90."""
import pandas as pd
import streamlit as st

from src.config import PROCESSED, RESULT_VI
from src.preprocess import FEATURES
from src.demo import predict, advise, percent, net_risk, compare
from src import demo_ui as ui


def show_test(bundle, clusters):
    st.title("Dự đoán cho sinh viên trong tập Test")
    path = PROCESSED / "features.pkl"
    if not path.exists():
        st.warning("Hãy chạy notebook 01 và 02 để tạo tập Test.")
        return
    test = pd.read_pickle(path).query("split == 'test'")
    st.caption(f"{len(test):,} lượt học OULAD đã ẩn danh · Gõ mã để tìm theo sinh viên, môn và kỳ.")
    options = (test.id_student.astype(str) + "  ·  " + test.code_module + "  ·  " + test.code_presentation)
    selected = st.selectbox("Mã sinh viên · Môn · Kỳ học", options.tolist())
    record = test[options == selected]
    actual = record.iloc[0]
    row = record[FEATURES]
    with st.container(border=True):
        st.subheader("Hồ sơ đến hết ngày 90")
        a, b, c, d = st.columns(4)
        a.metric("Nộp bài và bảo lưu", f"{actual.n_submitted + actual.n_banked:.0f}/{actual.n_due:.0f}")
        b.metric("Điểm trung bình", "Chưa có" if pd.isna(actual.early_score_mean) else f"{actual.early_score_mean:.1f}")
        c.metric("Ngày hoạt động", int(actual.active_days))
        d.metric("Lượt nhấp", int(actual.total_clicks))
        with st.expander("Xem toàn bộ đặc trưng đầu vào"):
            st.dataframe(row.T.rename(columns={row.index[0]: "Giá trị"}).astype(str))
    if st.button("Dự đoán", type="primary"):
        st.session_state.last_test = selected
    if st.session_state.get("last_test") != selected:
        return

    out = predict(bundle, clusters, row)
    st.subheader("Dự đoán từ ba mô hình")
    a, b, c = st.columns(3)
    a.metric("Điểm các bài còn lại", f"{out['score']:.1f}/100")
    mt_risk = net_risk(bundle["score_net"], bundle["prep"].transform(row))[0]
    a.caption(f"Multi-task · Nguy cơ tham khảo {percent(mt_risk)}")
    b.metric("Nguy cơ rớt hoặc bỏ học", percent(out["risk"]))
    b.caption(f"Cảnh báo theo Decision Tree · {out['level']} · Ngưỡng {bundle['threshold']:.0%}")
    c.metric("Tương tác", out["group"])
    c.caption("K-Means · Không có nhãn đúng/sai")
    with st.container(border=True):
        st.subheader("Đối chiếu với kết quả thực tế")
        correct = out["at_risk"] == bool(actual.at_risk)
        label = "Rớt hoặc bỏ học" if out["at_risk"] else "Đạt hoặc xuất sắc"
        st.write(f"Decision Tree dự đoán **{label}** · Thực tế **{RESULT_VI[actual.final_result]}**")
        if correct:
            st.success("Dự đoán đúng nhóm kết quả.")
        else:
            st.warning("Dự đoán sai nhóm kết quả.")
        if pd.isna(actual.score_after):
            st.info("Không có điểm hợp lệ sau ngày 90 nên không tính được sai số.")
        else:
            error = abs(out["score"] - actual.score_after)
            st.write(f"Điểm thực tế các bài còn lại **{actual.score_after:.1f}/100** · Sai số tuyệt đối **{error:.1f} điểm**")
    st.subheader("Đối chiếu với nhóm đạt cùng môn trong Train")
    ref = bundle["reference"][actual.code_module]

    st.html(ui.bars(compare(row, ref)))
    for _, title, detail in advise(row, out, ref):
        st.write(f"**{title}** — {detail}")
