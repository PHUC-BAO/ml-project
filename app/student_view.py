"""Xem một lượt học thật, giữ nguyên dữ liệu ngày 90."""
import pandas as pd
import streamlit as st

from src import demo_ui as ui
from src.config import PROCESSED, RESULT_VI
from src.demo import advise, compare, net_risk, percent, predict
from src.preprocess import FEATURES


def select_enrolment():
    """Một mã sinh viên có thể xuất hiện ở nhiều môn hoặc kỳ học."""
    path = PROCESSED / "features.pkl"
    if not path.exists():
        st.warning("Hãy chạy notebook 01 và 02 để tạo tập Test.")
        return
    test = pd.read_pickle(path).query("split == 'test'")
    if test.empty:
        st.warning("Chưa có lượt học nào trong tập Test. Hãy kiểm tra lại cách chia tập ở notebook 01.")
        return
    st.caption(f"{ui.thousands(len(test))} lượt học OULAD đã ẩn danh · Gõ mã để tìm theo sinh viên, môn và kỳ.")
    options = test.id_student.astype(str) + "  ·  " + test.code_module + "  ·  " + test.code_presentation
    selected = st.selectbox("Mã sinh viên · Môn · Kỳ học", options.tolist())
    if selected is None:
        return
    return test.loc[options == selected]


def show_profile(row):
    student = row.iloc[0]
    submitted = student.n_submitted + student.n_banked
    grade = "Chưa có" if pd.isna(student.early_score_mean) else f"{student.early_score_mean:.1f}"
    with st.container(border=True):
        st.subheader("Hồ sơ đến hết ngày 90")
        assignments, grades, activity, clicks = st.columns(4)
        assignments.metric("Nộp bài và bảo lưu", f"{submitted:.0f}/{student.n_due:.0f}")
        grades.metric("Điểm trung bình", grade)
        activity.metric("Ngày hoạt động", int(student.active_days))
        clicks.metric("Lượt nhấp", int(student.total_clicks))
        with st.expander("Xem toàn bộ đặc trưng đầu vào"):
            values = student.astype("string").fillna("Chưa có")
            st.dataframe(values.to_frame("Giá trị"))


def show_predictions(prediction, network_risk, threshold):
    st.subheader("Dự đoán từ ba mô hình")
    score, risk, group = st.columns(3)
    score.metric("Điểm các bài còn lại", f"{prediction['score']:.1f}/100")
    score.caption(f"Multi-task · Nguy cơ tham khảo {percent(network_risk)}")
    risk.metric("Nguy cơ rớt hoặc bỏ học", percent(prediction["risk"]))
    risk.caption(f"Cảnh báo theo Decision Tree · {prediction['level']} · Ngưỡng {threshold:.0%}")
    group.metric("Tương tác", prediction["group"])
    group.caption("K-Means · Không có nhãn đúng/sai")


def show_actual_result(prediction, actual):
    with st.container(border=True):
        st.subheader("Đối chiếu với kết quả thực tế")
        correct = prediction["at_risk"] == bool(actual.at_risk)
        label = "Rớt hoặc bỏ học" if prediction["at_risk"] else "Đạt hoặc xuất sắc"
        st.write(f"Decision Tree dự đoán **{label}** · Thực tế **{RESULT_VI[actual.final_result]}**")
        if correct:
            st.success("Dự đoán đúng nhóm kết quả.")
        else:
            st.warning("Dự đoán sai nhóm kết quả.")
        if pd.isna(actual.score_after):
            st.info("Không có điểm hợp lệ sau ngày 90 nên không tính được sai số.")
        else:
            error = abs(prediction["score"] - actual.score_after)
            st.write(f"Điểm thực tế các bài còn lại **{actual.score_after:.1f}/100** · Sai số tuyệt đối **{error:.1f} điểm**")


def show_test(bundle, clusters):
    st.title("Dự đoán cho sinh viên trong tập Test")
    record = select_enrolment()
    if record is None:
        return

    # Chỉ đưa đặc trưng đến ngày 90 vào mô hình. Giữ nhãn thật cho bước đối chiếu.
    row = record[FEATURES]
    show_profile(row)
    if not st.button("Dự đoán", type="primary"):
        return

    prediction = predict(bundle, clusters, row)
    network_risk = net_risk(bundle["score_net"], bundle["prep"].transform(row))[0]
    show_predictions(prediction, network_risk, bundle["threshold"])
    show_actual_result(prediction, record.iloc[0])

    st.subheader("Đối chiếu với nhóm đạt cùng môn trong Train")
    reference = bundle["reference"][row.code_module.item()]
    st.caption("Vạch đứng trên mỗi thanh là trung vị của nhóm đạt cùng môn.")
    st.html(ui.bars(compare(row, reference)))
    for _, title, detail in advise(row, prediction, reference):
        st.write(f"**{title}** — {detail}")
