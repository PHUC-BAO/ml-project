"""Phần nhìn của ứng dụng demo: bảng màu, CSS và các khối HTML. Hàm thuần trả về chuỗi, không phụ thuộc Streamlit."""
import math
from html import escape
from urllib.parse import quote

SEA, PALE, MID, DEEP, INK, SUB, LINE = "#BDE6F5", "#EAF7FC", "#7CC8E4", "#0E6A91", "#0A3347", "#3A6175", "#C5E3EF"
RED, AMBER, GREEN, GREEN_BG, TRACK, BODY = "#C4342B", "#FFC857", "#3F9E60", "#CDEFC8", "#DCF0F8", "#274C5E"

# mức nguy cơ → (tiêu đề, nền, chữ, nét biểu tượng); luôn đi kèm biểu tượng và chữ để không phải phân biệt bằng màu
LEVELS = {
    "Thấp": ("Nguy cơ thấp", GREEN_BG, INK, "M5 15l6 6L23 8"),
    "Cần theo dõi": ("Cần theo dõi", AMBER, INK, "M14 6v10M14 21.5v.1"),
    "Cao": ("Nguy cơ cao", RED, "#FFFFFF", "M14 3.5L26 24H2zM14 11v6M14 20.4v.1"),
}
TAGS = {1: ("Ưu tiên cao", RED, "#FFFFFF"), 2: ("Nên làm", AMBER, INK), 3: ("Cân nhắc", TRACK, INK), 4: ("Đang tốt", GREEN_BG, INK)}

_WAVE = ("%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1360 100' preserveAspectRatio='none'%3E"
         "%3Cpath d='M0 46C160 6 300 6 470 40S800 84 980 44S1250 14 1360 40V100H0z' fill='%239AD6EC'/%3E"
         "%3Cpath d='M0 70C190 34 330 44 520 68S880 98 1050 66S1280 48 1360 62V100H0z' fill='%237CC8E4'/%3E%3C/svg%3E")

CSS = f"""<style>
[data-testid="stMainBlockContainer"] {{ padding: 0; max-width: none; }}
[data-testid="stHeader"] {{ background: transparent; pointer-events: none; }}
[data-testid="stHeader"] button, [data-testid="stHeader"] [data-testid="stStatusWidget"] {{ pointer-events: auto; }}
[data-testid="stHorizontalBlock"]:has(.st-key-result) {{ gap: 0; min-height: 100vh; align-items: stretch; }}
[data-testid="stColumn"]:has(.st-key-result) {{
  flex: 0 0 372px; width: 372px; min-width: 0; padding: 28px 30px 84px;
  background: {SEA} url("data:image/svg+xml,{_WAVE}") bottom / 100% 64px no-repeat; }}
[data-testid="stColumn"]:has(.st-key-detail) {{ flex: 1 1 0; min-width: 0; padding: 14px 44px 28px 40px; }}
.st-key-result [data-testid="stButtonGroup"] button {{ min-height: 44px; padding: 0 15px; border: 0; background: #FFFFFF; color: {INK}; }}
.st-key-result [data-testid="stButtonGroup"] button p {{ font-size: 15px; font-weight: 600; }}
.st-key-result [data-testid="stButtonGroup"] button:hover {{ background: {PALE}; color: {INK}; }}
.st-key-result [data-testid="stButtonGroup"] button:is([aria-checked="true"], [aria-pressed="true"]):is(*, :hover, :focus, :active) {{ background: {DEEP}; color: #FFFFFF; }}
.st-key-detail [data-testid="stTab"] {{ min-height: 52px; padding: 0 10px; }}
.st-key-detail [data-testid="stTab"] p {{ font-size: 17px; font-weight: 600; }}
.st-key-detail [data-testid="stNumberInput"] input {{ font-weight: 600; }}
.st-key-detail [data-testid="stTabPanel"], .st-key-detail [role="tabpanel"] {{ padding-top: 28px; }}
@media (min-height: 760px) and (min-width: 821px) {{
  [data-testid="stColumn"]:has(.st-key-result) > [data-testid="stVerticalBlock"] {{ position: sticky; top: 28px; height: auto; flex: none; }} }}
@media (max-width: 820px) {{
  [data-testid="stHorizontalBlock"]:has(.st-key-result) {{ flex-direction: column; }}
  [data-testid="stColumn"]:has(.st-key-result), [data-testid="stColumn"]:has(.st-key-detail) {{ flex: 0 0 auto; width: 100%; padding-left: 20px; padding-right: 20px; }}
}}
.eo {{ color: {INK}; font-size: 16px; line-height: 1.5; }}
.eo * {{ box-sizing: border-box; min-width: 0; }}
.eo h1 {{ margin: 0; padding: 0; font-size: 26px; line-height: 1.2; font-weight: 700; }}
.eo h2 {{ margin: 0; padding: 0; font-size: 24px; line-height: 1.25; font-weight: 700; }}
.eo h3 {{ margin: 0; padding: 0; font-size: 17px; line-height: 1.35; font-weight: 600; }}
.eo p {{ margin: 0; }}
.eo .lead {{ margin: 5px 0 20px; font-size: 15px; color: {SUB}; }}
.eo .note {{ font-size: 14px; color: {SUB}; }}
.eo .row {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 2px 12px; }}
.eo .bar {{ position: relative; height: 14px; margin: 8px 0 7px; border-radius: 7px; background: {TRACK}; }}
.eo .bar span, .eo .sim span {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: inherit; }}
.eo .bar i {{ position: absolute; top: -4px; bottom: -4px; width: 3px; margin-left: -3px; background: {INK}; box-shadow: 0 0 0 1.5px #FFFFFF; }}
.eo .sim {{ position: relative; flex: 1 1 auto; height: 28px; border-radius: 6px; background: #FFFFFF; box-shadow: inset 0 0 0 1px {LINE}; }}
.eo .sim i {{ position: absolute; top: -4px; bottom: -4px; width: 2px; background: {INK}; }}
.eo .tag {{ padding: 2px 12px; border-radius: 13px; font-size: 14px; font-weight: 600; white-space: nowrap; }}
.eo ul {{ margin: 0; padding: 0; list-style: none; }}
.eo li {{ margin: 0; padding: 14px 0; border-top: 1px solid {LINE}; font-size: 15px; color: {BODY}; }}
.eo li h3 {{ color: {INK}; }}
</style>"""


def pct(p):
    return ">99%" if p > 0.99 else "<1%" if p < 0.01 else f"{p:.0%}"


def _svg(body, viewbox, alt, style):
    """Nhúng SVG dưới dạng ảnh, vì st.html lọc bỏ thẻ <svg>."""
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{viewbox}">{body}</svg>'
    return f'<img src="data:image/svg+xml,{quote(svg)}" alt="{escape(alt)}" style="{style}">'


def _icon(path, color):
    return _svg(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>', "0 0 28 28", "", "width:22px;height:22px")


def _wrap(html):
    return f'<div class="eo">{html}</div>'


def heading(title, lead):
    return f'<h2>{escape(title)}</h2><p class="lead">{escape(lead)}</p>'


def header(module):
    return _wrap(f'<h1>Cảnh báo sớm kết quả học tập</h1><p style="margin-top:6px;font-size:15px">Môn {escape(module)}, ngày 90 của khóa học</p>')


def message(text):
    return _wrap(f'<p style="margin-top:14px;font-size:20px;line-height:1.3;font-weight:600">{escape(text)}</p>')


def gauge(p, watch, high):
    """Đồng hồ nửa vòng tròn: ba vùng theo hai ngưỡng của mô hình, vạch đậm chỉ xác suất p."""
    def arc(a, b, color):
        (x0, y0), (x1, y1) = ((160 + 126 * math.cos(math.pi * (1 - q)), 158 - 126 * math.sin(math.pi * (1 - q))) for q in (a, b))
        return f'<path d="M{x0:.1f} {y0:.1f}A126 126 0 0 1 {x1:.1f} {y1:.1f}" fill="none" stroke="{color}" stroke-width="32"></path>'
    gap = 0.005
    zones = arc(0, watch - gap, GREEN) + arc(watch + gap, high - gap, AMBER) + arc(high + gap, 1, RED)
    needle = "".join(f'<path d="M11 158H57" fill="none" stroke="{c}" stroke-width="{w}" stroke-linecap="round"></path>' for c, w in (("#FFFFFF", 14), (INK, 8)))
    dial = _svg(f'{zones}<g transform="rotate({180 * p:.1f} 160 158)">{needle}</g>', "0 0 320 172", f"Xác suất rớt hoặc bỏ học {pct(p)}", "display:block;width:100%;height:auto")
    return (f'<div style="position:relative;max-width:312px;margin:6px auto 0">{dial}'
            f'<strong style="position:absolute;left:0;right:0;bottom:0;text-align:center;font-size:54px;line-height:1;font-weight:800;letter-spacing:-2px">{escape(pct(p))}</strong></div>'
            f'<p style="margin-top:6px;text-align:center;font-size:15px">xác suất rớt hoặc bỏ học</p>'
            f'<p style="text-align:center;font-size:14px">theo dõi từ {watch:.0%}, cao từ {high:.0%}</p>')


def result(out, sentence, score_note, watch, high):
    title, bg, fg, icon = LEVELS[out["level"]]
    return _wrap(
        gauge(out["risk"], watch, high)
        + f'<p style="margin-top:20px"><span style="display:inline-flex;align-items:center;gap:8px;min-height:38px;padding:0 16px 0 12px;border-radius:19px;'
          f'background:{bg};color:{fg};font-size:18px;font-weight:700">{_icon(icon, fg)}{title}</span></p>'
        + f'<p style="margin-top:10px;font-size:20px;line-height:1.3;font-weight:600">{escape(sentence)}</p>'
        + f'<div style="margin-top:18px;padding-top:14px;border-top:1px solid {MID};display:flex;align-items:center;gap:16px">'
          f'<strong style="flex:none;font-size:44px;line-height:1.1;font-weight:800">{out["score"]:.0f}</strong>'
          f'<span style="font-size:15px;line-height:1.4"><b style="display:block;font-weight:600">Điểm dự đoán / 100</b>{escape(score_note)}</span></div>')


def _bar(w):
    """Một thanh ngang. width, mid: phần trăm chiều dài của thanh và của vạch mốc; low: tô đỏ vì dưới mốc cần chú ý."""
    color = RED if w["low"] else DEEP
    return (f'<div style="margin-bottom:20px"><div class="row"><span style="font-weight:500">{escape(w["label"])}</span><strong style="font-size:20px;line-height:1.2">{escape(w["value"])}</strong></div>'
            f'<div class="bar" aria-hidden="true"><span style="width:{w["width"]:.1f}%;background:{color}"></span><i style="left:{w["mid"]:.1f}%"></i></div>'
            f'<div class="row" style="font-size:14px"><span style="font-weight:600;color:{RED if w["low"] else BODY}">{escape(w["note"])}</span><span style="color:{SUB}">{escape(w["ref"])}</span></div></div>')


def bars(rows):
    return _wrap(heading("Khác sinh viên đạt môn ở đâu?", "Vạch đứng là mức giữa của những sinh viên đạt môn này.")
                 + "".join(_bar(w | {"ref": f"nhóm đạt: {w['ref']}"}) for w in rows))


def threshold_intro():
    return _wrap(heading("Cảnh báo từ mức nào?", "Hạ ngưỡng thì ít bỏ sót hơn, nhưng báo nhầm nhiều hơn. Chọn theo số sinh viên mà cố vấn có thể liên hệ."))


def tradeoff(now, default, n):
    """Cái được và cái mất của ngưỡng đang chọn so với mặc định; now, default: {t, flagged, precision, recall}, đo trên n lượt."""
    num = lambda q: f"{100 * q:.0f}"
    rows = [("Sinh viên bị cảnh báo", "flagged", "trong mỗi 100 sinh viên"),
            ("Cảnh báo đúng", "precision", f"{100 - round(100 * now['precision'])} trong 100 cảnh báo là nhầm"),
            ("Bắt được sinh viên rớt hoặc bỏ học", "recall", f"Bỏ sót {100 - round(100 * now['recall'])} trong 100 trường hợp")]
    html = "".join(_bar(dict(label=label, value=num(now[k]) + ("" if k == "flagged" else "%"), width=100 * now[k], mid=100 * default[k], low=False,
                             note=note, ref=f"mặc định: {num(default[k])}" + ("" if k == "flagged" else "%"))) for label, k, note in rows)
    return _wrap(f'<div style="margin-top:14px">{html}</div><p class="note">Vạch đứng là ngưỡng mặc định {default["t"]:.0%}. '
                 f'Đo trên {n} lượt đăng ký mà mô hình không học (tập Validation); với sinh viên khác có thể lệch vài phần trăm.</p>')


def groups(profile, current):
    """profile: [(tên nhóm, tỉ lệ rớt hoặc bỏ học)]."""
    cells = "".join(
        f'<div style="flex:1 1 210px;padding:14px 20px 16px;border-radius:12px;background:{DEEP if name == current else TRACK};color:{"#FFFFFF" if name == current else INK}">'
        f'<div class="row" style="font-size:15px;font-weight:600"><span>{escape(name)}</span><span>{"Ở đây" if name == current else ""}</span></div>'
        f'<div style="display:flex;flex-wrap:wrap;align-items:baseline;gap:0 10px;margin-top:4px"><strong style="font-size:34px;line-height:1.15;font-weight:800">{rate:.0%}</strong>'
        f'<span style="font-size:14px">rớt hoặc bỏ học</span></div></div>' for name, rate in profile)
    return _wrap(f'<h2 style="margin:8px 0 14px;font-size:20px">Nhóm tương tác</h2><div style="display:flex;flex-wrap:wrap;gap:10px">{cells}</div>')


def advice(items):
    lis = "".join(f'<li><div class="row" style="align-items:center"><h3>{escape(title)}</h3><span class="tag" style="background:{TAGS[k][1]};color:{TAGS[k][2]}">{TAGS[k][0]}</span></div>'
                  f'<p style="margin-top:5px">{escape(text)}</p></li>' for k, title, text in items)
    return _wrap(heading("Nên làm gì?", "Việc cần làm trước nằm trên cùng.") + f"<ul>{lis}</ul>")


def simulation(items, at_risk, watch, high):
    title = "Nếu cải thiện thì sao?" if at_risk else "Điều gì có thể làm nguy cơ tăng?"
    note = "Đây là ước tính theo tương quan trong dữ liệu, không phải cam kết về kết quả của từng sinh viên."
    if len(items) == 1:
        note = "Các chỉ số đã ngang nhóm sinh viên đạt nên không có mục nào để mô phỏng. Nên trao đổi trực tiếp để tìm nguyên nhân ngoài dữ liệu." if at_risk else "Chưa có hoạt động nào để mô phỏng."
    rows = ""
    for i, q in enumerate(items):
        color = RED if q["risk"] >= high else AMBER if q["risk"] >= watch else GREEN
        weight = 700 if i in (0, len(items) - 1) else 500
        rows += (f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:4px 20px;margin-top:14px"><div style="flex:1 1 250px"><span style="font-weight:{weight}">{escape(q["name"])}</span>'
                 f'<span class="note" style="display:block">{escape(q["how"])}</span></div><div style="flex:3 1 280px;display:flex;align-items:center;gap:14px">'
                 f'<div class="sim" aria-hidden="true"><span style="width:{100 * q["risk"]:.1f}%;background:{color}"></span><i style="left:{100 * watch:.1f}%"></i></div>'
                 f'<strong style="flex:0 0 74px;font-size:24px;line-height:1;font-weight:800">{escape(pct(q["risk"]))}</strong></div></div>')
    lead = f"Mô hình chấm lại hồ sơ sau khi đổi từng mục. Bên trái vạch đứng ({watch:.0%}) là nguy cơ thấp."
    return _wrap(f'<div style="padding:26px 28px 28px;border-radius:16px;background:{PALE}">{heading(title, lead)}{rows}</div><p class="note" style="margin-top:16px">{note}</p>')


def footer(risk_name, auc, score_name):
    auc = f"{auc:.2f}".replace(".", ",")
    return _wrap(f'<p class="note" style="margin-top:22px;padding-top:14px;border-top:1px solid {LINE}">Kết quả chỉ để gợi ý hỗ trợ, không thay cho đánh giá của giảng viên. '
                 f"Mô hình nguy cơ: {escape(risk_name)}, ROC-AUC {auc} trên Validation. Mô hình điểm: {escape(score_name)}. Cả hai học từ các khóa 2013–2014, cần huấn luyện lại khi dùng cho khóa mới.</p>")
