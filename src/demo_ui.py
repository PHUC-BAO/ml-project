"""Phần nhìn của ứng dụng demo: bảng màu, CSS và các khối HTML. Hàm thuần trả về chuỗi, không phụ thuộc Streamlit."""
import math
from html import escape
from urllib.parse import quote

from .demo import TAGS, percent

INK, SUB, BODY, OCEAN, DEEP, TRACK = "#0C2D48", "#4C718B", "#2B5470", "#0284C7", "#0369A1", "#E1F1FB"
GREEN, AMBER, RED = "#10B981", "#F59E0B", "#EF4444"
FILL = "linear-gradient(90deg,#38BDF8,#0284C7)"

# mức nguy cơ → (nhãn, lớp màu); nhãn luôn có biểu tượng và chữ để không phải phân biệt bằng màu
LEVELS = {"Thấp": ("✅ Nguy cơ thấp", "ok"), "Cần theo dõi": ("⚠️ Cần theo dõi", "warn"), "Cao": ("🚨 Nguy cơ cao", "err")}
TONES = {1: "err", 2: "warn", 3: "sky", 4: "ok"}

# nội dung khung chú thích, theo thứ tự số 1–6 trên màn hình
GUIDE = [
    ("Thanh ngữ cảnh", "Mã môn OULAD, mốc ngày 90, kỳ khai giảng và ngưỡng theo dõi đang dùng. Nhãn ✏️ hiện khi đã sửa số liệu."),
    ("Hồ sơ mẫu và Đặt lại", "Nạp nhanh một trong ba hồ sơ mẫu; ↺ Đặt lại đưa mọi ô về đúng hồ sơ mẫu gốc."),
    ("Tổng quan dự báo", "Đồng hồ ba vùng, mức nguy cơ, điểm dự đoán, nhóm tương tác và bốn chỉ số tóm tắt."),
    ("Thanh 5 tab", "Đối chiếu, khuyến nghị, mô phỏng thay đổi, hồ sơ sinh viên và ngưỡng cảnh báo."),
    ("Công cụ cho cố vấn", "Lọc việc theo người thực hiện, tick vào kế hoạch, sao chép phiếu tư vấn và Thử áp dụng một kịch bản."),
    ("Ngưỡng cảnh báo", "Ba mức chọn nhanh, thanh trượt và phân bổ trên 100 sinh viên."),
]
# số chú thích → vùng trên màn hình (bộ chọn CSS)
PINS = {1: ".st-key-context", 2: ".st-key-controls", 3: ".st-key-forecast", 4: ".st-key-detail [data-testid='stTabs']",
        5: ".st-key-tools_advice, .st-key-tools_sim", 6: ".st-key-tools_watch"}

_WAVE = quote("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 90' preserveAspectRatio='none'>"
              "<path d='M0 45C200 10 380 15 600 45S980 80 1200 38V90H0Z' fill='#D6EEFB' fill-opacity='.65'/>"
              "<path d='M0 64C240 36 440 48 680 68S1020 88 1200 58V90H0Z' fill='#BFE3F7' fill-opacity='.55'/></svg>")

CSS = """<style>
/* khung trang */
.stApp { background: linear-gradient(180deg, #EAF6FD 0%, #F3FAFE 45%, #F9FDFF 100%); }
[data-testid="stHeader"] { background: transparent; pointer-events: none; }
[data-testid="stHeader"] button, [data-testid="stHeader"] [data-testid="stStatusWidget"] { pointer-events: auto; }
[data-testid="stMainBlockContainer"] { max-width: 1328px; padding: 24px 24px 40px; }
.st-key-header { padding: 16px 24px; border: 1px solid #C5E5F8; border-radius: 16px;
  background: linear-gradient(135deg, #E1F3FD 0%, #F3FAFF 50%, #FFFFFF 100%); box-shadow: 0 10px 30px -10px rgba(2,132,199,.12); }
[data-testid="stLayoutWrapper"]:has(> .st-key-context) { flex: 1 1 380px; }
.st-key-presets { padding: 4px; border: 1px solid #C6E4F7; border-radius: 12px; background: rgba(255,255,255,.85); }
.st-key-forecast { padding: 20px 20px 62px; border: 1px solid #C1E3F7; border-radius: 16px; box-shadow: 0 12px 32px -10px rgba(2,132,199,.14);
  background: url("data:image/svg+xml,__WAVE__") bottom / 100% 58px no-repeat, linear-gradient(180deg, #DCF0FC 0%, #EEF8FF 48%, #FFFFFF 100%); }
.st-key-detail { padding: 24px; border: 1px solid #D8ECF8; border-radius: 16px; background: #FFFFFF; box-shadow: 0 12px 32px -10px rgba(14,116,144,.08); }
.st-key-context, .st-key-controls, .st-key-forecast, .st-key-detail [data-testid="stTabs"],
.st-key-tools_advice, .st-key-tools_sim, .st-key-tools_watch { position: relative; }
[class*="st-key-tile_"] { padding: 14px 16px; border: 1px solid #DCEEF9; border-radius: 16px; background: #F5FAFE; transition: background .18s, border-color .18s, box-shadow .18s; }
[class*="st-key-tile_"]:hover { background: #FFFFFF; border-color: #BAE0F7; box-shadow: 0 6px 16px -6px rgba(2,132,199,.1); }
.st-key-tools_advice > [data-testid="stElementContainer"]:first-child { flex: 1 1 300px; width: auto; }
/* nút */
.stButton button { min-height: 38px; padding: 6px 14px; border-radius: 12px; transition: background .15s, filter .15s; }
.stButton button p { font-size: 13px; font-weight: 600; white-space: nowrap; }
.stButton button[kind="secondary"] { background: #FFFFFF; color: #2B5470; border: 1px solid #CCE5F6; }
.stButton button[kind="secondary"]:hover { background: #EFF8FE; color: #0C2D48; border-color: #9DD3F3; }
.stButton button[kind="primary"] { background: linear-gradient(135deg, #0EA5E9 0%, #0284C7 100%); color: #FFFFFF; border: 1px solid transparent; box-shadow: 0 4px 12px rgba(2,132,199,.24); }
.stButton button[kind="primary"]:hover { filter: brightness(1.05); }
.stButton button:focus-visible { outline: 2px solid #0284C7; outline-offset: 2px; }
.st-key-presets .stButton button { min-height: 32px; padding: 4px 12px; border-radius: 8px; }
.st-key-presets .stButton button[kind="secondary"] { background: transparent; border-color: transparent; color: #3B627E; }
.st-key-presets .stButton button[kind="secondary"]:hover { background: #EFF8FE; }
/* thanh 5 tab: tự xuống dòng nên không bị cắt chữ */
.st-key-detail [role="tablist"] { display: flex; flex-wrap: wrap; gap: 6px; padding: 6px; border: 1px solid #D8ECF9; border-radius: 16px; background: #F0F8FE; box-shadow: none; overflow: visible; }
.st-key-detail [role="tablist"]::before, .st-key-detail [role="tablist"]::after, .st-key-detail .react-aria-SelectionIndicator { display: none; }
.st-key-detail [data-testid="stTab"] { flex: 0 0 auto; height: auto; min-height: 38px; margin: 0; padding: 6px 13px; border-radius: 12px; background: transparent; }
.st-key-detail [data-testid="stTab"] p { font-size: 14px; font-weight: 600; color: #3B627E; white-space: nowrap; }
.st-key-detail [data-testid="stTab"]:hover { background: #FFFFFF; }
.st-key-detail [data-testid="stTab"][aria-selected="true"] { background: linear-gradient(135deg, #0EA5E9 0%, #0284C7 100%); box-shadow: 0 4px 12px rgba(2,132,199,.24); }
.st-key-detail [data-testid="stTab"][aria-selected="true"] p { color: #FFFFFF; }
.st-key-detail [data-testid="stTabs"] [role="tabpanel"] { padding-top: 18px; }
/* ô nhập, thanh trượt, ô tick */
[class*="st-key-tile_"] [data-testid="stWidgetLabel"] p { font-size: 13px; font-weight: 600; color: #2B5470; }
[class*="st-key-tile_"] input { font-size: 14px; font-weight: 700; }
[class*="st-key-tile_"] :is([data-testid="stNumberInputContainer"], [data-testid="stNumberInputContainer"] input, [data-testid="stSelectbox"] [role="group"]) { background: #FFFFFF; }
[class*="st-key-tile_todo"] [data-testid="stCheckbox"] p { font-size: 15px; font-weight: 700; color: #0C2D48; }
.st-key-tile_slider [data-testid="stSliderTickBar"], .st-key-tile_slider [data-testid="stSliderThumbValue"] { display: none; }
/* Cho phép tên nhóm tương tác xuống dòng ở các cột hẹp. */
[data-testid="stMetric"] [data-testid="stMetricValue"] { font-size: clamp(24px, 2.5vw, 32px); }
[data-testid="stMetricValue"] [data-testid="stMarkdownContainer"] { white-space: normal; overflow-wrap: anywhere; }
/* khối HTML */
.eo { color: #0C2D48; font-size: 14px; line-height: 1.5; }
.eo * { box-sizing: border-box; min-width: 0; }
.eo h1, .eo h2, .eo h3, .eo p { margin: 0; padding: 0; font-size: inherit; }
.eo h1 { font-size: 20px; line-height: 1.25; font-weight: 800; letter-spacing: -.01em; }
.eo h2 { font-size: 18px; line-height: 1.35; font-weight: 800; }
.eo h3 { font-size: 14px; line-height: 1.4; font-weight: 700; }
.eo .lead { margin-top: 2px; font-size: 14px; color: #527590; }
.eo .small { font-size: 13px; color: #527590; }
.eo .row { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 2px 10px; }
.eo .grid { display: grid; gap: 12px; }
.eo .tile { padding: 14px 16px; border: 1px solid #DCEEF9; border-radius: 16px; background: #F5FAFE; transition: background .18s, border-color .18s, box-shadow .18s; }
.eo .tile:hover { background: #FFFFFF; border-color: #BAE0F7; box-shadow: 0 6px 16px -6px rgba(2,132,199,.1); }
.eo .glass { padding: 11px 13px; border: 1px solid #CDE7F7; border-radius: 12px; background: rgba(255,255,255,.9); }
.eo .here, .eo .here:hover { border-color: transparent; color: #FFFFFF; background: linear-gradient(135deg, #0EA5E9 0%, #0284C7 100%); box-shadow: 0 4px 12px rgba(2,132,199,.24); }
.eo .big { font-size: 24px; line-height: 1.25; font-weight: 800; }
.eo .value { font-size: 18px; line-height: 1.3; font-weight: 800; color: #0284C7; }
.eo .pill { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12.5px; line-height: 1.5; font-weight: 700; white-space: nowrap; }
.eo .ok { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
.eo .warn { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
.eo .err { background: #FFF1F2; color: #BE123C; border: 1px solid #FECDD3; }
.eo .sky { background: #E6F4FE; color: #0369A1; border: 1px solid #BAE0F7; }
.eo .bar { position: relative; height: 12px; margin: 9px 0 8px; border-radius: 6px; background: #E1F1FB; }
.eo .bar.tall { height: 16px; margin: 10px 0 4px; border-radius: 8px; background: #FFFFFF; box-shadow: inset 0 0 0 1px #CDE6F7; }
.eo .bar span { position: absolute; left: 0; top: 0; bottom: 0; border-radius: inherit; }
.eo .bar i { position: absolute; top: -4px; bottom: -4px; width: 2px; margin-left: -2px; background: #0C2D48; box-shadow: 0 0 0 1px #FFFFFF; }
/* bố cục hai cột, xếp chồng khi màn hình hẹp */
@media (min-width: 1024px) {
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-forecast) { gap: 20px; }
  [data-testid="stColumn"]:has(.st-key-forecast) { flex: 4 1 0; min-width: 330px; }
  [data-testid="stColumn"]:has(.st-key-detail) { flex: 8 1 0; min-width: 0; }
}
@media (min-width: 1024px) and (min-height: 700px) {
  [data-testid="stColumn"]:has(.st-key-forecast) > [data-testid="stVerticalBlock"] { position: sticky; top: 20px; height: auto; flex: none; }
}
@media (max-width: 1023px) {
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-forecast) { flex-direction: column; }
  [data-testid="stColumn"]:has(.st-key-forecast), [data-testid="stColumn"]:has(.st-key-detail) { flex: 0 0 auto; width: 100%; }
}
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding: 20px 12px 32px; }
  .st-key-header, .st-key-detail { padding: 16px; }
}
</style>""".replace("__WAVE__", _WAVE)


def _svg(body, viewbox, alt, style):
    """Nhúng SVG dưới dạng ảnh, vì st.html lọc bỏ thẻ <svg>."""
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{viewbox}">{body}</svg>'
    return f'<img src="data:image/svg+xml,{quote(svg)}" alt="{escape(alt)}" style="{style}">'


def _wrap(html):
    return f'<div class="eo">{html}</div>'


def _grid(cells, smallest):
    """Lưới tự chia cột; mỗi ô rộng tối thiểu smallest px."""
    return f'<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(min({smallest}px,100%),1fr))">{"".join(cells)}</div>'


def thousands(n):
    return f"{n:,}".replace(",", ".")


def heading(title, lead):
    return _wrap(f'<h2>{escape(title)}</h2><p class="lead">{escape(lead)}</p>')


def text(content, indent=0):
    return _wrap(f'<p style="padding-left:{indent}px;color:{SUB}">{escape(content)}</p>')


def message(content):
    return _wrap(f'<div class="glass err" style="font-weight:600">{escape(content)}</div>')


def header(module, term, watch, custom):
    mark = '<span class="pill warn">✏️ Đã tùy chỉnh</span>' if custom else ""
    parts = "".join(f"<span>• {escape(p)}</span>" for p in ("Ngày 90 của khóa học", f"Kỳ {term}", f"Ngưỡng theo dõi: {watch:.0%}"))
    line = "display:flex;flex-wrap:wrap;align-items:center;gap:4px 8px"
    return _wrap('<div style="display:flex;align-items:center;gap:12px"><span class="here" aria-hidden="true" style="flex:none;width:40px;height:40px;border-radius:12px;'
                 'font-size:20px;line-height:40px;text-align:center">🎓</span><div>'
                 f'<div style="{line}"><h1>Cảnh báo sớm kết quả học tập</h1>{mark}</div>'
                 f'<div style="{line};margin-top:4px;font-size:13px;color:{SUB}"><span class="pill sky" style="border-radius:6px">Môn {escape(module)}</span>{parts}</div></div></div>')


def guide():
    """Khung chú thích và các chấm số 1–6 gắn vào góc từng vùng."""
    dot = (f"position: absolute; z-index: 5; top: -10px; left: -10px; width: 22px; height: 22px; border-radius: 50%; background: {DEEP}; color: #FFFFFF; "
           "font: 700 13px/22px 'Segoe UI', sans-serif; text-align: center; box-shadow: 0 0 0 2px #FFFFFF;")
    pins = "".join(f"{', '.join(s + '::before' for s in css.split(', '))} {{ content: '{n}'; {dot} }}\n" for n, css in PINS.items())
    cells = [f'<div style="font-size:13px;color:{SUB}"><strong style="color:{INK}">{n}. {escape(name)}:</strong> {escape(info)}</div>' for n, (name, info) in enumerate(GUIDE, 1)]
    return f"<style>{pins}</style>" + _wrap(f'<div style="padding:16px;border:1px solid #7DD3FC;border-radius:16px;background:#FFFFFF"><h3 style="margin-bottom:8px;color:{DEEP}">'
                                            f"🗺️ Ghi chú nhanh các vùng và nút chức năng (1–6)</h3>{_grid(cells, 330)}</div>")


def gauge(p, watch, high):
    """Đồng hồ nửa vòng tròn: ba vùng theo hai ngưỡng của mô hình, kim chỉ xác suất p."""
    def arc(a, b, color):
        (x0, y0), (x1, y1) = ((150 + 118 * math.cos(math.pi * (1 - q)), 148 - 118 * math.sin(math.pi * (1 - q))) for q in (a, b))
        return f'<path d="M{x0:.1f} {y0:.1f}A118 118 0 0 1 {x1:.1f} {y1:.1f}" fill="none" stroke="{color}" stroke-width="26"/>'
    gap = 0.004
    zones = arc(0, watch - gap, GREEN) + arc(watch + gap, high - gap, AMBER) + arc(high + gap, 1, RED)
    needle = "".join(f'<path d="M16 148H54" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>' for c, w in (("#FFFFFF", 12), (INK, 6)))
    words = (f'<g text-anchor="middle" font-family="Segoe UI,system-ui,sans-serif"><text x="150" y="130" font-size="44" font-weight="800" fill="{INK}">{escape(percent(p))}</text>'
             f'<text x="150" y="153" font-size="12.5" font-weight="500" fill="{SUB}">xác suất rớt hoặc bỏ học</text></g>')
    dial = _svg(f'{zones}<g transform="rotate({180 * p:.1f} 150 148)">{needle}</g>{words}', "0 0 300 166", f"Xác suất rớt hoặc bỏ học {percent(p)}",
                "display:block;width:100%;max-width:264px;height:auto;margin:0 auto")
    return f'{dial}<p style="margin-top:4px;font-size:13px;font-weight:500;color:{SUB}">Theo dõi từ {watch:.0%} • Nguy cơ cao từ {high:.0%}</p>'


def forecast(level=None):
    """Dòng đầu của thẻ bên trái: tên thẻ và mức nguy cơ (nếu đã dự đoán được)."""
    pill = '<span class="pill {1}" style="font-size:13px;padding:3px 12px">{0}</span>'.format(*LEVELS[level]) if level else ""
    return _wrap(f'<div class="row" style="align-items:center"><span style="font-size:13px;font-weight:700;letter-spacing:.05em;color:{DEEP}">TỔNG QUAN DỰ BÁO</span>{pill}</div>')


def result(out, sentence, score_note, rate, chips, watch, high):
    """Đồng hồ, lời khuyên, hai ô chỉ số và bốn chỉ số tóm tắt. rate: tỉ lệ rớt hoặc bỏ học của nhóm tương tác; chips: [(tên, giá trị)]."""
    def kpi(name, value, info):
        return f'<div class="glass"><div style="font-size:13px;color:{SUB}">{name}</div>{value}<div class="small" style="font-size:12.5px">{escape(info)}</div></div>'

    def pair(cells):
        return f'<div class="grid" style="grid-template-columns:1fr 1fr;gap:10px">{"".join(cells)}</div>'

    score = f'<div class="big" style="color:{OCEAN}">{out["score"]:.0f}<span style="font-size:13px;font-weight:600;color:#527590"> / 100</span></div>'
    group = f'<div style="font-size:17px;line-height:30px;font-weight:800">{escape(out["group"].removeprefix("Tương tác ").capitalize())}</div>'
    return _wrap(
        f'<div class="glass" style="padding:14px;border-radius:16px;text-align:center">{gauge(out["risk"], watch, high)}</div>'
        f'<div class="{LEVELS[out["level"]][1]}" style="margin:12px 0;padding:12px 14px;border-radius:12px;font-weight:600;line-height:1.4">{escape(sentence)}</div>'
        + pair([kpi("Điểm dự đoán", score, score_note), kpi("Nhóm tương tác", group, f"Nhóm này: {rate:.0%} rớt hoặc bỏ học")])
        + f'<p style="margin:14px 0 8px;font-size:13px;font-weight:700;color:{BODY}">Chỉ số tóm tắt hiện tại</p>'
        + pair(f'<div class="glass" style="padding:6px 12px;font-size:13px;color:{SUB}">{escape(k)}: <strong style="color:{INK}">{escape(x)}</strong></div>' for k, x in chips))


def _bar(w):
    """Thẻ có một thanh ngang. width, mid: phần trăm chiều dài của thanh và của vạch mốc; low: tô đỏ vì dưới mốc cần chú ý."""
    return (f'<div class="tile"><div class="row"><span style="font-weight:700">{escape(w["label"])}</span><span class="value">{escape(w["value"])}</span></div>'
            f'<div class="bar" aria-hidden="true"><span style="width:{w["width"]:.1f}%;background:{RED if w["low"] else FILL}"></span><i style="left:{w["mid"]:.1f}%"></i></div>'
            f'<div class="row small"><span style="font-weight:600;color:{"#BE123C" if w["low"] else "#3B627E"}">{escape(w["note"])}</span><span>{escape(w["ref"])}</span></div></div>')


def bars(rows):
    return _wrap(_grid([_bar(w | {"ref": f"nhóm đạt: {w['ref']}"}) for w in rows], 260))


def groups(profile, current):
    """profile: [(tên nhóm, tỉ lệ rớt hoặc bỏ học)]."""
    def cell(name, rate, here):
        pin = f'<span class="pill" style="background:#FFFFFF;color:{OCEAN}">📍 Ở đây</span>' if here else ""
        return (f'<div class="tile{" here" if here else ""}"><div class="row" style="align-items:center;min-height:25px;font-size:13px;font-weight:700"><span>{escape(name)}</span>{pin}</div>'
                f'<div style="display:flex;flex-wrap:wrap;align-items:baseline;gap:0 7px;margin-top:6px"><span class="big">{rate:.0%}</span>'
                f'<span style="font-size:13px{"" if here else ";color:#527590"}">rớt hoặc bỏ học</span></div></div>')
    return _wrap(f'<h3 style="margin:6px 0 10px;font-size:15px">Nhóm tương tác trực tuyến</h3>{_grid([cell(n, r, n == current) for n, r in profile], 190)}')


def advice_tags(level, role):
    return _wrap(f'<div style="display:flex;flex-wrap:wrap;gap:6px"><span class="pill sky">{escape(role)}</span><span class="pill {TONES[level]}">{TAGS[level]}</span></div>')


def scenario(name, how, risk, now, watch, high):
    """Đầu dòng của một kịch bản: tên, cách đổi, mức tăng giảm so với hiện tại (tính trên số đã làm tròn để khớp với số đang hiện)."""
    change = round(100 * risk) - round(100 * now)
    tone = "err" if risk >= high else "warn" if risk >= watch else "ok"
    tag = "Hiện tại" if name == "Hiện tại" else f"{'+' if change > 0 else '−' if change < 0 else ''}{abs(change)}%"
    return _wrap(f'<div class="row" style="align-items:center"><div><h3 style="font-size:15px">{escape(name)}</h3><p class="small">{escape(how)}</p></div>'
                 f'<div style="display:flex;align-items:center;gap:10px"><span class="pill {tone}">{tag}</span>'
                 f'<span style="min-width:52px;text-align:right;font-size:18px;font-weight:800">{escape(percent(risk))}</span></div></div>')


def scenario_bar(risk, watch, high):
    color = RED if risk >= high else AMBER if risk >= watch else GREEN
    return _wrap(f'<div class="bar tall" aria-hidden="true"><span style="width:{100 * risk:.1f}%;background:{color}"></span><i style="left:{100 * watch:.1f}%"></i></div>')


def card_title(title, pill):
    return _wrap(f'<div class="row" style="align-items:center"><h3 style="color:{DEEP}">{escape(title)}</h3><span class="pill sky">{escape(pill)}</span></div>')


def watch_title(watch):
    return _wrap(f'<div class="row"><span style="font-weight:700">Cảnh báo khi xác suất từ</span><span style="font-size:22px;line-height:1.2;font-weight:800;color:{OCEAN}">{watch:.0%}</span></div>')


def watch_scale(lowest, default, highest):
    return _wrap(f'<div class="row small"><span>{lowest:.0%} (Cảnh báo rộng)</span><span>Mặc định: {default:.0%}</span><span>{highest:.0%} (Cảnh báo chọn lọc)</span></div>')


def tradeoff(now, default, n):
    """Cái được và cái mất của ngưỡng đang chọn so với mặc định; now, default: {t, flagged, precision, recall}, đo trên n lượt."""
    rows = [("Sinh viên bị cảnh báo", "flagged", "", "trong mỗi 100 sinh viên"),
            ("Cảnh báo đúng", "precision", "%", f"{100 - round(100 * now['precision'])} trong 100 cảnh báo là nhầm"),
            ("Bắt được sinh viên rớt hoặc bỏ học", "recall", "%", f"Bỏ sót {100 - round(100 * now['recall'])} trong 100 trường hợp")]
    cells = [_bar(dict(label=label, value=f"{100 * now[k]:.0f}{unit}", width=100 * now[k], mid=100 * default[k], low=False, note=info,
                       ref=f"mặc định: {100 * default[k]:.0f}{unit}")) for label, k, unit, info in rows]
    return _wrap(f'<div class="grid">{"".join(cells)}</div><p class="small" style="margin-top:10px">Vạch đứng là số của ngưỡng mặc định {default["t"]:.0%}. '
                 f"Đo trên tập Validation (n = {thousands(n)} lượt đăng ký mà mô hình không học); với sinh viên khác có thể lệch vài phần trăm.</p>")


def hundred(parts, n):
    """Thanh phân bổ 100 sinh viên; parts: (báo đúng, báo nhầm, bỏ sót, an toàn)."""
    names = [("Báo đúng", OCEAN), ("Báo nhầm", AMBER), ("Bỏ sót", RED), ("An toàn", GREEN)]
    bar = "".join(f'<span style="flex:{k} 0 0;background:{c}"></span>' for k, (_, c) in zip(parts, names))
    legend = [f'<div style="display:flex;align-items:center;gap:7px;font-size:13px;color:{BODY}"><span style="flex:none;width:10px;height:10px;border-radius:50%;background:{c}"></span>'
              f'<span>{name}: <strong style="color:{INK}">{k} SV</strong></span></div>' for k, (name, c) in zip(parts, names)]
    alt = ", ".join(f"{name.lower()} {k}" for k, (name, _) in zip(parts, names))
    return _wrap(f'<div class="tile"><h3 style="font-size:13px">Phân bổ trên mỗi 100 sinh viên (tập Validation, n = {thousands(n)})</h3>'
                 f'<div role="img" aria-label="{alt}" style="display:flex;gap:2px;height:18px;margin:10px 0 12px;border-radius:9px;overflow:hidden">{bar}</div>{_grid(legend, 120)}</div>')


def footer(risk_name, auc, score_name, n):
    auc = f"{auc:.2f}".replace(".", ",")
    strong = f'<strong style="color:{INK}">'
    return _wrap(f'<p class="small" style="margin-top:6px;padding-top:16px;border-top:1px solid {TRACK}">Kết quả chỉ để gợi ý hỗ trợ, không thay cho đánh giá của giảng viên. '
                 f"{strong}Mô hình nguy cơ:</strong> {escape(risk_name)}, ROC-AUC {auc} trên Validation ({thousands(n)} lượt đăng ký). {strong}Mô hình điểm:</strong> {escape(score_name)}. "
                 "Cả hai học từ các khóa 2013–2014, cần huấn luyện lại khi dùng cho khóa mới.</p>")


def scroll_to_detail(count):
    """Cuộn tới các tab khi chúng nằm dưới màn hình (bố cục một cột). count đổi sau mỗi lần bấm để đoạn mã được chạy lại."""
    return (f"<script>/* {count} */ {{ const box = document.querySelector('.st-key-detail'); "
            "if (box.getBoundingClientRect().top > innerHeight / 2) box.scrollIntoView({ behavior: 'smooth' }); }</script>")


# Nút sao chép chạy ngay trên trang, vì trình duyệt chỉ cho ghi vào khay nhớ tạm khi người dùng vừa bấm.
COPY_HTML = '<button type="button">📋 Sao chép phiếu tư vấn</button>'
COPY_CSS = """button { min-height: 38px; padding: 6px 14px; border: 0; border-radius: 12px; cursor: pointer; font: 600 13px/1.5 'Segoe UI', system-ui, sans-serif; white-space: nowrap;
  color: #FFFFFF; background: linear-gradient(135deg, #0EA5E9 0%, #0284C7 100%); box-shadow: 0 4px 12px rgba(2,132,199,.24); }
button:hover { filter: brightness(1.05); }
button:focus-visible { outline: 2px solid #0284C7; outline-offset: 2px; }"""
COPY_JS = """export default function ({ parentElement, data }) {
  const button = parentElement.querySelector('button'), label = '📋 Sao chép phiếu tư vấn';
  button.onclick = async () => {
    let ok = true;
    try { await navigator.clipboard.writeText(data); }
    catch {
      const area = Object.assign(document.createElement('textarea'), { value: data });
      document.body.append(area); area.select(); ok = document.execCommand('copy'); area.remove();
    }
    button.textContent = ok ? '✅ Đã sao chép phiếu!' : '⚠️ Trình duyệt chặn sao chép';
    setTimeout(() => { button.textContent = label; }, 2000);
  };
}"""
