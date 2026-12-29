import streamlit as st

# =============================================================================
# 1. CẤU HÌNH TRANG & GIAO DIỆN
# =============================================================================
st.set_page_config(page_title="Bảng giá & Dự báo chứng khoán VN", page_icon="📈", layout="wide", initial_sidebar_state="collapsed")

# Nạp PyTorch, XGBoost... lần đầu mất vài chục giây: báo cho người dùng trước khi import thay vì để trang trắng.
with st.spinner("Đang khởi động ứng dụng, lần đầu có thể mất 1–2 phút..."):
    import datetime
    import json
    import math
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    import forecast_engine as fe

PROJ_DIR = Path(__file__).resolve().parent
DATA_CLEAN_DIR = PROJ_DIR / "data" / "clean"
DATA_MACRO_DIR = PROJ_DIR / "data" / "macro"
RESULTS_DIR = PROJ_DIR / "results"
OPT_RES_DIR = PROJ_DIR / "results_optimized"
WATCH_FILE = PROJ_DIR / "live" / "watchlist.json"

SECTOR_STOCKS = fe.SECTOR_STOCKS
# Bảng chỉ số trên cùng. Không có HNX-Index vì nguồn DNSE đã ngừng cập nhật chỉ số này.
INDEXES = {"VNINDEX": "VN-Index", "VN30": "VN30", "UPCOM": "UPCoM"}
# Các mã trên HOSE, dùng cho gợi ý tìm kiếm và để tính giá trần/sàn (biên độ 7%).
HOSE_NAMES = {
    "VNM": "Vinamilk", "HPG": "Hòa Phát", "GAS": "PV Gas", "HVN": "Vietnam Airlines", "SSI": "Chứng khoán SSI",
    "VCB": "Vietcombank", "STB": "Sacombank", "VRE": "Vincom Retail", "FPT": "FPT", "MWG": "Thế Giới Di Động",
    "ACB": "Ngân hàng ACB", "BID": "BIDV", "CTG": "VietinBank", "TCB": "Techcombank", "MBB": "MBBank", "VPB": "VPBank",
    "HDB": "HDBank", "TPB": "TPBank", "VIB": "Ngân hàng VIB", "SHB": "Ngân hàng SHB", "VIC": "Vingroup", "VHM": "Vinhomes",
    "MSN": "Masan", "SAB": "Sabeco", "PLX": "Petrolimex", "POW": "PV Power", "GVR": "Cao su Việt Nam", "BVH": "Bảo Việt",
    "VJC": "Vietjet Air", "BCM": "Becamex IDC",
}
NAMES = {**HOSE_NAMES, **INDEXES}
DEFAULT_WATCH = [*SECTOR_STOCKS, "FPT", "SSI", "VCB", "MWG"]
MAX_WATCH = 15
REFRESH_SEC = 30

VN_WEEKDAYS = {0: "T2", 1: "T3", 2: "T4", 3: "T5", 4: "T6", 5: "T7", 6: "CN"}
LOGO = ('<svg xmlns="http://www.w3.org/2000/svg" width="176" height="28" viewBox="0 0 176 28"><g stroke-width="1.6">'
        '<path d="M6 5v20" stroke="#FF5B6E"/><rect x="3" y="9" width="6" height="11" fill="#FF5B6E"/>'
        '<path d="M16 2v21" stroke="#16C784"/><rect x="13" y="5" width="6" height="13" fill="#16C784"/></g>'
        '<text x="28" y="20" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="700" fill="#DCE1EA">Dự báo CK Việt</text></svg>')
# Màu theo quy ước bảng giá Việt Nam: tím = trần, xanh lá = tăng, vàng = tham chiếu, đỏ = giảm, xanh lơ = sàn.
C = dict(bg="#0E1218", panel="#161B24", line="#28303D", text="#DCE1EA", muted="#8B96A8", accent="#4C8DFF",
         up="#16C784", dn="#FF5B6E", ref="#E8B93A", ceil="#C77DFF", floor="#38BDF8")
MD_COLOR = {"up": "green", "dn": "red", "ref": "yellow", "ceil": "violet", "floor": "blue"}
MODEL_COLORS = {"Naive": "#8B96A8", "XGBoost": "#F59E0B", "LSTM": "#2DD4BF", "Ensemble": "#4C8DFF", "SVM": "#F472B6"}
PLOT_CFG = {"displayModeBar": False, "responsive": True}
LEGEND_BOTTOM = dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5, font=dict(size=11))

_axis = dict(gridcolor="#1F2631", linecolor=C["line"], zerolinecolor=C["line"], tickfont=dict(color=C["muted"], size=11))
PLOT_TEMPLATE = go.layout.Template(layout=dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=C["text"], size=12, family='"Source Sans", sans-serif'), xaxis=_axis, yaxis=_axis,
    title=dict(font=dict(size=14)), hoverlabel=dict(bgcolor="#1C222D", bordercolor=C["line"], font=dict(color=C["text"]))))

st.markdown(
    f"""
<style>
    :root {{ --up: {C['up']}; --dn: {C['dn']}; --ref: {C['ref']}; --ceil: {C['ceil']}; --floor: {C['floor']};
             --panel: {C['panel']}; --line: {C['line']}; --text: {C['text']}; --muted: {C['muted']}; --accent: {C['accent']}; }}
""" + """
    #MainMenu, footer { visibility: hidden; }
    [data-testid="stHeader"] { background: var(--panel); border-bottom: 1px solid var(--line); }
    .block-container { padding: 4.4rem 1.2rem 2rem; max-width: 1680px; }
    [data-testid="stMain"] [data-testid="stVerticalBlock"] { gap: .6rem; }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] { gap: .6rem; }
    [data-testid="stMain"] h5 { font-size: 1rem; font-weight: 600; padding: 0 0 .2rem; }
    /* Streamlit đặt lề âm dưới mỗi khối markdown, làm các khối HTML đè lên nhau */
    [data-testid="stMain"] .stMarkdown [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
    [data-testid="stMain"] .stMarkdown [data-testid="stMarkdownContainer"] > p:last-child { margin-bottom: 0; }
    .strip, .quote, .kv, .kpi-val { font-variant-numeric: tabular-nums; }
    .up, .tone-up { color: var(--up); } .dn, .tone-dn { color: var(--dn); } .ref { color: var(--ref); }
    .ceil { color: var(--ceil); } .floor { color: var(--floor); } .tone-fl, .muted { color: var(--muted); }

    .strip { display: flex; flex-wrap: wrap; align-items: center; column-gap: 1.8rem; row-gap: .2rem; font-size: .92rem; }
    .strip b { margin-right: .5rem; }
    .strip .clock { margin-left: auto; color: var(--muted); }
    .dot { display: inline-block; width: .5rem; height: .5rem; border-radius: 50%; margin-right: .35rem; background: var(--muted); }
    .dot.open { background: var(--up); } .dot.pause { background: var(--ref); }

    .quote { display: flex; flex-wrap: wrap; align-items: center; column-gap: 2rem; row-gap: .5rem;
             background: var(--panel); border: 1px solid var(--line); border-radius: 4px; padding: .55rem 1rem; }
    .q-sym { font-size: 1.45rem; font-weight: 700; line-height: 1.2; }
    .q-name { font-size: .82rem; color: var(--muted); }
    .q-price { font-size: 1.9rem; font-weight: 700; line-height: 1.1; }
    .q-chg { font-size: .95rem; font-weight: 600; margin-left: .6rem; }
    .q-stats { display: flex; flex-wrap: wrap; column-gap: 1.5rem; row-gap: .3rem; }
    .q-stats span { display: block; font-size: .76rem; color: var(--muted); }
    .q-stats b { font-size: .95rem; font-weight: 600; }

    .kv { width: 100%; border-collapse: collapse; font-size: .93rem; }
    .kv td { border: 0; border-bottom: 1px solid var(--line); padding: .38rem 0; }
    .kv tr:last-child td { border-bottom: 0; }
    .kv td:first-child { color: var(--muted); } .kv td:last-child { text-align: right; font-weight: 600; }

    /* Danh mục theo dõi: mỗi dòng là một nút, chia ba cột mã / giá / % */
    .st-key-watchlist [data-testid="stVerticalBlock"], .st-key-watchlist { gap: 0 !important; }
    .st-key-watchlist button { border: 0; border-bottom: 1px solid var(--line); border-radius: 0; background: transparent;
                               min-height: 2.15rem; padding: .2rem .5rem; }
    .st-key-watchlist button:hover { background: #1C222D; }
    .st-key-watchlist button[kind="primary"] { background: #1B2A45; box-shadow: inset 3px 0 0 var(--accent); }
    .st-key-watchlist button > div, .st-key-watchlist button > div > span, .st-key-watchlist button [data-testid="stMarkdownContainer"] { width: 100%; }
    .st-key-watch_on button { color: var(--ref); }
    .st-key-watchlist button p, .watch-head { display: grid; grid-template-columns: 1.1fr 1fr 1fr; width: 100%; text-align: right;
                                              font-variant-numeric: tabular-nums; color: var(--text); }
    .st-key-watchlist button p strong, .watch-head span:first-child { text-align: left; }
    .watch-head { font-size: .78rem; color: var(--muted); padding: 0 .5rem .25rem; border-bottom: 1px solid var(--line); }

    .kpi-label { font-size: .8rem; color: var(--muted); }
    .kpi-val { font-size: 1.35rem; font-weight: 700; }
    .kpi-card { background: var(--panel); border: 1px solid var(--line); border-radius: 4px; padding: .6rem .9rem; min-height: 92px; font-size: .84rem; }
    .def-box { border-left: 3px solid var(--accent); padding: .1rem .9rem; color: var(--muted); font-size: .93rem; }
    .def-box b { color: var(--text); }
    .signal { padding: .6rem; border-radius: 4px; font-weight: 700; text-align: center; }
    .signal small { font-weight: 400; }
    .signal-up { background: #0F3327; color: var(--up); }
    .signal-dn { background: #3A1A22; color: var(--dn); }
    .signal-na { background: #1C222D; color: var(--muted); }
    .live-badge { display: inline-block; white-space: nowrap; padding: .05rem .5rem; border-radius: 3px; font-size: .8rem; }
    .badge-live { background: #0F3327; color: var(--up); }
    .badge-cache { background: #3A2F12; color: var(--ref); }
    @media (max-width: 640px) { .strip .clock { margin-left: 0; } .quote { column-gap: 1.2rem; } .block-container { padding: 4.4rem .7rem 2rem; } }
</style>
""",
    unsafe_allow_html=True,
)


# =============================================================================
# 2. DỮ LIỆU HIỂN THỊ (GIÁ REAL-TIME & VĨ MÔ)
# =============================================================================
def market_status():
    """Trạng thái phiên theo giờ Việt Nam (chưa tính ngày lễ)."""
    now = fe.vn_now()
    t = now.time()
    if now.weekday() >= 5:
        status, css = "Cuối tuần, thị trường đóng cửa", ""
    elif datetime.time(9, 0) <= t <= datetime.time(11, 30):
        status, css = "Phiên sáng", "open"
    elif datetime.time(11, 30) < t < datetime.time(13, 0):
        status, css = "Nghỉ trưa", "pause"
    elif datetime.time(13, 0) <= t <= datetime.time(14, 45):
        status, css = "Phiên chiều", "open"
    else:
        status, css = "Ngoài giờ giao dịch", ""
    return now, status, css


def _fetch_bars(symbol: str, resolution: str, lookback_days: int):
    try:
        return fe.fetch_dnse(symbol, resolution, lookback_days), "LIVE"
    except Exception:
        path = DATA_CLEAN_DIR / f"{symbol}.csv"
        if not path.exists():
            return pd.DataFrame(), "ERR"
        df = pd.read_csv(path, parse_dates=["Date"]).rename(columns={"Date": "Datetime"})
        return df.tail(250).reset_index(drop=True), "CACHE"


@st.cache_data(ttl=10, show_spinner=False)
def fetch_bars_live(symbol: str, resolution: str, lookback_days: int):
    if resolution != "1W":
        return _fetch_bars(symbol, resolution, lookback_days)
    # Nến tuần của DNSE cập nhật trễ, nên gộp từ nến ngày để tuần hiện tại khớp giá mới nhất.
    df, src = _fetch_bars(symbol, "1D", lookback_days)
    if src != "LIVE":
        return df, src
    week = (df["Datetime"] - pd.to_timedelta(df["Datetime"].dt.dayofweek, unit="D")).dt.normalize()
    return (df.groupby(week).agg(Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"), Volume=("Volume", "sum"))
            .reset_index(), src)


def hose_limits(ref: float):
    """Giá (trần, sàn) HOSE: ±7%, làm tròn theo bước giá về phía trong biên độ."""
    def tick(p):
        return 0.01 if p < 10 else (0.05 if p < 50 else 0.1)
    up, dn = ref * 1.07, ref * 0.93
    return round(math.floor(up / tick(up) + 1e-6) * tick(up), 2), round(math.ceil(dn / tick(dn) - 1e-6) * tick(dn), 2)


@st.cache_data(ttl=15, show_spinner=False)
def fetch_quotes(symbols: tuple) -> dict:
    """Giá phiên gần nhất của nhiều mã; mã không có dữ liệu thì không xuất hiện trong kết quả."""
    def _one(sym):
        df, src = _fetch_bars(sym, "1D", 45)
        if len(df) < 2:
            return sym, None
        last, ref = df.iloc[-1], float(df["Close"].iloc[-2])
        ceil, floor = hose_limits(ref) if sym in HOSE_NAMES else (None, None)
        return sym, {"ref": ref, "ceil": ceil, "floor": floor, "price": float(last["Close"]), "open": float(last["Open"]),
                     "high": float(last["High"]), "low": float(last["Low"]), "volume": float(last["Volume"]),
                     "chg": float(last["Close"]) - ref, "pct": (float(last["Close"]) / ref - 1.0) * 100.0,
                     "date": last["Datetime"], "live": src == "LIVE", "spark": df["Close"].tail(20).tolist()}

    with ThreadPoolExecutor(max_workers=min(8, len(symbols))) as ex:
        return {s: q for s, q in ex.map(_one, symbols) if q is not None}


@st.cache_data(ttl=120, show_spinner=False)
def fetch_macro_snapshot():
    def _one(item):
        key, (ysym, desc) = item
        try:
            df, src = fe.fetch_yahoo(ysym, 20), "Live (Yahoo)"
        except Exception:
            path = DATA_MACRO_DIR / f"{key}.csv"
            if not path.exists():
                return None
            df, src = pd.read_csv(path, parse_dates=["Date"]), "Bản lưu cục bộ"
        if len(df) < 2:
            return None
        c1, c0 = float(df["Close"].iloc[-1]), float(df["Close"].iloc[-2])
        return {"Chỉ số": desc, "Giá trị": c1, "Thay đổi (%)": (c1 / c0 - 1.0) * 100.0,
                "Ngày": df["Date"].iloc[-1].strftime("%d/%m"), "Nguồn": src}

    with ThreadPoolExecutor(max_workers=len(fe.MACRO_INFO)) as ex:
        return pd.DataFrame([r for r in ex.map(_one, fe.MACRO_INFO.items()) if r is not None])


# --- Mã đang xem và danh mục theo dõi ---
def clean_symbol(s) -> str:
    return "".join(ch for ch in str(s or "").upper() if ch.isascii() and ch.isalnum())[:10]


def load_watch() -> list:
    try:
        syms = [clean_symbol(s) for s in json.loads(WATCH_FILE.read_text(encoding="utf-8"))]
        return [s for s in dict.fromkeys(syms) if s][:MAX_WATCH]
    except (OSError, ValueError, TypeError):
        return list(DEFAULT_WATCH)


def pick_symbol(sym: str):
    st.session_state["sym"] = st.session_state["last_sym"] = sym


def on_search():
    pick_symbol(clean_symbol(st.session_state["sym"]) or st.session_state["last_sym"])


def toggle_watch(sym: str):
    w = st.session_state["watch"]
    st.session_state["watch"] = [s for s in w if s != sym] if sym in w else w + [sym]
    try:
        WATCH_FILE.parent.mkdir(exist_ok=True)
        WATCH_FILE.write_text(json.dumps(st.session_state["watch"]), encoding="utf-8")
    except OSError:
        st.toast("Không ghi được danh mục ra đĩa, chỉ giữ trong phiên này.")


def all_quotes() -> dict:
    """Mọi khối trên trang dùng chung một lần tải."""
    return fetch_quotes(tuple(dict.fromkeys([*INDEXES, *st.session_state["watch"], st.session_state["sym"]])))


def price_tone(p: float, q: dict) -> str:
    if q["ceil"] is not None and p >= q["ceil"] - 1e-6:
        return "ceil"
    if q["floor"] is not None and p <= q["floor"] + 1e-6:
        return "floor"
    return "ref" if abs(p - q["ref"]) < 1e-6 else ("up" if p > q["ref"] else "dn")


# =============================================================================
# 3. DỰ BÁO (đọc mô hình đã lưu; chỉ train khi chưa có hoặc đủ 5 phiên)
# =============================================================================
@st.cache_data(ttl=300, show_spinner=False)
def cached_forecast(symbol: str, include_exog: bool, allow_train: bool = True):
    return fe.get_forecast(symbol, include_exog=include_exog, allow_train=allow_train)


def saved_forecast(symbol: str):
    """Dự báo từ mô hình đã lưu; None nếu chưa có mô hình. Không bao giờ huấn luyện."""
    if not fe._bundle_path(symbol, include_exog).exists():
        return None
    try:
        return cached_forecast(symbol, include_exog, allow_train=False)
    except fe.ForecastError:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def cached_risk(symbol: str):
    return fe.get_risk(symbol)


def risk_or_none(symbol: str):
    """Rủi ro cho các trang dùng nó làm phần phụ: không tính được thì bỏ qua, không chặn cả trang."""
    try:
        return cached_risk(symbol)
    except fe.ForecastError:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def sector_risks(symbols: tuple) -> dict:
    def _one(sym):
        try:
            return sym, fe.get_risk(sym)
        except fe.ForecastError:
            return sym, None

    with ThreadPoolExecutor(max_workers=len(symbols)) as ex:
        return dict(ex.map(_one, symbols))


def forecast_or_explain(symbol: str, include_exog: bool):
    """Lấy dự báo; nếu không được thì giải thích ngay trên trang và trả về None."""
    first = fe.load_bundle(symbol, include_exog) is None
    msg = (f"Lần đầu dự báo {symbol}: đang huấn luyện mô hình, mất khoảng 30–60 giây. Các lần sau sẽ mở ngay."
           if first else f"Đang cập nhật dự báo {symbol}...")
    try:
        with st.spinner(msg):
            return cached_forecast(symbol, include_exog)
    except fe.ForecastError as e:
        st.warning(str(e))
    return None


def forecast_table(res: dict, include_svm: bool) -> pd.DataFrame:
    p0, rows = res["latest_close"], []
    for h, d in zip(fe.HORIZONS, res["future_dates"]):
        r_ens = fe.ensemble_ret(res["ret"], h, include_svm)
        rows.append({"Bước": f"t+{h}", "Date": d, "Ngày": f"{VN_WEEKDAYS[d.day_of_week]} {d:%d/%m}", "Naive": p0,
               **{k: p0 * np.exp(res["ret"][k][h]) for k in ("XGBoost", "LSTM", "SVM")},
               "Ensemble": p0 * np.exp(r_ens), "Thay đổi (%)": (np.exp(r_ens) - 1.0) * 100.0})
    return pd.DataFrame(rows)


def backtest_table(res: dict, include_svm: bool) -> pd.DataFrame:
    df = res["evaluation"]["reg"]
    if include_svm:
        return df[df["Mô hình"] != "Ensemble"].replace({"Mô hình": {"Ensemble+SVM": "Ensemble"}})
    return df[~df["Mô hình"].isin(["SVM", "Ensemble+SVM"])]


def reliability_of(res: dict, model: str, h: int):
    c = res["evaluation"]["cls"]
    c = c[c["h"] == h].set_index("Mô hình")["Accuracy"]
    level, text = fe.reliability(c[model], c["Baseline"], h)
    return level, text, float(c[model]), float(c["Baseline"])


# =============================================================================
# 4. THÀNH PHẦN GIAO DIỆN
# =============================================================================
def tone(x: float) -> str:
    return "tone-up" if x > 0 else ("tone-dn" if x < 0 else "tone-fl")


def kpi(col, label: str, value: str, sub: str, tone_cls: str = "tone-fl"):
    col.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-val">{value}</div>'
        f'<div class="{tone_cls}">{sub}</div></div>', unsafe_allow_html=True)


RISK_TONE = {"Thấp": "tone-up", "Trung bình": "tone-fl", "Cao": "tone-dn"}


def band_text(risk: dict, h: int = 5) -> str:
    lo, hi = risk["latest_close"] * np.exp(risk["bands"]["80"][h])
    return f"{lo:,.1f}–{hi:,.1f}"


def disclaimer():
    st.caption("Chỉ phục vụ nghiên cứu, không phải khuyến nghị đầu tư. Ngày dự báo là dự kiến, chưa trừ nghỉ Tết và nghỉ bù.")


def model_status(res: dict):
    n = res["sessions_to_retrain"]
    nxt = f"train lại sau {n} phiên nữa" if n else "đã đến hạn train lại"
    if res["fallback"]:
        badge = '<span class="live-badge badge-cache">Dữ liệu dự phòng</span>'
    else:
        badge = '<span class="live-badge badge-live">Dữ liệu live</span>'
    st.markdown(
        f'**{res["symbol"]}** · dự báo từ phiên đã đóng cửa **{res["latest_date"]:%d/%m/%Y}** · {badge}<br>'
        f'<span class="tone-fl">Mô hình {res["n_features"]} biến, học dữ liệu {res["train_from"]:%d/%m/%Y} – {res["data_to"]:%d/%m/%Y}, '
        f'train lúc {res["trained_at"]:%H:%M %d/%m}, {nxt}.</span>', unsafe_allow_html=True)
    if res["fallback"]:
        st.warning(f"Không lấy được dữ liệu mới cho {', '.join(res['fallback'])}, đang dùng bản lưu cục bộ. "
                   "Dự báo có thể đã cũ và sẽ không được ghi vào nhật ký.")


def cone_figure(res: dict, risk: dict | None, title: str, height: int):
    """Giá 40 phiên gần nhất và khoảng giá 80%/95% từ mô hình rủi ro. Trả về (biểu đồ, trục ngày của phần dự báo)."""
    hist, last_c = res["hist_40"], res["latest_close"]
    hist_x = hist["Date"].dt.strftime("%d/%m").tolist()
    anchor_x = [hist_x[-1]] + [d.strftime("%d/%m") for d in res["future_dates"]]
    all_x = hist_x + anchor_x[1:]
    fig = go.Figure()
    if risk is not None:
        for name, color in (("95", "rgba(76,141,255,0.12)"), ("80", "rgba(76,141,255,0.24)")):
            lo, hi = zip(*[(1.0, 1.0)] + [tuple(np.exp(risk["bands"][name][h])) for h in fe.HORIZONS])
            fig.add_trace(go.Scatter(x=anchor_x + anchor_x[::-1], y=[last_c * v for v in hi + lo[::-1]], fill="toself", fillcolor=color,
                                     line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip", name=f"Khoảng {name}%"))
    fig.add_trace(go.Scatter(x=hist_x, y=hist["Close"], mode="lines", name="Giá lịch sử", line=dict(color=C["text"], width=2)))
    fig.add_vline(x=hist_x[-1], line_dash="dash", line_color=C["muted"], line_width=1.2)
    fig.update_layout(template=PLOT_TEMPLATE, title=dict(text=title, x=0), yaxis_title="Giá đóng cửa", hovermode="x unified", height=height,
                      margin=dict(l=45, r=20, t=50, b=68), legend=LEGEND_BOTTOM)
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=all_x, tickmode="array",
                     tickvals=all_x[::max(1, len(all_x) // 10)], showgrid=False)
    return fig, anchor_x


def render_cone_chart(res: dict, fdf: pd.DataFrame, risk: dict | None, include_svm: bool, height: int = 440):
    fig, anchor_x = cone_figure(res, risk, f"Dự báo 5 phiên tới · {res['symbol']}", height)
    for m in ["Naive", "XGBoost", "LSTM"] + (["SVM"] if include_svm else []) + ["Ensemble"]:
        naive, ens = m == "Naive", m == "Ensemble"
        fig.add_trace(go.Scatter(
            x=anchor_x, y=[res["latest_close"]] + fdf[m].tolist(), mode="lines" if naive else "lines+markers",
            name={"Naive": "Giá không đổi", "Ensemble": "Trung bình"}.get(m, m), marker=dict(size=6.5 if ens else 4.5),
            line=dict(color=MODEL_COLORS[m], width=2.8 if ens else 1.6, dash="dot" if naive else "solid")))
    return fig


def render_gauge(value: float, title: str, thr: float, color: str, height: int = 210):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, number={"suffix": "%", "valueformat": ".1f", "font": {"size": 36}},
        title={"text": title, "font": {"size": 12.5}},
        gauge={"bgcolor": "rgba(0,0,0,0)", "borderwidth": 0, "axis": {"range": [0, 100], "tickcolor": C["muted"]}, "bar": {"color": color},
               "steps": [{"range": [0, thr], "color": "#3A1A22"}, {"range": [thr, 100], "color": "#0F3327"}],
               "threshold": {"line": {"color": C["text"], "width": 2.5}, "value": thr}}))
    fig.update_layout(template=PLOT_TEMPLATE, height=height, margin=dict(l=36, r=36, t=58, b=8))
    return fig


def render_index_strip():
    now, status, css = market_status()
    quotes, items = all_quotes(), ""
    for sym, name in INDEXES.items():
        q = quotes.get(sym)
        if q:
            items += (f'<span><b>{name}</b><span class="{price_tone(q["price"], q)}">{q["price"]:,.2f} '
                      f'&nbsp;{q["chg"]:+,.2f} ({q["pct"]:+.2f}%)</span></span>')
    st.markdown(f'<div class="strip">{items}<span class="clock"><i class="dot {css}"></i>{status} · {now:%H:%M %d/%m/%Y}</span></div>', unsafe_allow_html=True)


def render_quote():
    sym = st.session_state["sym"]
    q = all_quotes().get(sym)
    if q is None:
        st.error(f"Không tìm thấy dữ liệu cho mã {sym}. Kiểm tra lại mã hoặc kết nối mạng.")
        return
    t = price_tone(q["price"], q)
    cells = [("TC", q["ref"], "ref")]
    if q["ceil"] is not None:
        cells += [("Trần", q["ceil"], "ceil"), ("Sàn", q["floor"], "floor")]
    cells += [(label, q[k], price_tone(q[k], q)) for label, k in (("Mở cửa", "open"), ("Cao", "high"), ("Thấp", "low"))]
    stats = "".join(f'<div><span>{label}</span><b class="{css}">{v:,.2f}</b></div>' for label, v, css in cells)
    stats += f'<div><span>Khối lượng</span><b>{q["volume"]:,.0f}</b></div>'
    sub = NAMES.get(sym, "Cổ phiếu") + (" · HOSE" if sym in HOSE_NAMES else "")
    badge = "" if q["live"] else ' <span class="live-badge badge-cache">Bản lưu, có thể đã cũ</span>'
    st.markdown(
        f'<div class="quote"><div><div class="q-sym">{sym}</div><div class="q-name">{sub}</div></div>'
        f'<div><span class="q-price {t}">{q["price"]:,.2f}</span><span class="q-chg {t}">{q["chg"]:+,.2f} ({q["pct"]:+.2f}%)</span>'
        f'<div class="q-name">{UNIT} · phiên {q["date"]:%d/%m/%Y}{badge}</div></div>'
        f'<div class="q-stats">{stats}</div></div>', unsafe_allow_html=True)


def render_watchlist():
    quotes, clicked = all_quotes(), False
    with st.container(border=True):
        st.markdown("##### Danh mục theo dõi")
        with st.container(key="watchlist"):
            st.markdown('<div class="watch-head"><span>Mã</span><span>Giá</span><span>+/- %</span></div>', unsafe_allow_html=True)
            for sym in st.session_state["watch"]:
                q = quotes.get(sym)
                if q:
                    color = MD_COLOR[price_tone(q["price"], q)]
                    label = f'**{sym}** :{color}[{q["price"]:,.2f}] :{color}[{q["pct"]:+.2f}%]'
                else:
                    label = f"**{sym}** :gray[–] :gray[–]"
                clicked |= st.button(label, key=f"w_{sym}", width="stretch", on_click=pick_symbol, args=(sym,),
                                     type="primary" if sym == st.session_state["sym"] else "secondary")
        if not st.session_state["watch"]:
            st.caption("Chưa có mã nào. Tìm một mã rồi bấm “Theo dõi”.")
    if clicked:
        st.rerun()  # nút nằm trong fragment: phải chạy lại cả trang để đổi mã ở các khối khác


def candle_figure(df_rt: pd.DataFrame, code: str, overlays: list, sub_ind, quote, risk, res):
    """Nến + khối lượng + chỉ báo phụ; khung ngày có thêm khoảng giá dự báo 5 phiên."""
    n = min(len(df_rt), 130)
    dfp, c = df_rt.tail(n).reset_index(drop=True), df_rt["Close"]
    cut = lambda s: s.tail(n).values
    fmt = "%d/%m/%Y" if code in ("1D", "1W") else "%d/%m %H:%M"
    x = dfp["Datetime"].dt.strftime(fmt).tolist()
    all_x = list(x)
    fig = make_subplots(rows=3 if sub_ind else 2, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.62, 0.15, 0.23] if sub_ind else [0.8, 0.2])

    if risk is not None and risk["latest_date"].strftime(fmt) in x:
        ax = [risk["latest_date"].strftime(fmt)] + [d.strftime(fmt) for d in risk["future_dates"]]
        all_x += [d for d in ax if d not in all_x]
        for name, color in (("95", "rgba(76,141,255,0.12)"), ("80", "rgba(76,141,255,0.24)")):
            lo, hi = zip(*[(1.0, 1.0)] + [tuple(np.exp(risk["bands"][name][h])) for h in fe.HORIZONS])
            fig.add_trace(go.Scatter(x=ax + ax[::-1], y=[risk["latest_close"] * v for v in hi + lo[::-1]], fill="toself", fillcolor=color,
                                     line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip", name=f"Khoảng giá {name}%"), row=1, col=1)
        if res is not None and res["latest_date"] == risk["latest_date"]:
            fig.add_trace(go.Scatter(x=ax, y=[res["latest_close"]] + forecast_table(res, include_svm)["Ensemble"].tolist(), mode="lines", name="Giá dự báo",
                                     line=dict(color=C["accent"], width=2, dash="dot"), hovertemplate="%{y:,.2f}"), row=1, col=1)

    fig.add_trace(go.Candlestick(x=x, open=dfp["Open"], high=dfp["High"], low=dfp["Low"], close=dfp["Close"], name="Giá", showlegend=False,
                                 increasing=dict(line=dict(color=C["up"], width=1), fillcolor=C["up"]),
                                 decreasing=dict(line=dict(color=C["dn"], width=1), fillcolor=C["dn"])), row=1, col=1)
    lines = {"EMA 7": (lambda: c.ewm(span=7, adjust=False).mean(), "#38BDF8"), "SMA 20": (lambda: c.rolling(20, min_periods=5).mean(), "#F59E0B"),
             "SMA 60": (lambda: c.rolling(60, min_periods=10).mean(), "#C77DFF")}
    for name in [o for o in overlays if o in lines]:
        fig.add_trace(go.Scatter(x=x, y=cut(lines[name][0]()), mode="lines", name=name, line=dict(color=lines[name][1], width=1.3), hovertemplate="%{y:,.2f}"), row=1, col=1)
    if "Bollinger" in overlays:
        mid, sd = cut(c.rolling(20, min_periods=5).mean()), cut(c.rolling(20, min_periods=5).std())
        band = dict(color="#8B96A8", width=1, dash="dot")
        fig.add_trace(go.Scatter(x=x, y=mid + 2 * sd, mode="lines", name="Bollinger", line=band, hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=mid - 2 * sd, mode="lines", showlegend=False, line=band, fill="tonexty", fillcolor="rgba(139,150,168,0.08)", hoverinfo="skip"), row=1, col=1)

    updown = lambda cond: np.where(cond, C["up"], C["dn"])
    fig.add_trace(go.Bar(x=x, y=dfp["Volume"], name="Khối lượng", showlegend=False, marker=dict(color=updown(dfp["Close"] >= dfp["Open"]), line_width=0),
                         opacity=0.6, hovertemplate="%{y:,.0f}"), row=2, col=1)
    if sub_ind == "RSI":
        fig.add_trace(go.Scatter(x=x, y=cut(fe.compute_rsi(c)), mode="lines", showlegend=False, name="RSI 14", line=dict(color="#C77DFF", width=1.4), hovertemplate="%{y:.1f}"), row=3, col=1)
        for lvl in (30, 70):
            fig.add_hline(y=lvl, line_dash="dash", line_color=C["muted"], line_width=1, row=3, col=1)
        fig.update_yaxes(range=[0, 100], tickvals=[30, 70], row=3, col=1)
    elif sub_ind == "MACD":
        macd, sig, hist = map(cut, fe.compute_macd(c))
        fig.add_trace(go.Bar(x=x, y=hist, showlegend=False, name="Histogram", marker=dict(color=updown(hist >= 0), line_width=0), opacity=0.6, hovertemplate="%{y:.3f}"), row=3, col=1)
        for y, name, color in ((macd, "MACD", "#38BDF8"), (sig, "Tín hiệu", "#F59E0B")):
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", showlegend=False, name=name, line=dict(color=color, width=1.3), hovertemplate="%{y:.3f}"), row=3, col=1)

    last = float(dfp["Close"].iloc[-1])
    color = C[price_tone(last, quote)] if quote else C["muted"]
    fig.add_hline(y=last, line_dash="dot", line_color=color, line_width=1, row=1, col=1)
    fig.add_annotation(xref="paper", x=1, xanchor="left", yref="y", y=last, text=f"<b>{last:,.2f}</b>", showarrow=False, bgcolor=color, font=dict(color="#0E1218", size=11), borderpad=3)
    ticks = all_x[::max(1, len(all_x) // 9)]
    fig.update_layout(template=PLOT_TEMPLATE, height=560 if sub_ind else 470, margin=dict(l=22, r=62, t=26, b=24), hovermode="x unified", bargap=0.25,
                      uirevision=f"{st.session_state['sym']}-{code}", legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(size=11)))
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=all_x, range=[-0.5, len(all_x) - 0.5], tickmode="array", tickvals=ticks,
                     ticktext=[t[:5] if code == "1D" else (t[3:] if code == "1W" else t) for t in ticks], rangeslider_visible=False,
                     showgrid=False, showspikes=True, spikemode="across", spikethickness=1, spikedash="dot", spikecolor=C["muted"])
    fig.update_yaxes(side="right")
    return fig


TIMEFRAMES = {"1m": ("1", 5), "5m": ("5", 10), "15m": ("15", 25), "30m": ("30", 45), "1H": ("1H", 90), "1D": ("1D", 365), "1W": ("1W", 1100)}


def render_chart_panel():
    sym = st.session_state["sym"]
    render_quote()
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            tf = st.segmented_control("Khung thời gian", list(TIMEFRAMES), default="1D", key="tf", required=True, persist_state="session", label_visibility="collapsed")
            with st.popover("Chỉ báo", icon=":material/show_chart:"):
                overlays = st.pills("Vẽ trên giá", ["EMA 7", "SMA 20", "SMA 60", "Bollinger"], selection_mode="multi", default=["SMA 20", "SMA 60"], key="overlays", persist_state="session")
                sub_ind = st.pills("Khung phụ", ["RSI", "MACD"], key="sub_ind", persist_state="session")
            show_cone = st.toggle("Khoảng giá dự báo", value=True, key="show_cone", persist_state="session", disabled=tf != "1D",
                                  help="Khoảng giá 5 phiên tới theo mô hình rủi ro, chỉ có ở khung 1D.")
        code, days = TIMEFRAMES[tf]
        df_rt, src = fetch_bars_live(sym, code, days)
        if df_rt.empty:
            st.info("Chưa có dữ liệu để vẽ biểu đồ.")
            return
        if src != "LIVE":
            st.warning("Mất kết nối DNSE: đang hiển thị nến ngày đã lưu, không phải khung bạn chọn.")
            code = "1D"
        cone = show_cone and code == "1D"
        fig = candle_figure(df_rt, code, overlays, sub_ind, all_quotes().get(sym), risk_or_none(sym) if cone else None, saved_forecast(sym) if cone else None)
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG, theme=None, key="main_chart")


def render_forecast_panel():
    """Tóm tắt dự báo cạnh biểu đồ. Không tự train: chọn mã khác phải ra kết quả ngay."""
    sym = st.session_state["sym"]
    with st.container(border=True):
        st.markdown("##### Dự báo 5 phiên tới")
        risk, res = risk_or_none(sym), saved_forecast(sym)
        rows, note = [], ""
        if res is not None:
            t5, p_up = forecast_table(res, include_svm).iloc[-1], res["prob"]["Ensemble"][5]
            level, _, acc, base_acc = reliability_of(res, "Ensemble", 5)
            bt = backtest_table(res, include_svm)
            mape = bt[bt["Tầm dự báo"] == "t+5"].set_index("Mô hình")["MAPE (%)"]
            weak = mape["Naive"] <= mape["Ensemble"] or level == "bad"
            chg = t5["Thay đổi (%)"]
            rows += [("Giá dự báo", f'{t5["Ensemble"]:,.2f} ({chg:+.1f}%)', "muted" if weak else tone(chg)),
                     ("Khả năng tăng", f"{p_up:.0%}", "muted" if level != "ok" else tone(p_up - 0.5))]
            note = (f"60 phiên kiểm chứng: giá sai {mape['Ensemble']:.2f}% (đoán giá không đổi sai {mape['Naive']:.2f}%), xu hướng đúng {acc:.0%} "
                    f"(đoán theo số đông đúng {base_acc:.0%}). " + ("**Mô hình chưa tốt hơn cách đoán đơn giản, không nên dựa vào.**" if weak
                                                                  else "Mức chênh nhỏ, chưa bảo đảm cho tương lai."))
        if risk is not None:
            rows += [("Mức rủi ro", risk["level"], RISK_TONE[risk["level"]]), ("Khoảng giá 80%", band_text(risk), ""),
                     (f"Khả năng giảm hơn {fe.RISK_DROP:.0%}", "< 1%" if risk["p_drop"] < 0.01 else f"{risk['p_drop']:.0%}", "")]
        if rows:
            st.markdown('<table class="kv">' + "".join(f'<tr><td>{a}</td><td class="{css}">{b}</td></tr>' for a, b, css in rows) + "</table>", unsafe_allow_html=True)
        if note:
            st.caption(note)
        due = res is not None and not res["sessions_to_retrain"]
        if risk is None and res is None:
            st.caption("Mã này chưa đủ dữ liệu để dự báo.")
        elif res is None or due:
            if st.button("Cập nhật mô hình" if due else f"Dự báo giá {sym}", type="primary", width="stretch", icon=":material/play_arrow:",
                         help="Huấn luyện mô hình cho mã này, khoảng 30–60 giây. Kết quả được lưu lại cho các lần sau."):
                if forecast_or_explain(sym, include_exog) is not None:
                    cached_forecast.clear()
                    st.rerun()
        if res is not None:
            st.page_link(PG["price"], label="Xem chi tiết dự báo", icon=":material/arrow_forward:")


BOARD_COLS = ["Mã", "Tên", "Trần", "Sàn", "TC", "Giá", "+/-", "%", "Khối lượng", "Mở cửa", "Cao", "Thấp", "20 phiên"]


def on_board_select():
    cells = st.session_state["board"]["selection"]["cells"]
    if cells:
        pick_symbol(st.session_state["board_syms"][cells[0][0]])
        st.session_state["goto_stock"] = True


def render_board():
    if st.session_state.pop("goto_stock", False):  # vừa bấm vào một dòng của bảng
        st.switch_page(PG["stock"])
    quotes = all_quotes()
    syms = [s for s in st.session_state["watch"] if s in quotes]
    st.session_state["board_syms"] = syms
    if not syms:
        st.info("Danh mục trống hoặc chưa lấy được giá. Tìm một mã rồi bấm “Theo dõi”.")
        return
    raw = [quotes[s] for s in syms]
    df = pd.DataFrame([[s, NAMES.get(s, "–"), *("–" if q[k] is None else f"{q[k]:,.2f}" for k in ("ceil", "floor")), q["ref"], q["price"], q["chg"], q["pct"], q["volume"],
                        q["open"], q["high"], q["low"], q["spark"]] for s, q in zip(syms, raw)], columns=BOARD_COLS)

    def paint(d):
        css = pd.DataFrame("", index=d.index, columns=d.columns)
        for i, q in enumerate(raw):
            main = price_tone(q["price"], q)
            tones = {"Mã": main, "Trần": "ceil", "Sàn": "floor", "TC": "ref", "Giá": main, "+/-": main, "%": main,
                     "Mở cửa": price_tone(q["open"], q), "Cao": price_tone(q["high"], q), "Thấp": price_tone(q["low"], q)}
            for col, t in tones.items():
                css.loc[i, col] = f"color: {C[t]}"
        return css

    price = {c: "{:,.2f}" for c in ("TC", "Giá", "Mở cửa", "Cao", "Thấp")}
    st.dataframe(df.style.apply(paint, axis=None).format({**price, "+/-": "{:+,.2f}", "%": "{:+.2f}%", "Khối lượng": "{:,.0f}"}),
                 width="stretch", hide_index=True, height="content", key="board", on_select=on_board_select, selection_mode="single-cell",
                 column_config={**{c: st.column_config.TextColumn(c, alignment="right") for c in ("Trần", "Sàn")},
                                "20 phiên": st.column_config.LineChartColumn("20 phiên", color="auto")})


def ablation_bars(df: pd.DataFrame, metric: str, title: str, colors: tuple, refs: list, y_max: float):
    """Cột 28 và 36 biến; các mốc tham chiếu nằm trong chú giải để không đè lên cột."""
    fig = go.Figure()
    for suffix, label, color in (("_NoExog28", "28 biến nội sinh", colors[0]), ("_WithExog36", "36 biến có ngoại sinh", colors[1])):
        v = df[metric + suffix]
        fig.add_trace(go.Bar(name=label, x=df["Model"], y=v, marker_color=color, text=v.round(3), textposition="outside"))
    for value, label, dash in refs:
        fig.add_hline(y=value, line_dash=dash, line_color="#8B96A8")
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=label, line=dict(color="#8B96A8", dash=dash)))
    fig.update_layout(template=PLOT_TEMPLATE, barmode="group", title=title, height=340,
                      margin=dict(l=40, r=20, t=42, b=30), yaxis_range=[0, y_max], legend=LEGEND_BOTTOM)
    return fig


def render_forecast_log(symbol: str):
    with st.container(border=True):
        st.markdown("##### Nhật ký dự báo thật")
        st.caption("Mỗi dự báo được ghi lại trước khi biết kết quả và tự chấm khi đến hạn. Đây là thước đo đáng tin hơn kiểm chứng quá khứ.")
        log = fe.read_log()
        if log.empty:
            st.info("Chưa có dự báo nào được ghi.")
            return
        summ = fe.log_summary(log)
        if summ.empty:
            st.info("Các dự báo đã ghi chưa đến hạn. Kết quả đầu tiên sẽ có sau phiên giao dịch kế tiếp.")
        else:
            summ["Tỷ lệ đúng"] = summ["correct"] / summ["n"] * 100.0
            summ["Tầm"] = summ["horizon"].map({1: "1 phiên", 5: "5 phiên"})
            summ["Đúng"] = summ["correct"].astype(str) + "/" + summ["n"].astype(str)
            st.dataframe(
                summ[["Tầm", "model", "Đúng", "Tỷ lệ đúng"]].rename(columns={"model": "Mô hình"})
                .replace({"Mô hình": {"Baseline": "Đoán theo số đông"}}).style.format({"Tỷ lệ đúng": "{:.1f}%"}),
                width="stretch", hide_index=True)
            if summ["n"].max() < 50:
                st.caption("Tính trên mọi mã đã dự báo. Còn ít hơn 50 lần chấm cho mỗi mô hình nên chưa kết luận được gì.")
        mine = log[(log["symbol"] == symbol) & (log["model"] == "Ensemble")]
        if not mine.empty:
            view = pd.DataFrame({
                "Phiên gốc": mine["origin_date"], "Tầm": mine["horizon"].map({1: "1 phiên", 5: "5 phiên"}), "Bộ biến": mine["config"],
                "Khả năng tăng": (mine["prob_up"] * 100).map("{:.1f}%".format),
                "Dự báo": np.where(mine["pred_up"] == 1, "Tăng", "Không tăng"),
                "Thực tế": [("Tăng" if r > 0 else "Không tăng") + f" ({(np.exp(r) - 1) * 100:+.2f}%)" if pd.notna(r) else "Chưa đến hạn"
                            for r in mine["actual_ret"]],
            })
            st.markdown(f"**Dự báo trung bình của {symbol}**")
            st.dataframe(view.head(60), width="stretch", hide_index=True, height=min(38 + 35 * len(view), 285))
        st.download_button("Tải toàn bộ nhật ký (CSV)", log.to_csv(index=False).encode("utf-8-sig"), "nhat_ky_du_bao.csv", "text/csv")


def live_block(func):
    """Chạy một khối giao diện; trong giờ giao dịch khối này tự tải lại mà không làm mới cả trang."""
    st.fragment(run_every=refresh_sec)(func)()


# =============================================================================
# 5. CÁC TRANG
# =============================================================================
def page_stock():
    c_main, c_side = st.columns([3.1, 1])
    with c_main:
        live_block(render_chart_panel)
    with c_side:
        live_block(render_watchlist)
        render_forecast_panel()
    disclaimer()


def page_board():
    st.markdown("##### Bảng giá danh mục")
    live_block(render_board)
    st.markdown(f'<div class="muted">Bấm vào một dòng để mở biểu đồ. Giá: nghìn đồng. <span class="ceil">Trần</span> · <span class="up">Tăng</span> · '
                '<span class="ref">Tham chiếu</span> · <span class="dn">Giảm</span> · <span class="floor">Sàn</span></div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("##### Dự báo 5 phiên tới của 4 nhóm ngành")
        rows, need, risks = [], [], sector_risks(tuple(SECTOR_STOCKS))
        for sym, label in SECTOR_STOCKS.items():
            try:
                r = cached_forecast(sym, include_exog, allow_train=False)
            except fe.ForecastError as e:
                st.caption(str(e))
                continue
            rk = risks.get(sym)
            risk_cols = {"Giá": rk["latest_close"], "Hôm nay": (rk["hist_40"]["Close"].iloc[-1] / rk["hist_40"]["Close"].iloc[-2] - 1.0) * 100.0, "Rủi ro": rk["level"], "Khoảng giá 80%": band_text(rk)} if rk else {}
            if r is None or not r["sessions_to_retrain"]:
                need.append(sym)
            if r is None:
                rows.append({"Ngành": label, **risk_cols, "Trạng thái": "Chưa có mô hình"})
                continue
            f5 = forecast_table(r, include_svm).iloc[-1]
            c = r["hist_40"]["Close"]
            rows.append({"Ngành": label, "Giá": r["latest_close"], "Hôm nay": (c.iloc[-1] / c.iloc[-2] - 1.0) * 100.0,
                         "Dự báo": f"{f5['Thay đổi (%)']:+.2f}%", "Khả năng tăng": f"{r['prob']['Ensemble'][5]:.1%}", **risk_cols,
                         "Trạng thái": "Đến hạn train lại" if sym in need else f"Phiên {r['latest_date']:%d/%m}"})
        if rows:
            st.dataframe(
                pd.DataFrame(rows).reindex(columns=["Ngành", "Giá", "Hôm nay", "Dự báo", "Khả năng tăng", "Rủi ro", "Khoảng giá 80%", "Trạng thái"])
                .fillna({"Dự báo": "–", "Khả năng tăng": "–", "Rủi ro": "–", "Khoảng giá 80%": "–"})
                .style.format({"Giá": "{:,.2f}", "Hôm nay": "{:+.2f}%"}, na_rep="–"),
                width="stretch", hide_index=True)
        if need and st.button(f"Huấn luyện {len(need)} mã còn lại ({', '.join(need)})", help="Khoảng 30–60 giây mỗi mã, sau đó được lưu lại."):
            bar = st.progress(0.0)
            for i, sym in enumerate(need):
                bar.progress(i / len(need), text=f"Đang huấn luyện {sym} ({i + 1}/{len(need)})...")
                try:
                    fe.get_forecast(sym, include_exog=include_exog)
                except fe.ForecastError as e:
                    st.warning(str(e))
            cached_forecast.clear()
            st.rerun()

    with st.container(border=True):
        st.markdown("##### Biến vĩ mô mới nhất")
        df_mac = fetch_macro_snapshot()
        if not df_mac.empty:
            st.dataframe(df_mac.style.format({"Giá trị": "{:,.2f}", "Thay đổi (%)": "{:+.2f}%"}), width="stretch", hide_index=True)


def page_price():
    st.markdown('<div class="def-box">Mô hình dự báo <b>mức tăng giảm (%)</b> rồi quy ra giá. Kết quả luôn được so với mốc đơn giản nhất: '
                'đoán <b>giá không đổi</b>. Mô hình chỉ có ích khi sai số thấp hơn mốc này.</div>', unsafe_allow_html=True)
    res = forecast_or_explain(active_symbol, include_exog)
    if res is not None:
        model_status(res)
        fdf, bt, risk = forecast_table(res, include_svm), backtest_table(res, include_svm), risk_or_none(active_symbol)
        models = ["XGBoost", "LSTM"] + (["SVM"] if include_svm else []) + ["Ensemble"]
        with st.container(border=True):
            st.plotly_chart(render_cone_chart(res, fdf, risk, include_svm, height=455), width="stretch", config=PLOT_CFG, theme=None)
        with st.container(border=True):
            st.markdown(f"##### Giá dự báo từng phiên ({UNIT})")
            tbl = fdf[["Ngày"] + models + ["Thay đổi (%)"]].copy()
            for name in ("80", "95") if risk else ():
                tbl[f"Khoảng {name}%"] = ["{:,.2f} – {:,.2f}".format(*(res["latest_close"] * np.exp(risk["bands"][name][h]))) for h in fe.HORIZONS]
            st.dataframe(tbl.rename(columns={"Ensemble": "Trung bình"}).style.format(
                {**{m: "{:,.2f}" for m in ["Trung bình"] + models[:-1]}, "Thay đổi (%)": "{:+.2f}%"}), width="stretch", hide_index=True)

        with st.container(border=True):
            st.markdown("##### Kiểm chứng trên 60 phiên gần nhất")
            st.caption("Dùng mô hình riêng chỉ học dữ liệu trước giai đoạn kiểm chứng, nên không nhìn trước kết quả.")
            c1, c2 = st.columns(2)
            pivot = bt.pivot(index="Tầm dự báo", columns="Mô hình", values="MAPE (%)")[["Naive"] + models]
            with c1:
                st.markdown("**Sai số MAPE (%)**, xanh là thấp nhất")
                st.dataframe(pivot.rename(columns={"Naive": "Giá không đổi", "Ensemble": "Trung bình"}).style.format("{:.3f}").highlight_min(axis=1, color="#14523C"), width="stretch")
            with c2:
                fig_bt = go.Figure([go.Scatter(x=pivot.index, y=pivot[m], mode="lines+markers", name={"Naive": "Giá không đổi", "Ensemble": "Trung bình"}.get(m, m),
                                               line=dict(color=MODEL_COLORS[m], width=2.2, dash="dot" if m == "Naive" else "solid")) for m in pivot])
                fig_bt.update_layout(template=PLOT_TEMPLATE, title="Sai số tăng theo tầm dự báo", yaxis_title="MAPE (%)", height=300, margin=dict(l=40, r=20, t=42, b=30), legend=LEGEND_BOTTOM)
                st.plotly_chart(fig_bt, width="stretch", config=PLOT_CFG, theme=None)
            ev = res["evaluation"]
            fig_r = go.Figure(go.Scatter(x=ev["dates"], y=ev["t1"]["Actual"], mode="lines", name="Thực tế", line=dict(color=C["text"], width=2.2)))
            for m in ["Naive"] + models[:-1]:
                fig_r.add_trace(go.Scatter(x=ev["dates"], y=ev["t1"][m], mode="lines", name="Giá không đổi" if m == "Naive" else m,
                                           line=dict(color=MODEL_COLORS[m], width=1.6, dash="dot" if m == "Naive" else "solid")))
            fig_r.update_layout(template=PLOT_TEMPLATE, title="Dự báo phiên kế tiếp so với thực tế", hovermode="x unified", height=380, margin=dict(l=40, r=20, t=50, b=55), legend=LEGEND_BOTTOM)
            fig_r.update_xaxes(tickformat="%d/%m")
            st.plotly_chart(fig_r, width="stretch", config=PLOT_CFG, theme=None)
        disclaimer()

    with st.expander("Kết quả nghiên cứu trên 4 ngành (2017–2026)"):
        for path, title, cols in (
            (RESULTS_DIR / "sector_exog_ablation_mean.csv", "**28 biến nội sinh so với 36 biến có ngoại sinh**",
             {"Model": "Mô hình", "MAPE (%)_NoExog28": "MAPE 28 biến (%)", "MAPE (%)_WithExog36": "MAPE 36 biến (%)", "RMSE_NoExog28": "RMSE 28 biến", "RMSE_WithExog36": "RMSE 36 biến"}),
            (OPT_RES_DIR / "expA_before_vs_after_nb02.csv", "**Trước và sau tối ưu (36 biến)**",
             {"Model": "Mô hình", "NB02_WithExog_MAPE%": "MAPE trước (%)", "OPT_WithExog_MAPE%": "MAPE sau (%)", "NB02_WithExog_RMSE": "RMSE trước", "OPT_WithExog_RMSE": "RMSE sau"}),
        ):
            if path.exists():
                st.markdown(title)
                d = pd.read_csv(path)[list(cols)].rename(columns=cols).replace({"Mô hình": {"Baseline": "Giá không đổi"}})
                st.dataframe(d.style.format("{:.4f}", subset=list(cols.values())[1:], na_rep="–"), width="stretch", hide_index=True)


def page_trend():
    st.markdown('<div class="def-box">Mô hình trả lời câu hỏi: sau 1 hoặc 5 phiên, giá đóng cửa có <b>cao hơn</b> hôm nay không? '
                'Độ chính xác được so với cách <b>đoán theo số đông</b> (luôn chọn hướng hay gặp nhất trong quá khứ).</div>', unsafe_allow_html=True)
    h = {"5 phiên (1 tuần)": 5, "1 phiên": 1}[st.segmented_control("Tầm dự báo", ["5 phiên (1 tuần)", "1 phiên"], default="5 phiên (1 tuần)", required=True, label_visibility="collapsed")]
    res = forecast_or_explain(active_symbol, include_exog)
    if res is not None:
        model_status(res)
        sig_models = ["XGBoost", "LSTM"] + (["SVM"] if include_svm else [])
        for col, m in zip(st.columns(len(sig_models)), sig_models):
            p, thr = res["prob"][m][h], res["thr"][h][m]
            up = p >= thr
            level, rel_text, acc, base_acc = reliability_of(res, m, h)
            css = "signal-na" if level != "ok" else ("signal-up" if up else "signal-dn")
            with col, st.container(border=True):
                st.markdown(f'<div class="signal {css}">{m}: {"▲ nghiêng tăng" if up else "▼ nghiêng không tăng"}<br><small>{rel_text}</small></div>', unsafe_allow_html=True)
                color = C["muted"] if level != "ok" else ("#16C784" if up else "#FF5B6E")
                st.plotly_chart(render_gauge(p * 100, f"{'Điểm SVM' if m == 'SVM' else 'Khả năng tăng'} · ngưỡng {thr:.0%}", thr * 100, color), width="stretch", config=PLOT_CFG, theme=None)
                st.caption(f"60 phiên kiểm chứng: đúng {acc:.0%}, đoán theo số đông đúng {base_acc:.0%}.")
        disclaimer()

        render_forecast_log(res["symbol"])

        c_m, c_fi = st.columns([1.05, 1.35])
        with c_m, st.container(border=True):
            st.markdown("##### Kiểm chứng 60 phiên gần nhất")
            ev = res["evaluation"]["cls"]
            ev = ev[(ev["h"] == h) & (ev["Mô hình"].isin(["Baseline", "Ensemble"] + sig_models))].drop(columns="h")
            st.dataframe(ev.replace({"Mô hình": {"Baseline": "Đoán theo số đông", "Ensemble": "Trung bình"}}).rename(columns={"Accuracy": "Độ chính xác", "F1-score": "F1", "F1-Up": "F1 lớp tăng"})
                         .style.format({"Độ chính xác": "{:.1%}", "F1": "{:.3f}", "F1 lớp tăng": "{:.3f}"}), width="stretch", hide_index=True)
            if h == 5:
                st.caption("Các dự báo 5 phiên chồng lấn nhau, nên 60 phiên chỉ tương đương khoảng 12 lần thử độc lập.")
        with c_fi, st.container(border=True):
            st.markdown("##### 12 biến XGBoost dùng nhiều nhất")
            imp = pd.Series(res["importance"][h]).nlargest(12)
            fig_fi = go.Figure()
            for name, color, exog in (("Nội sinh", "#4C8DFF", False), ("Ngoại sinh", "#EA580C", True)):
                part = imp[[(k in fe.EXOG_COLS) == exog for k in imp.index]]
                if len(part):
                    fig_fi.add_trace(go.Bar(x=part.values, y=part.index, orientation="h", name=name, marker_color=color))
            fig_fi.update_layout(template=PLOT_TEMPLATE, height=340, margin=dict(l=10, r=20, t=10, b=25), legend=LEGEND_BOTTOM, showlegend=True)
            fig_fi.update_yaxes(automargin=True, categoryorder="array", categoryarray=imp.index[::-1].tolist())
            st.plotly_chart(fig_fi, width="stretch", config=PLOT_CFG, theme=None)

    with st.expander("Kết quả nghiên cứu trên 4 ngành (2017–2026)"):
        for path, title, cols in (
            (RESULTS_DIR / "sector_exog_ablation_by_sector.csv", "**Theo từng ngành, 28 so với 36 biến**",
             {"Sector": "Ngành", "Model": "Mô hình", "Accuracy_NoExog28": "Chính xác 28 biến", "Accuracy_WithExog36": "Chính xác 36 biến", "F1-score_NoExog28": "F1 28 biến", "F1-score_WithExog36": "F1 36 biến"}),
            (OPT_RES_DIR / "expB_tech4_classification_summary.csv", "**Dự báo 1 phiên so với 5 phiên**",
             {"Scenario": "Kịch bản", "Model": "Mô hình", "Coverage (%)": "Độ phủ (%)", "Accuracy": "Chính xác", "F1-score": "F1"}),
        ):
            if path.exists():
                st.markdown(title)
                d = pd.read_csv(path)[list(cols)].rename(columns=cols).replace({"Mô hình": {"Baseline": "Đoán theo số đông"}})
                nums = d.select_dtypes("number").columns
                st.dataframe(d.style.format({c: "{:.1f}" if "phủ" in c else "{:.4f}" for c in nums}), width="stretch", hide_index=True, height=285)


def page_risk():
    st.markdown('<div class="def-box">Trang này <b>không đoán giá tăng hay giảm</b>. Nó ước lượng giá có thể dao động <b>mạnh đến đâu</b> trong 5 phiên tới, '
                'dựa trên mức biến động 1, 5 và 22 phiên gần nhất.</div>', unsafe_allow_html=True)
    risk = None
    try:
        with st.spinner(f"Đang tính rủi ro {active_symbol}..."):
            risk = cached_risk(active_symbol)
    except fe.ForecastError as e:
        st.warning(str(e))
    if risk is not None:
        p0, (lo5, hi5) = risk["latest_close"], risk["bands"]["80"][5]
        if risk["live"]:
            badge = '<span class="live-badge badge-live">Dữ liệu live</span>'
        else:
            badge = '<span class="live-badge badge-cache">Dữ liệu dự phòng, có thể đã cũ</span>'
        st.markdown(f'**{risk["symbol"]}** · tính từ phiên đã đóng cửa **{risk["latest_date"]:%d/%m/%Y}** · giá {p0:,.2f} {UNIT} · {badge}', unsafe_allow_html=True)

        k = st.columns(4)
        kpi(k[0], "Mức rủi ro 5 phiên tới", risk["level"], f"Cao hơn {risk['pct']:.0%} số phiên trong 2 năm qua", RISK_TONE[risk["level"]])
        kpi(k[1], "Dao động dự kiến mỗi phiên", f"±{risk['vol']:.1%}", f"Mức thường thấy 2 năm qua: ±{risk['usual_vol']:.1%}")
        kpi(k[2], "Khoảng giá 80% sau 5 phiên", band_text(risk), f"Từ {np.exp(lo5) - 1:+.1%} đến {np.exp(hi5) - 1:+.1%}")
        kpi(k[3], f"Khả năng giảm hơn {fe.RISK_DROP:.0%} sau 5 phiên", "< 1%" if risk["p_drop"] < 0.01 else f"{risk['p_drop']:.0%}",
            f"Tức là dưới {p0 * (1 - fe.RISK_DROP):,.2f}")

        chk = fe.risk_check(risk)
        if chk is None:
            st.warning("Mã này chưa đủ lịch sử để kiểm chứng, nên chỉ tham khảo.")
        else:
            msg = (f"**Mức tin cậy.** Trong {chk['n']} phiên kiểm chứng gần nhất, giá sau 5 phiên nằm trong khoảng 80% ở {chk['cover']:.0%} số lần. "
                   f"Sai số dự báo mức dao động là {chk['err']:.2%}, còn luôn đoán bằng mức trung bình thì sai {chk['base']:.2%}. ")
            if chk["ok"]:
                st.info(msg + "Khoảng 80% nghĩa là cứ 10 lần vẫn có khoảng 2 lần giá ra ngoài.")
            else:
                st.warning(msg + "Mô hình chưa hoạt động tốt với mã này, chỉ nên tham khảo.")

        c1, c2 = st.columns(2)
        with c1, st.container(border=True):
            fig, _ = cone_figure(risk, risk, f"Khoảng giá có thể xảy ra · {risk['symbol']}", 380)
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG, theme=None)
        with c2, st.container(border=True):
            if risk["history"] is not None:
                e = risk["history"]
                fig_v = go.Figure([
                    go.Scatter(x=e["Date"], y=e["rv"] * 100, mode="lines", name="Thực tế", line=dict(color="#8B96A8", width=1.6)),
                    go.Scatter(x=e["Date"], y=e["vol"] * 100, mode="lines", name="Dự báo trước 5 phiên", line=dict(color="#4C8DFF", width=2.4))])
                fig_v.update_layout(template=PLOT_TEMPLATE, title=dict(text="Mức dao động mỗi phiên: dự báo và thực tế", x=0), yaxis_title="%", hovermode="x unified",
                                    height=380, margin=dict(l=45, r=20, t=50, b=68), legend=LEGEND_BOTTOM, yaxis_rangemode="tozero")
                fig_v.update_xaxes(tickformat="%m/%Y")
                fig_v.update_traces(hovertemplate="%{y:.2f}%")
                st.plotly_chart(fig_v, width="stretch", config=PLOT_CFG, theme=None)

        with st.container(border=True):
            st.markdown(f"##### Khoảng giá từng phiên ({UNIT})")
            st.dataframe(pd.DataFrame([
                {"Ngày": f"{VN_WEEKDAYS[d.day_of_week]} {d:%d/%m}",
                 **{f"Khoảng {n}%": "{:,.2f} – {:,.2f}".format(*(p0 * np.exp(risk["bands"][n][h]))) for n in ("80", "95")}}
                for h, d in zip(fe.HORIZONS, risk["future_dates"])]), width="stretch", hide_index=True)
        disclaimer()

        with st.container(border=True):
            st.markdown("##### Nhật ký dự báo rủi ro")
            log = fe.read_risk_log()
            done = log.dropna(subset=["actual_ret"])
            if done.empty:
                st.info("Các dự báo đã ghi chưa đến hạn. Kết quả đầu tiên có sau 5 phiên giao dịch.")
            else:
                hit = int(done["actual_ret"].between(done["lo80"], done["hi80"]).sum())
                st.markdown(f"Tính trên mọi mã: giá nằm trong khoảng 80% ở **{hit}/{len(done)}** lần ({hit / len(done):.0%}, kỳ vọng khoảng 80%).")
                if len(done) < 50:
                    st.caption("Còn ít hơn 50 lần chấm nên chưa kết luận được gì.")
            mine = log[log["symbol"] == risk["symbol"]]
            if not mine.empty:
                pct = lambda s: (np.exp(s) - 1) * 100
                inside = mine["actual_ret"].between(mine["lo80"], mine["hi80"])
                st.dataframe(pd.DataFrame({
                    "Phiên gốc": mine["origin_date"], "Mức rủi ro": mine["level"],
                    "Khoảng 80%": [f"{a:+.1f}% đến {b:+.1f}%" for a, b in zip(pct(mine["lo80"]), pct(mine["hi80"]))],
                    "Thực tế sau 5 phiên": [f"{pct(r):+.2f}% ({'trong' if ok else 'ngoài'} khoảng)" if pd.notna(r) else "Chưa đến hạn"
                                            for r, ok in zip(mine["actual_ret"], inside)],
                }).head(60), width="stretch", hide_index=True)
            if not log.empty:
                st.download_button("Tải nhật ký rủi ro (CSV)", log.to_csv(index=False).encode("utf-8-sig"), "nhat_ky_rui_ro.csv", "text/csv")


def page_research():
    from statsmodels.tsa.stattools import adfuller

    abl_p = RESULTS_DIR / "sector_exog_ablation_mean.csv"
    if abl_p.exists():
        with st.container(border=True):
            st.markdown("##### 1. Kết quả mô hình: train 2 năm, kiểm thử 1 năm (2017–2026)")
            df_ab = pd.read_csv(abl_p)
            b_row = df_ab[df_ab["Model"] == "Baseline"].iloc[0]
            m_df = df_ab[~df_ab["Model"].isin(["Baseline"] if include_svm else ["Baseline", "SVM"])]
            c1, c2 = st.columns(2)
            naive = float(b_row["MAPE (%)_NoExog28"])
            c1.plotly_chart(ablation_bars(m_df, "MAPE (%)", "Sai số giá MAPE (%), thấp hơn là tốt", ("#7C8AA5", "#4C8DFF"),
                                          [(naive, f"Giá không đổi ({naive:.3f}%)", "dash")], 2.3), width="stretch", config=PLOT_CFG, theme=None)
            c2.plotly_chart(ablation_bars(m_df, "F1-score", "F1 xu hướng, cao hơn là tốt", ("#7C8AA5", "#F59E0B"),
                                          [(0.5, "Đoán ngẫu nhiên (~0.50)", "dot")], 0.68), width="stretch", config=PLOT_CFG, theme=None)

    st.markdown(f"##### 2. Tính dừng và đuôi dày · {active_symbol}")
    eda_path = DATA_CLEAN_DIR / f"{active_symbol}.csv"
    if not eda_path.exists():
        have = ", ".join(sorted(p.stem for p in DATA_CLEAN_DIR.glob("*.csv")))
        st.info(f"Phần này dùng dữ liệu nghiên cứu đã lưu, chưa có mã {active_symbol}. Các mã đã có: {have}.")
    else:
        df_e = pd.read_csv(eda_path, parse_dates=["Date"]).sort_values("Date")
        ret = np.log(df_e["Close"] / df_e["Close"].shift(1)).dropna() * 100.0
        mu, sd, kurt = float(ret.mean()), float(ret.std()), float(ret.kurtosis())
        extreme = float((ret.abs() > 2.5 * sd).mean() * 100.0)
        k = st.columns(4)
        for col, label, series in ((k[0], "ADF p-value, giá gốc", df_e["Close"]), (k[1], "ADF p-value, log-return", ret)):
            p = float(adfuller(series, autolag="AIC")[1])
            kpi(col, label, "< 0.001" if p < 0.001 else f"{p:.3f}", "Chuỗi dừng" if p < 0.05 else "Chuỗi không dừng")
        kpi(k[2], "Độ nhọn vượt chuẩn", f"{kurt:.2f}", "Đuôi dày hơn phân phối chuẩn" if kurt > 0 else "Không có đuôi dày")
        kpi(k[3], "Phiên biến động vượt 2.5σ", f"{extreme:.2f}%", "Phân phối chuẩn: 1.24%")
        grid = np.linspace(ret.min(), ret.max(), 300)
        with st.container(border=True):
            fig = go.Figure(go.Histogram(x=ret, nbinsx=70, histnorm="probability density", name=f"Thực tế {active_symbol}", marker_color="#4C8DFF", opacity=0.65))
            fig.add_trace(go.Scatter(x=grid, y=np.exp(-0.5 * ((grid - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)), mode="lines", name="Phân phối chuẩn", line=dict(color="#F59E0B", width=2.5, dash="dash")))
            for x0, x1, color in ((ret.min(), -2.5 * sd, "#FF5B6E"), (2.5 * sd, ret.max(), "#16C784")):
                fig.add_vrect(x0=x0, x1=x1, fillcolor=color, opacity=0.10, line_width=0)
            fig.update_layout(template=PLOT_TEMPLATE, title=f"Phân phối log-return ngày của {active_symbol} (%)", yaxis_title="Mật độ", height=385, margin=dict(l=40, r=20, t=45, b=55), legend=LEGEND_BOTTOM)
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG, theme=None)

    with st.container(border=True):
        st.markdown("##### 3. Biến đầu vào: 28 nội sinh + 8 ngoại sinh")
        st.table(pd.DataFrame([
            ("Nội sinh", "Động lượng (6)", "MACD_norm, MACD_sig_norm, MACD_hist_norm, RSI_14, stoch_k, stoch_d", "MACD chia cho giá"),
            ("Nội sinh", "Trung bình trượt (12)", "Giá/SMA_w − 1 và Giá/EMA_w − 1, w = 7, 9, 10, 15, 30, 90", "Tỷ lệ không đơn vị"),
            ("Nội sinh", "Log-return (6)", "ret_lag_0 đến ret_lag_5", "Chuỗi dừng"),
            ("Nội sinh", "Biên độ và thanh khoản (4)", "hl_range, oc_change, vol_ratio, obv_ratio", "Tỷ lệ theo giá và khối lượng 20 phiên"),
            ("Ngoại sinh", "VN-Index (4)", "vni_ret_0, vni_ret_5, vni_rsi_14, vni_sma15_ratio", "Dùng cùng ngày"),
            ("Ngoại sinh", "Tỷ giá, vàng, dầu, S&P 500 (4)", "usdvnd_ret, gold_ret, oil_ret, sp500_ret", "Lùi 1 ngày vì chốt sau giờ Việt Nam"),
        ], columns=["Nguồn", "Nhóm", "Biến", "Xử lý trong app"]).set_index("Nguồn"))

    paper_p = RESULTS_DIR / "paper_benchmark_comparison.csv"
    if paper_p.exists():
        with st.container(border=True):
            st.markdown("##### 4. Đối chiếu bài báo (Truong Dinh Tu & Bhagawan Nath, 2025)")
            d = pd.read_csv(paper_p).set_index("Model").rename(index={"Baseline": "Mốc đơn giản"})
            for col, (metric, pub) in zip(st.columns(3), {"MAPE (%)": "Published_MAPE (%)", "Accuracy": "Published_Accuracy", "F1-score": "Published_F1"}.items()):
                t = d[[pub, f"Ref7_Rolling_{metric}", f"New4_WithExog36_{metric}"]].copy()
                t.columns = ["Bài báo", "7 chuỗi cũ", "4 ngành mới"]
                t.index.name = "Mô hình"
                col.markdown(f"**{metric}**")
                col.table(t.style.format("{:.3f}", na_rep="–"))
            st.caption("Không so trực tiếp được MAPE với bài báo: đoán “giá không đổi” cho 1 phiên cũng chỉ sai khoảng 1.3–1.4%.")


# =============================================================================
# 6. ĐIỀU HƯỚNG, THANH CÔNG CỤ VÀ CHẠY TRANG
# =============================================================================
PG = {
    "stock": st.Page(page_stock, title="Cổ phiếu", icon=":material/candlestick_chart:", url_path="co-phieu", default=True),
    "board": st.Page(page_board, title="Bảng giá", icon=":material/table_rows:", url_path="bang-gia"),
    "price": st.Page(page_price, title="Dự báo giá", icon=":material/trending_up:", url_path="du-bao-gia"),
    "trend": st.Page(page_trend, title="Xu hướng", icon=":material/swap_vert:", url_path="xu-huong"),
    "risk": st.Page(page_risk, title="Rủi ro", icon=":material/shield:", url_path="rui-ro"),
    "research": st.Page(page_research, title="Nghiên cứu", icon=":material/science:", url_path="nghien-cuu"),
}
st.logo(LOGO, size="large")
current = st.navigation(list(PG.values()), position="top")

st.session_state.setdefault("watch", load_watch())
st.session_state.setdefault("sym", "VNM")
st.session_state.setdefault("last_sym", st.session_state["sym"])

market_open = market_status()[2] == "open"
refresh_sec = REFRESH_SEC if market_open and st.session_state.get("auto_refresh", True) else None
live_block(render_index_strip)

with st.container(horizontal=True, vertical_alignment="center", key="toolbar"):
    st.selectbox("Tìm mã", list(dict.fromkeys([*st.session_state["watch"], *HOSE_NAMES, *INDEXES, st.session_state["sym"]])), key="sym", on_change=on_search,
                 format_func=lambda s: f"{s} · {NAMES[s]}" if s in NAMES else s, accept_new_options=True, placeholder="Tìm mã, VD: FPT",
                 label_visibility="collapsed", icon=":material/search:", width=300)
    active_symbol = st.session_state["sym"]
    watching = active_symbol in st.session_state["watch"]
    st.button("Đang theo dõi" if watching else "Theo dõi", icon=":material/star:" if watching else ":material/star_border:", on_click=toggle_watch, args=(active_symbol,), key="watch_on" if watching else "watch_off",
              disabled=not watching and len(st.session_state["watch"]) >= MAX_WATCH, help="Bấm để bỏ khỏi danh mục" if watching else f"Thêm vào danh mục (tối đa {MAX_WATCH} mã)")
    with st.popover("Mô hình", icon=":material/tune:"):
        include_exog = st.radio("Tập đặc trưng", ["36 biến (có ngoại sinh)", "28 biến (chỉ nội sinh)"], key="exog_mode").startswith("36")
        include_svm = st.checkbox("Thêm SVM vào dự báo trung bình", key="include_svm")
    if st.button("Làm mới", icon=":material/refresh:", help="Tải lại giá và dự báo. Không train lại mô hình."):
        fe.clear_price_cache()
        st.cache_data.clear()
        st.rerun()
    st.toggle(f"Tự cập nhật {REFRESH_SEC} giây", value=True, key="auto_refresh", help="Chỉ chạy trong giờ giao dịch.")

UNIT = "điểm" if active_symbol in fe.INDEX_SYMBOLS else "nghìn đồng"
if current in (PG["price"], PG["trend"], PG["risk"]):
    live_block(render_quote)
current.run()
