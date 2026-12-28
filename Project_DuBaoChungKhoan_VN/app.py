import streamlit as st

# =============================================================================
# 1. CẤU HÌNH TRANG & GIAO DIỆN
# =============================================================================
st.set_page_config(
    page_title="Dashboard Real-time & Dự báo 1 Tuần Chứng khoán VN",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Nạp PyTorch, XGBoost... lần đầu mất vài chục giây: báo cho người dùng trước khi import thay vì để trang trắng.
with st.spinner("Đang khởi động ứng dụng, lần đầu có thể mất 1–2 phút..."):
    import datetime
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

SECTOR_STOCKS = fe.SECTOR_STOCKS
ALL_PRESET = {
    **SECTOR_STOCKS,
    "VNINDEX": "Chỉ số VN-Index (HOSE)",
    "SSI": "Chứng khoán SSI",
    "VCB": "Vietcombank (VCB)",
    "STB": "Sacombank (STB)",
    "VRE": "Vincom Retail (VRE)",
}
VN_WEEKDAYS = {0: "T2", 1: "T3", 2: "T4", 3: "T5", 4: "T6", 5: "T7", 6: "CN"}
MODEL_COLORS = {"Naive": "#94A3B8", "XGBoost": "#F59E0B", "LSTM": "#10B981", "Ensemble": "#1E40AF", "SVM": "#EF4444"}
PLOT_CFG = {"displayModeBar": False, "responsive": True}
LEGEND_BOTTOM = dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5, font=dict(size=11))

st.markdown(
    """
<style>
    #MainMenu, footer { visibility: hidden; }
    .block-container { padding-top: 3rem; max-width: 1320px; }
    .hero-banner { border-bottom: 1px solid #E3E8EF; padding-bottom: .8rem; margin-bottom: 1.2rem; }
    .hero-title { font-size: 1.5rem; font-weight: 700; color: #14213D; }
    .hero-sub { font-size: .85rem; color: #5B6678; margin-top: .25rem; }
    .ticker-strip { display: flex; flex-wrap: wrap; margin-bottom: 1.2rem; border: 1px solid #E3E8EF; border-radius: 10px; background: #FFF; }
    .ticker-chip { flex: 1 1 140px; padding: .65rem 1rem; }
    .chip-sym, .kpi-label { font-size: .78rem; color: #5B6678; }
    .chip-price, .kpi-val { font-size: 1.3rem; font-weight: 700; color: #14213D; font-variant-numeric: tabular-nums; }
    .tone-up { color: #087F5B; font-size: .8rem; }
    .tone-dn { color: #C92A2A; font-size: .8rem; }
    .tone-fl { color: #5B6678; font-size: .8rem; }
    .kpi-card { background: #FFF; border: 1px solid #E3E8EF; border-radius: 10px; padding: .8rem 1rem; min-height: 118px; margin-bottom: .75rem; }
    .def-box { background: #F1F4F8; border-radius: 8px; padding: .8rem 1rem; margin-bottom: 1rem; color: #14213D; font-size: .9rem; }
    .signal { padding: .8rem; border-radius: 8px; font-weight: 700; text-align: center; }
    .signal small { font-weight: 400; }
    .signal-up { background: #E6F6EF; color: #065F46; }
    .signal-dn { background: #FDECEC; color: #991B1B; }
    .signal-na { background: #EEF1F5; color: #475569; }
    .live-badge { display: inline-block; white-space: nowrap; padding: .15rem .6rem; border-radius: 999px; font-size: .75rem; }
    .badge-live { background: #E6F6EF; color: #065F46; }
    .badge-cache { background: #FFF4DB; color: #92400E; }
    [data-testid="stMetricValue"] { font-size: 1.35rem; font-weight: 700; }
</style>
""",
    unsafe_allow_html=True,
)


# =============================================================================
# 2. DỮ LIỆU HIỂN THỊ (GIÁ REAL-TIME & VĨ MÔ)
# =============================================================================
def get_vn_market_status():
    now = fe.vn_now()
    t = now.time()
    if now.weekday() >= 5:
        status = "Cuối tuần (đóng cửa)"
    elif datetime.time(9, 0) <= t <= datetime.time(11, 30):
        status = "🟢 Phiên sáng"
    elif datetime.time(11, 30) < t < datetime.time(13, 0):
        status = "🟡 Nghỉ trưa"
    elif datetime.time(13, 0) <= t <= datetime.time(14, 45):
        status = "🟢 Phiên chiều / ATC"
    else:
        status = "⚪ Ngoài giờ giao dịch"
    return now.strftime("%H:%M · %d/%m/%Y"), status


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
    return _fetch_bars(symbol, resolution, lookback_days)


@st.cache_data(ttl=45, show_spinner=False)
def fetch_ticker_snapshot(symbols: tuple):
    def _one(sym):
        df, _ = _fetch_bars(sym, "1D", 20)
        if len(df) < 2:
            return None
        last_c, prev_c = float(df["Close"].iloc[-1]), float(df["Close"].iloc[-2])
        return {"Symbol": sym, "Close": last_c, "Change": last_c - prev_c, "Pct": (last_c / prev_c - 1.0) * 100.0,
                "Volume": float(df["Volume"].iloc[-1]), "Date": df["Datetime"].iloc[-1].strftime("%d/%m")}

    with ThreadPoolExecutor(max_workers=len(symbols)) as ex:
        return [r for r in ex.map(_one, symbols) if r is not None]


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


# =============================================================================
# 3. DỰ BÁO (đọc mô hình đã lưu; chỉ train khi chưa có hoặc đủ 5 phiên)
# =============================================================================
@st.cache_data(ttl=300, show_spinner=False)
def cached_forecast(symbol: str, include_exog: bool, allow_train: bool = True):
    return fe.get_forecast(symbol, include_exog=include_exog, allow_train=allow_train)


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
    st.caption("⚠️ Chỉ phục vụ nghiên cứu, không phải khuyến nghị đầu tư. Ngày dự báo là dự kiến, chưa trừ nghỉ Tết và nghỉ bù.")


def model_status(res: dict):
    n = res["sessions_to_retrain"]
    nxt = f"train lại sau {n} phiên nữa" if n else "đã đến hạn train lại"
    if res["fallback"]:
        badge = '<span class="live-badge badge-cache">🟡 Dữ liệu dự phòng</span>'
    else:
        badge = '<span class="live-badge badge-live">🟢 Dữ liệu live</span>'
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
        for name, color in (("95", "rgba(30, 64, 175, 0.08)"), ("80", "rgba(16, 185, 129, 0.16)")):
            lo, hi = zip(*[(1.0, 1.0)] + [tuple(np.exp(risk["bands"][name][h])) for h in fe.HORIZONS])
            fig.add_trace(go.Scatter(x=anchor_x + anchor_x[::-1], y=[last_c * v for v in hi + lo[::-1]], fill="toself", fillcolor=color,
                                     line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip", name=f"Khoảng {name}%"))
    fig.add_trace(go.Scatter(x=hist_x, y=hist["Close"], mode="lines", name="Giá lịch sử", line=dict(color="#334155", width=2.1)))
    fig.add_vline(x=hist_x[-1], line_dash="dash", line_color="#64748B", line_width=1.3)
    fig.update_layout(template="plotly_white", title=dict(text=title, x=0), yaxis_title="Giá đóng cửa", hovermode="x unified", height=height,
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
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
               "steps": [{"range": [0, thr], "color": "#FEE2E2"}, {"range": [thr, 100], "color": "#DCFCE7"}],
               "threshold": {"line": {"color": "#0F172A", "width": 2.5}, "value": thr}}))
    fig.update_layout(height=height, margin=dict(l=36, r=36, t=58, b=8))
    return fig


def render_ticker_strip(snaps: list):
    chips = "".join(
        f'<div class="ticker-chip"><div class="chip-sym">{s["Symbol"]} · {s["Date"]}</div>'
        f'<div class="chip-price">{s["Close"]:,.2f}</div>'
        f'<div class="{tone(s["Change"])}">{"▲" if s["Change"] > 0 else ("▼" if s["Change"] < 0 else "■")} '
        f'{s["Change"]:+.2f} ({s["Pct"]:+.2f}%)</div></div>' for s in snaps)
    if chips:
        st.markdown(f'<div class="ticker-strip">{chips}</div>', unsafe_allow_html=True)


def ablation_bars(df: pd.DataFrame, metric: str, title: str, colors: tuple, refs: list, y_max: float):
    """Cột 28 và 36 biến; các mốc tham chiếu nằm trong chú giải để không đè lên cột."""
    fig = go.Figure()
    for suffix, label, color in (("_NoExog28", "28 biến nội sinh", colors[0]), ("_WithExog36", "36 biến có ngoại sinh", colors[1])):
        v = df[metric + suffix]
        fig.add_trace(go.Bar(name=label, x=df["Model"], y=v, marker_color=color, text=v.round(3), textposition="outside"))
    for value, label, dash in refs:
        fig.add_hline(y=value, line_dash=dash, line_color="#475569")
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=label, line=dict(color="#475569", dash=dash)))
    fig.update_layout(template="plotly_white", barmode="group", title=title, height=340,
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


# =============================================================================
# 5. THANH BÊN
# =============================================================================
PAGES = ["🏠 Tổng quan", "📺 Biểu đồ", "📈 Dự báo giá", "🧭 Xu hướng", "🛡️ Rủi ro", "📊 Phân tích"]
# Giữ lựa chọn mô hình khi chuyển sang trang không hiển thị các ô này.
for _k in ("exog_mode", "include_svm"):
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]

with st.sidebar:
    page = st.radio("Trang", PAGES, label_visibility="collapsed")
    st.divider()
    preset_choice = st.selectbox("Mã cổ phiếu / chỉ số", options=list(ALL_PRESET), format_func=ALL_PRESET.get)
    custom_sym = st.text_input("Hoặc nhập mã khác", placeholder="VD: FPT, MWG, ACB",
                               help="Khi có nội dung, ô này được ưu tiên hơn danh sách phía trên.")
    custom_sym = "".join(ch for ch in custom_sym.upper() if ch.isascii() and ch.isalnum())
    active_symbol = custom_sym or preset_choice

    if page in (PAGES[0], PAGES[2], PAGES[3]):
        st.divider()
        st.markdown("#### Cấu hình mô hình")
        st.radio("Tập đặc trưng", ["36 biến (có ngoại sinh)", "28 biến (chỉ nội sinh)"], key="exog_mode")
        st.checkbox("Thêm SVM vào dự báo trung bình", key="include_svm")
    include_exog = st.session_state.get("exog_mode", "36").startswith("36")
    include_svm = st.session_state.get("include_svm", False)

    if page == PAGES[1]:
        st.divider()
        st.markdown("#### Biểu đồ")
        res_map = {"1 phút": ("1", 5), "5 phút": ("5", 10), "15 phút": ("15", 25), "30 phút": ("30", 45),
                   "1 giờ": ("1H", 90), "1 ngày": ("1D", 365), "1 tuần": ("1W", 900)}
        res_label = st.selectbox("Khung nến", list(res_map), index=2)
        res_code, lookback_days = res_map[res_label]
        refresh_map = {"Thủ công": None, "Mỗi 15 giây": 15, "Mỗi 30 giây": 30, "Mỗi 60 giây": 60}
        refresh_sec = refresh_map[st.selectbox("Tự động cập nhật", list(refresh_map))]
        overlays = st.multiselect("Chỉ báo phủ", ["EMA 7", "SMA 20", "SMA 60", "Bollinger Bands"], default=["EMA 7", "SMA 20"])
        sub_ind = st.radio("Chỉ báo phụ", ["RSI (14)", "MACD (12,26,9)"], horizontal=True)

    st.divider()
    if st.button("🔄 Làm mới dữ liệu", width="stretch", help="Tải lại giá và dự báo. Không train lại mô hình."):
        fe.clear_price_cache()
        st.cache_data.clear()
        st.rerun()

vn_time_str, vn_status_str = get_vn_market_status()
st.markdown(
    f"""
<div class="hero-banner">
    <div class="hero-title">📈 Dashboard Real-time &amp; Dự báo 1 Tuần Chứng khoán Việt Nam</div>
    <div class="hero-sub">{vn_time_str} &nbsp;·&nbsp; {vn_status_str}</div>
</div>
""",
    unsafe_allow_html=True,
)
UNIT = "điểm" if active_symbol in fe.INDEX_SYMBOLS else "nghìn đồng"
TAPE = ("VNINDEX", *SECTOR_STOCKS)


# -----------------------------------------------------------------------------
# TRANG 1: TỔNG QUAN
# -----------------------------------------------------------------------------
if page == PAGES[0]:
    render_ticker_strip(fetch_ticker_snapshot(TAPE))
    res = forecast_or_explain(active_symbol, include_exog)
    if res is not None:
        model_status(res)
        fdf = forecast_table(res, include_svm)
        t5, p_now = fdf.iloc[-1], res["latest_close"]
        p_up = res["prob"]["Ensemble"][5] * 100.0
        level, rel_text, acc, base_acc = reliability_of(res, "Ensemble", 5)

        risk = risk_or_none(active_symbol)

        k = st.columns(5)
        kpi(k[0], f"Giá đóng cửa ({UNIT})", f"{p_now:,.2f}", f"Phiên {res['latest_date']:%d/%m/%Y}")
        kpi(k[1], "Giá dự báo sau 5 phiên", f"{t5['Ensemble']:,.2f} ({t5['Thay đổi (%)']:+.1f}%)", f"XGBoost {t5['XGBoost']:,.2f} · LSTM {t5['LSTM']:,.2f}")
        kpi(k[2], "Xu hướng 5 phiên", "Nghiêng tăng" if p_up >= 50 else "Nghiêng không tăng",
            f"Khả năng tăng {p_up:.1f}%" + ("" if level == "ok" else ", chưa đủ tin cậy"))
        if risk is not None:
            kpi(k[3], "Rủi ro 5 phiên", risk["level"], f"Dao động khoảng ±{risk['vol']:.1%} mỗi phiên", RISK_TONE[risk["level"]])
            kpi(k[4], "Khoảng giá 80% sau 5 phiên", band_text(risk), "Từ {:+.1%} đến {:+.1%}".format(*(np.exp(risk["bands"]["80"][5]) - 1)))

        bt = backtest_table(res, include_svm)
        mape = bt[bt["Tầm dự báo"] == "t+5"].set_index("Mô hình")["MAPE (%)"]
        gain = mape["Naive"] - mape["Ensemble"]
        msg = (f"**Mức tin cậy.** Trên 60 phiên kiểm chứng (dự báo sau 5 phiên), giá dự báo sai trung bình {mape['Ensemble']:.2f}%, còn đoán "
               f"“giá không đổi” sai {mape['Naive']:.2f}%. Dự báo xu hướng đúng {acc:.0%}, đoán theo số đông đúng {base_acc:.0%}. ")
        if gain <= 0 or level == "bad":
            st.warning(msg + "Mô hình chưa tốt hơn cách đoán đơn giản, không nên dựa vào các con số dự báo.")
        else:
            st.info(msg + "Mức chênh này nhỏ và chỉ đo trên một giai đoạn ngắn, chưa bảo đảm cho tương lai.")

        c_chart, c_side = st.columns([1.85, 1.0])
        with c_chart, st.container(border=True):
            st.plotly_chart(render_cone_chart(res, fdf, risk, include_svm, height=470), width="stretch", config=PLOT_CFG)
        with c_side, st.container(border=True):
            sub = f"XGBoost {res['prob']['XGBoost'][5]:.1%} · LSTM {res['prob']['LSTM'][5]:.1%}"
            st.plotly_chart(render_gauge(p_up, f"Khả năng tăng sau 5 phiên<br><sub>{sub}</sub>", 50, "#64748B" if level != "ok" else ("#10B981" if p_up >= 50 else "#EF4444"), 220),
                            width="stretch", config=PLOT_CFG)
            short = fdf[["Ngày", "Ensemble", "Thay đổi (%)"]].rename(columns={"Ensemble": "Giá dự báo", "Thay đổi (%)": "Thay đổi"})
            st.dataframe(short.style.format({"Giá dự báo": "{:,.2f}", "Thay đổi": "{:+.2f}%"}), width="stretch", hide_index=True)
        disclaimer()

    with st.container(border=True):
        st.markdown("##### Dự báo 5 phiên tới của 4 nhóm ngành")
        rows, need, risks = [], [], sector_risks(tuple(SECTOR_STOCKS))
        for sym, label in SECTOR_STOCKS.items():
            try:
                r = res if (res is not None and sym == active_symbol) else cached_forecast(sym, include_exog, allow_train=False)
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

    abl_p = RESULTS_DIR / "sector_exog_ablation_mean.csv"
    if abl_p.exists():
        with st.container(border=True):
            st.markdown("##### Kết quả nghiên cứu: train 2 năm, kiểm thử 1 năm (2017–2026)")
            df_ab = pd.read_csv(abl_p)
            b_row = df_ab[df_ab["Model"] == "Baseline"].iloc[0]
            m_df = df_ab[~df_ab["Model"].isin(["Baseline"] if include_svm else ["Baseline", "SVM"])]
            c1, c2 = st.columns(2)
            naive = float(b_row["MAPE (%)_NoExog28"])
            c1.plotly_chart(ablation_bars(m_df, "MAPE (%)", "Sai số giá MAPE (%), thấp hơn là tốt", ("#93C5FD", "#1E40AF"),
                                          [(naive, f"Giá không đổi ({naive:.3f}%)", "dash")], 2.3), width="stretch", config=PLOT_CFG)
            c2.plotly_chart(ablation_bars(m_df, "F1-score", "F1 xu hướng, cao hơn là tốt", ("#FCD34D", "#D97706"),
                                          [(0.5, "Đoán ngẫu nhiên (~0.50)", "dot")], 0.68), width="stretch", config=PLOT_CFG)


# -----------------------------------------------------------------------------
# TRANG 2: BIỂU ĐỒ REAL-TIME
# -----------------------------------------------------------------------------
if page == PAGES[1]:
    def render_realtime_board():
        render_ticker_strip(fetch_ticker_snapshot(TAPE))
        df_rt, src = fetch_bars_live(active_symbol, res_code, lookback_days)
        if df_rt.empty:
            st.error(f"Không tìm thấy dữ liệu cho mã {active_symbol}. Kiểm tra lại mã hoặc kết nối mạng.")
            return
        if src != "LIVE":
            st.warning("Mất kết nối DNSE: đang hiển thị nến ngày đã lưu, không phải khung bạn chọn.")
        n = min(len(df_rt), 180)
        dfp = df_rt.tail(n).reset_index(drop=True)
        last, prev = dfp.iloc[-1], dfp.iloc[-2] if n >= 2 else dfp.iloc[-1]
        diff = float(last["Close"] - prev["Close"])
        intraday = src == "LIVE" and res_code not in ("1D", "1W")

        badge = ("badge-live", "🟢 Live DNSE") if src == "LIVE" else ("badge-cache", "🟡 Bản lưu cục bộ")
        st.markdown(f'**{active_symbol}** · nến {res_label} · nến cuối {last["Datetime"]:%H:%M %d/%m/%Y} · '
                    f'<span class="live-badge {badge[0]}">{badge[1]}</span>', unsafe_allow_html=True)
        k = st.columns(5)
        kpi(k[0], f"Giá nến cuối ({UNIT})", f"{last['Close']:,.2f}", f"{diff:+.2f} so với nến trước", tone(diff))
        kpi(k[1], "Mở cửa nến", f"{last['Open']:,.2f}", "Nến cuối")
        kpi(k[2], "Cao / thấp nến", f"{last['High']:,.2f} / {last['Low']:,.2f}", "Nến cuối")
        kpi(k[3], "Khối lượng nến", f"{int(last['Volume']):,}", "Nến cuối")
        kpi(k[4], "Biên độ", f"{dfp['Low'].min():,.2f}–{dfp['High'].max():,.2f}", f"{n} nến đang hiển thị")

        c = df_rt["Close"]
        cut = lambda s: s.tail(n).values
        sma20, std20 = cut(c.rolling(20, min_periods=5).mean()), cut(c.rolling(20, min_periods=5).std())
        x = dfp["Datetime"].dt.strftime("%d/%m %H:%M" if intraday else "%d/%m/%Y").tolist()

        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.60, 0.17, 0.23],
                            subplot_titles=(f"{active_symbol} · {res_label}", "Khối lượng", sub_ind))
        fig.add_trace(go.Candlestick(x=x, open=dfp["Open"], high=dfp["High"], low=dfp["Low"], close=dfp["Close"], name="Giá", showlegend=False,
                                     increasing=dict(line_color="#059669", fillcolor="#059669"), decreasing=dict(line_color="#DC2626", fillcolor="#DC2626")), row=1, col=1)
        lines = {"EMA 7": (cut(c.ewm(span=7, adjust=False).mean()), "#0284C7"), "SMA 20": (sma20, "#D97706"),
                 "SMA 60": (cut(c.rolling(60, min_periods=10).mean()), "#9333EA")}
        for name in [o for o in overlays if o in lines]:
            fig.add_trace(go.Scatter(x=x, y=lines[name][0], mode="lines", name=name, line=dict(color=lines[name][1], width=1.5)), row=1, col=1)
        if "Bollinger Bands" in overlays:
            band = dict(color="#94A3B8", width=1, dash="dot")
            fig.add_trace(go.Scatter(x=x, y=sma20 + 2 * std20, mode="lines", name="Bollinger", line=band), row=1, col=1)
            fig.add_trace(go.Scatter(x=x, y=sma20 - 2 * std20, mode="lines", showlegend=False, name="Bollinger dưới", line=band, fill="tonexty", fillcolor="rgba(148,163,184,0.12)"), row=1, col=1)
        fig.add_trace(go.Bar(x=x, y=dfp["Volume"], name="Khối lượng", showlegend=False,
                             marker_color=np.where(dfp["Close"] >= dfp["Open"], "#059669", "#DC2626")), row=2, col=1)
        if sub_ind.startswith("RSI"):
            fig.add_trace(go.Scatter(x=x, y=cut(fe.compute_rsi(c)), mode="lines", showlegend=False, name="RSI 14", line=dict(color="#0284C7", width=1.6)), row=3, col=1)
            for lvl, col in ((70, "#DC2626"), (30, "#059669")):
                fig.add_hline(y=lvl, line_dash="dash", line_color=col, line_width=1, row=3, col=1)
            fig.update_yaxes(range=[0, 100], tickvals=[0, 30, 70, 100], row=3, col=1)
        else:
            macd, sig, hist = map(cut, fe.compute_macd(c))
            fig.add_trace(go.Bar(x=x, y=hist, showlegend=False, name="Histogram", marker_color=np.where(hist >= 0, "#059669", "#DC2626")), row=3, col=1)
            fig.add_trace(go.Scatter(x=x, y=macd, mode="lines", name="MACD", line=dict(color="#0284C7", width=1.4)), row=3, col=1)
            fig.add_trace(go.Scatter(x=x, y=sig, mode="lines", name="Signal", line=dict(color="#D97706", width=1.4)), row=3, col=1)
        fig.update_layout(template="plotly_white", height=640, margin=dict(l=50, r=20, t=60, b=30), hovermode="x unified",
                          legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1))
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=x, tickmode="array", tickvals=x[::max(1, n // 8)], rangeslider_visible=False)
        with st.container(border=True):
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
        if intraday:
            st.caption("Thay đổi ở ô “Giá nến cuối” so với nến liền trước; dải giá trên cùng so với phiên hôm trước.")

    if refresh_sec is not None:
        st.fragment(run_every=refresh_sec)(render_realtime_board)()
    else:
        render_realtime_board()


# -----------------------------------------------------------------------------
# TRANG 3: DỰ BÁO GIÁ
# -----------------------------------------------------------------------------
if page == PAGES[2]:
    st.markdown('<div class="def-box">Mô hình dự báo <b>mức tăng giảm (%)</b> rồi quy ra giá. Kết quả luôn được so với mốc đơn giản nhất: '
                'đoán <b>giá không đổi</b>. Mô hình chỉ có ích khi sai số thấp hơn mốc này.</div>', unsafe_allow_html=True)
    res = forecast_or_explain(active_symbol, include_exog)
    if res is not None:
        model_status(res)
        fdf, bt, risk = forecast_table(res, include_svm), backtest_table(res, include_svm), risk_or_none(active_symbol)
        models = ["XGBoost", "LSTM"] + (["SVM"] if include_svm else []) + ["Ensemble"]
        with st.container(border=True):
            st.plotly_chart(render_cone_chart(res, fdf, risk, include_svm, height=455), width="stretch", config=PLOT_CFG)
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
                st.dataframe(pivot.rename(columns={"Naive": "Giá không đổi", "Ensemble": "Trung bình"}).style.format("{:.3f}").highlight_min(axis=1, color="#D1FAE5"), width="stretch")
            with c2:
                fig_bt = go.Figure([go.Scatter(x=pivot.index, y=pivot[m], mode="lines+markers", name={"Naive": "Giá không đổi", "Ensemble": "Trung bình"}.get(m, m),
                                               line=dict(color=MODEL_COLORS[m], width=2.2, dash="dot" if m == "Naive" else "solid")) for m in pivot])
                fig_bt.update_layout(template="plotly_white", title="Sai số tăng theo tầm dự báo", yaxis_title="MAPE (%)", height=300, margin=dict(l=40, r=20, t=42, b=30), legend=LEGEND_BOTTOM)
                st.plotly_chart(fig_bt, width="stretch", config=PLOT_CFG)
            ev = res["evaluation"]
            fig_r = go.Figure(go.Scatter(x=ev["dates"], y=ev["t1"]["Actual"], mode="lines", name="Thực tế", line=dict(color="#0F172A", width=2.4)))
            for m in ["Naive"] + models[:-1]:
                fig_r.add_trace(go.Scatter(x=ev["dates"], y=ev["t1"][m], mode="lines", name="Giá không đổi" if m == "Naive" else m,
                                           line=dict(color=MODEL_COLORS[m], width=1.6, dash="dot" if m == "Naive" else "solid")))
            fig_r.update_layout(template="plotly_white", title="Dự báo phiên kế tiếp so với thực tế", hovermode="x unified", height=380, margin=dict(l=40, r=20, t=50, b=55), legend=LEGEND_BOTTOM)
            fig_r.update_xaxes(tickformat="%d/%m")
            st.plotly_chart(fig_r, width="stretch", config=PLOT_CFG)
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


# -----------------------------------------------------------------------------
# TRANG 4: XU HƯỚNG
# -----------------------------------------------------------------------------
if page == PAGES[3]:
    st.markdown('<div class="def-box">Mô hình trả lời câu hỏi: sau 1 hoặc 5 phiên, giá đóng cửa có <b>cao hơn</b> hôm nay không? '
                'Độ chính xác được so với cách <b>đoán theo số đông</b> (luôn chọn hướng hay gặp nhất trong quá khứ).</div>', unsafe_allow_html=True)
    h = {"5 phiên (1 tuần)": 5, "1 phiên": 1}[st.radio("Tầm dự báo", ["5 phiên (1 tuần)", "1 phiên"], horizontal=True)]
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
                color = "#64748B" if level != "ok" else ("#10B981" if up else "#EF4444")
                st.plotly_chart(render_gauge(p * 100, f"{'Điểm SVM' if m == 'SVM' else 'Khả năng tăng'} · ngưỡng {thr:.0%}", thr * 100, color), width="stretch", config=PLOT_CFG)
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
            for name, color, exog in (("Nội sinh", "#1E40AF", False), ("Ngoại sinh", "#EA580C", True)):
                part = imp[[(k in fe.EXOG_COLS) == exog for k in imp.index]]
                if len(part):
                    fig_fi.add_trace(go.Bar(x=part.values, y=part.index, orientation="h", name=name, marker_color=color))
            fig_fi.update_layout(template="plotly_white", height=340, margin=dict(l=10, r=20, t=10, b=25), legend=LEGEND_BOTTOM, showlegend=True)
            fig_fi.update_yaxes(categoryorder="array", categoryarray=imp.index[::-1].tolist())
            st.plotly_chart(fig_fi, width="stretch", config=PLOT_CFG)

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


# -----------------------------------------------------------------------------
# TRANG 5: RỦI RO
# -----------------------------------------------------------------------------
if page == PAGES[4]:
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
            badge = '<span class="live-badge badge-live">🟢 Dữ liệu live</span>'
        else:
            badge = '<span class="live-badge badge-cache">🟡 Dữ liệu dự phòng, có thể đã cũ</span>'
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
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
        with c2, st.container(border=True):
            if risk["history"] is not None:
                e = risk["history"]
                fig_v = go.Figure([
                    go.Scatter(x=e["Date"], y=e["rv"] * 100, mode="lines", name="Thực tế", line=dict(color="#94A3B8", width=1.6)),
                    go.Scatter(x=e["Date"], y=e["vol"] * 100, mode="lines", name="Dự báo trước 5 phiên", line=dict(color="#1E40AF", width=2.4))])
                fig_v.update_layout(template="plotly_white", title=dict(text="Mức dao động mỗi phiên: dự báo và thực tế", x=0), yaxis_title="%", hovermode="x unified",
                                    height=380, margin=dict(l=45, r=20, t=50, b=68), legend=LEGEND_BOTTOM, yaxis_rangemode="tozero")
                fig_v.update_xaxes(tickformat="%m/%Y")
                fig_v.update_traces(hovertemplate="%{y:.2f}%")
                st.plotly_chart(fig_v, width="stretch", config=PLOT_CFG)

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


# -----------------------------------------------------------------------------
# TRANG 6: PHÂN TÍCH
# -----------------------------------------------------------------------------
if page == PAGES[5]:
    from statsmodels.tsa.stattools import adfuller

    st.markdown(f"#### 1. Tính dừng và đuôi dày · {active_symbol}")
    eda_path = DATA_CLEAN_DIR / f"{active_symbol}.csv"
    if not eda_path.exists():
        st.info(f"Phần này dùng dữ liệu nghiên cứu đã lưu, chưa có mã {active_symbol}. Hãy chọn một mã trong danh sách ở thanh bên.")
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
            fig = go.Figure(go.Histogram(x=ret, nbinsx=70, histnorm="probability density", name=f"Thực tế {active_symbol}", marker_color="#1E40AF", opacity=0.65))
            fig.add_trace(go.Scatter(x=grid, y=np.exp(-0.5 * ((grid - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)), mode="lines", name="Phân phối chuẩn", line=dict(color="#F59E0B", width=2.5, dash="dash")))
            for x0, x1, color in ((ret.min(), -2.5 * sd, "#EF4444"), (2.5 * sd, ret.max(), "#10B981")):
                fig.add_vrect(x0=x0, x1=x1, fillcolor=color, opacity=0.10, line_width=0)
            fig.update_layout(template="plotly_white", title=f"Phân phối log-return ngày của {active_symbol} (%)", yaxis_title="Mật độ", height=385, margin=dict(l=40, r=20, t=45, b=55), legend=LEGEND_BOTTOM)
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

    with st.container(border=True):
        st.markdown("#### 2. Biến đầu vào: 28 nội sinh + 8 ngoại sinh")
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
            st.markdown("#### 3. Đối chiếu bài báo (Truong Dinh Tu & Bhagawan Nath, 2025)")
            d = pd.read_csv(paper_p).set_index("Model").rename(index={"Baseline": "Mốc đơn giản"})
            for col, (metric, pub) in zip(st.columns(3), {"MAPE (%)": "Published_MAPE (%)", "Accuracy": "Published_Accuracy", "F1-score": "Published_F1"}.items()):
                t = d[[pub, f"Ref7_Rolling_{metric}", f"New4_WithExog36_{metric}"]].copy()
                t.columns = ["Bài báo", "7 chuỗi cũ", "4 ngành mới"]
                t.index.name = "Mô hình"
                col.markdown(f"**{metric}**")
                col.table(t.style.format("{:.3f}", na_rep="–"))
            st.caption("Không so trực tiếp được MAPE với bài báo: đoán “giá không đổi” cho 1 phiên cũng chỉ sai khoảng 1.3–1.4%.")
