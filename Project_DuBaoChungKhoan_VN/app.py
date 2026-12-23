import copy
import datetime
import json
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from statsmodels.tsa.stattools import adfuller
import xgboost as xgb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# =============================================================================
# 1. CẤU HÌNH TRANG & GIAO DIỆN MINIMALIST FINTECH
# =============================================================================
st.set_page_config(
    page_title="Dashboard Real-time & Dự báo 1 Tuần Chứng khoán VN",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

PROJ_DIR = Path(__file__).resolve().parent
DATA_CLEAN_DIR = PROJ_DIR / "data" / "clean"
DATA_MACRO_DIR = PROJ_DIR / "data" / "macro"
RESULTS_DIR = PROJ_DIR / "results"
OPT_RES_DIR = PROJ_DIR / "results_optimized"

SECTOR_STOCKS = {
    "VNM": "Sữa – Tiêu dùng (VNM)",
    "HPG": "Sắt thép (HPG)",
    "GAS": "Dầu khí (GAS)",
    "HVN": "Hàng không (HVN)",
}
EXTRA_TICKERS = {
    "VNINDEX": "Chỉ số VN-Index (HOSE)",
    "SSI": "Chứng khoán SSI (Tham chiếu)",
    "VCB": "Vietcombank VCB (Tham chiếu)",
    "STB": "Sacombank STB (Tham chiếu)",
    "VRE": "Vincom Retail VRE (Tham chiếu)",
}
ALL_PRESET = {**SECTOR_STOCKS, **EXTRA_TICKERS}

MACRO_INFO = {
    "GOLD": ("GC=F", "Giá Vàng (USD/oz)"),
    "BRENT_OIL": ("BZ=F", "Dầu thô Brent (USD/thùng)"),
    "SP500": ("%5EGSPC", "Chỉ số S&P 500 (Mỹ)"),
    "USDVND": ("VND=X", "Tỷ giá USD/VND"),
}
MA_WINDOWS = [7, 9, 10, 15, 30, 90]
EXOG_COLS = ["vni_ret_0", "vni_ret_5", "vni_rsi_14", "vni_sma15_ratio", "usdvnd_ret", "gold_ret", "oil_ret", "sp500_ret"]
VN_WEEKDAYS = {0: "T2", 1: "T3", 2: "T4", 3: "T5", 4: "T6", 5: "T7", 6: "CN"}

PLOT_CFG = {"displayModeBar": False, "responsive": True}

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
    .chip-chg-up, .kpi-sub-up { color: #087F5B; font-size: .8rem; }
    .chip-chg-dn, .kpi-sub-dn { color: #C92A2A; font-size: .8rem; }
    .chip-chg-fl, .kpi-sub-fl { color: #5B6678; font-size: .8rem; }
    .kpi-card { background: #FFF; border: 1px solid #E3E8EF; border-radius: 10px; padding: .8rem 1rem; height: 100%; }
    .def-box { background: #F4F6F9; border-radius: 8px; padding: .8rem 1rem; margin-bottom: 1rem; color: #14213D; font-size: .9rem; }
    .signal-up, .signal-dn { padding: .8rem; border-radius: 8px; font-weight: 700; text-align: center; }
    .signal-up { background: #E6F6EF; color: #065F46; }
    .signal-dn { background: #FDECEC; color: #991B1B; }
    .live-badge { padding: .15rem .6rem; border-radius: 999px; font-size: .75rem; }
    .badge-live { background: #E6F6EF; color: #065F46; }
    .badge-cache { background: #FFF4DB; color: #92400E; }
</style>
""",
    unsafe_allow_html=True,
)


# =============================================================================
# 2. LỚP DỮ LIỆU REAL-TIME (DNSE API & YAHOO FINANCE + DỰ PHÒNG CỤC BỘ)
# =============================================================================
def get_vn_market_status():
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    now_vn = now_utc + datetime.timedelta(hours=7)
    hm = now_vn.hour * 60 + now_vn.minute
    wd = now_vn.weekday()
    if wd >= 5:
        status = "Cuối tuần (Đóng cửa)"
    elif 9 * 60 <= hm <= 11 * 60 + 30:
        status = "🟢 Phiên sáng HOSE/HNX"
    elif 11 * 60 + 30 < hm < 13 * 60:
        status = "🟡 Nghỉ trưa (11:30–13:00)"
    elif 13 * 60 <= hm <= 14 * 60 + 45:
        status = "🟢 Phiên chiều / ATC"
    else:
        status = "⚪ Ngoài giờ giao dịch"
    return now_vn.strftime("%H:%M · %d/%m/%Y"), status


def next_vn_trading_dates(start_date: pd.Timestamp, n_days: int = 5):
    out = []
    cur = pd.Timestamp(start_date).normalize()
    while len(out) < n_days:
        cur = cur + pd.Timedelta(days=1)
        if cur.weekday() < 5 and (cur.month, cur.day) not in {(1, 1), (4, 30), (5, 1), (9, 2)}:
            out.append(cur)
    return out


def _gap_days(df):
    """Số ngày cần tải để nối liền file cục bộ với dữ liệu live."""
    if df.empty:
        return 750
    return max(60, (pd.Timestamp.today() - df["Date"].max()).days + 10)


def _fetch_dnse_raw(symbol: str, resolution: str = "15", lookback_days: int = 21):
    sym = symbol.strip().upper()
    kind = "index" if sym in ("VNINDEX", "HNX", "HNINDEX", "VN30", "UPCOM") else "stock"
    api_sym = "HNX" if sym == "HNINDEX" else sym
    now_ts = int(time.time())
    from_ts = now_ts - int(lookback_days) * 86400
    url = (
        f"https://services.entrade.com.vn/chart-api/v2/ohlcs/{kind}"
        f"?from={from_ts}&to={now_ts + 86400}&symbol={api_sym}&resolution={resolution}"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        ts = payload.get("t") or []
        if not ts:
            raise ValueError("Empty response")
        dt = pd.to_datetime(ts, unit="s", utc=True).tz_convert("Asia/Ho_Chi_Minh").tz_localize(None)
        df = pd.DataFrame({
            "Datetime": dt,
            "Open": pd.to_numeric(payload["o"], errors="coerce"),
            "High": pd.to_numeric(payload["h"], errors="coerce"),
            "Low": pd.to_numeric(payload["l"], errors="coerce"),
            "Close": pd.to_numeric(payload["c"], errors="coerce"),
            "Volume": pd.to_numeric(payload["v"], errors="coerce"),
        })
        df["Volume"] = df["Volume"].fillna(0.0)
        df = df.dropna(subset=["Close"]).sort_values("Datetime").reset_index(drop=True)
        return df, "LIVE"
    except Exception:
        clean_p = DATA_CLEAN_DIR / f"{sym}.csv"
        if clean_p.exists():
            dfc = pd.read_csv(clean_p, parse_dates=["Date"]).rename(columns={"Date": "Datetime"})
            dfc = dfc.tail(min(len(dfc), 250)).reset_index(drop=True)
            return dfc, "CACHE"
        return pd.DataFrame(), "ERR"


def _fetch_yahoo_recent_df(ysym: str, lookback_days: int = 35):
    now_ts = int(time.time())
    from_ts = now_ts - lookback_days * 86400
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ysym}?period1={from_ts}&period2={now_ts + 86400}&interval=1d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=4) as resp:
        p = json.loads(resp.read().decode("utf-8"))
    res = p["chart"]["result"][0]
    dates = pd.to_datetime(res["timestamp"], unit="s", utc=True).normalize().tz_localize(None)
    closes = pd.to_numeric(res["indicators"]["quote"][0]["close"], errors="coerce")
    df = pd.DataFrame({"Date": dates, "Close": closes}).dropna(subset=["Close"])
    return df.sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)


@st.cache_data(ttl=10, show_spinner=False)
def fetch_dnse_ohlcv_live(symbol: str, resolution: str = "15", lookback_days: int = 21):
    return _fetch_dnse_raw(symbol, resolution, lookback_days)


@st.cache_data(ttl=45, show_spinner=False)
def fetch_ticker_snapshot(symbols: tuple):
    def _one(sym):
        df, src = _fetch_dnse_raw(sym, resolution="1D", lookback_days=20)
        if len(df) >= 2:
            last_c = float(df["Close"].iloc[-1])
            prev_c = float(df["Close"].iloc[-2])
            chg = last_c - prev_c
            pct = (chg / prev_c * 100.0) if prev_c > 0 else 0.0
            return {
                "Symbol": sym, "Close": last_c, "Change": chg, "Pct": pct,
                "Volume": float(df["Volume"].iloc[-1]),
                "Date": df["Datetime"].iloc[-1].strftime("%d/%m"), "Source": src,
            }
        if len(df) == 1:
            return {
                "Symbol": sym, "Close": float(df["Close"].iloc[-1]),
                "Change": 0.0, "Pct": 0.0, "Volume": float(df["Volume"].iloc[-1]),
                "Date": "-", "Source": src,
            }
        return None

    with ThreadPoolExecutor(max_workers=len(symbols)) as ex:
        results = list(ex.map(_one, symbols))
    return [r for r in results if r is not None]


@st.cache_data(ttl=120, show_spinner=False)
def fetch_macro_snapshot():
    def _one_macro(item):
        key, (ysym, desc) = item
        try:
            df = _fetch_yahoo_recent_df(ysym, lookback_days=20)
            if len(df) >= 2:
                c1, c0 = float(df["Close"].iloc[-1]), float(df["Close"].iloc[-2])
                return {
                    "Mã": key, "Chỉ số vĩ mô": desc, "Giá trị": c1,
                    "Thay đổi (%)": (c1 - c0) / c0 * 100.0,
                    "Ngày": df["Date"].iloc[-1].strftime("%d/%m"), "Nguồn": "LIVE Yahoo",
                }
        except Exception:
            pass
        mp = DATA_MACRO_DIR / f"{key}.csv"
        if mp.exists():
            mdf = pd.read_csv(mp, parse_dates=["Date"])
            c1, c0 = float(mdf["Close"].iloc[-1]), float(mdf["Close"].iloc[-2])
            return {
                "Mã": key, "Chỉ số vĩ mô": desc, "Giá trị": c1,
                "Thay đổi (%)": (c1 - c0) / c0 * 100.0,
                "Ngày": mdf["Date"].iloc[-1].strftime("%d/%m"), "Nguồn": "Cache cục bộ",
            }
        return None

    with ThreadPoolExecutor(max_workers=len(MACRO_INFO)) as ex:
        rows = [r for r in ex.map(_one_macro, list(MACRO_INFO.items())) if r is not None]
    return pd.DataFrame(rows)


@st.cache_data(ttl=300, show_spinner=False)
def load_macro_full(key: str):
    mp = DATA_MACRO_DIR / f"{key}.csv"
    df_loc = pd.read_csv(mp, parse_dates=["Date"]) if mp.exists() else pd.DataFrame()
    ysym, _ = MACRO_INFO[key]
    try:
        df_live = _fetch_yahoo_recent_df(ysym, lookback_days=_gap_days(df_loc))
        df = pd.concat([df_loc, df_live], ignore_index=True) if not df_loc.empty else df_live
    except Exception:
        df = df_loc
    if df.empty:
        raise RuntimeError(f"Thiếu dữ liệu {key}: kiểm tra mạng hoặc data/macro/{key}.csv")
    df = df.sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df["Close"] = df["Close"].where(df["Close"] > 0).interpolate("linear").ffill().bfill()
    return df


# =============================================================================
# 3. CHỈ BÁO KỸ THUẬT & CÁC ĐƯỜNG ỐNG DỰ BÁO
# =============================================================================
def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_f = close.ewm(span=fast, adjust=False).mean()
    ema_s = close.ewm(span=slow, adjust=False).mean()
    macd = ema_f - ema_s
    sig = macd.ewm(span=signal, adjust=False).mean()
    return macd, sig, macd - sig


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(window, min_periods=window).mean()
    loss = (-delta).clip(lower=0.0).rolling(window, min_periods=window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return rsi.where(loss > 0, np.where(gain > 0, 100.0, 50.0)).where(loss.notna())


def compute_stochastic(high: pd.Series, low: pd.Series, close: pd.Series, k_w: int = 14, d_w: int = 3):
    lmin = low.rolling(k_w, min_periods=k_w).min()
    hmax = high.rolling(k_w, min_periods=k_w).max()
    denom = (hmax - lmin).replace(0.0, np.nan)
    sk = (100.0 * (close - lmin) / denom).fillna(50.0).clip(0.0, 100.0)
    sd = sk.rolling(d_w, min_periods=d_w).mean()
    return sk, sd


@st.cache_data(ttl=300, show_spinner=False)
def load_daily_feature_frame(symbol: str, include_exog: bool = True):
    sym = symbol.strip().upper()
    clean_p = DATA_CLEAN_DIR / f"{sym}.csv"
    df_local = pd.read_csv(clean_p, parse_dates=["Date"]) if clean_p.exists() else pd.DataFrame()
    df_live, src = _fetch_dnse_raw(sym, resolution="1D", lookback_days=750 if df_local.empty else _gap_days(df_local))

    if not df_live.empty:
        df_live = df_live.rename(columns={"Datetime": "Date"})
        df_live["Date"] = pd.to_datetime(df_live["Date"]).dt.normalize()
        df = pd.concat([df_local, df_live], ignore_index=True) if not df_local.empty else df_live.copy()
    else:
        df = df_local.copy()

    if df.empty:
        return pd.DataFrame(), [], "ERR"

    df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Close"] = df["Close"].where(df["Close"] > 0).interpolate("linear").ffill().bfill()
    for col in ["Open", "High", "Low"]:
        df[col] = df[col].where(df[col] > 0, df["Close"])
    df["Volume"] = df["Volume"].fillna(0.0).clip(lower=0.0)
    df["High"] = df[["Open", "High", "Low", "Close"]].max(axis=1)
    df["Low"] = df[["Open", "High", "Low", "Close"]].min(axis=1)

    feat = df.copy()
    c, h, l, o, v = feat["Close"], feat["High"], feat["Low"], feat["Open"], feat["Volume"]

    macd, macd_sig, macd_hist = compute_macd(c)
    feat["MACD_norm"] = macd / (c + 1e-8)
    feat["MACD_sig_norm"] = macd_sig / (c + 1e-8)
    feat["MACD_hist_norm"] = macd_hist / (c + 1e-8)
    feat["RSI_14"] = compute_rsi(c, 14)
    feat["stoch_k"], feat["stoch_d"] = compute_stochastic(h, l, c)

    internal_cols = ["MACD_norm", "MACD_sig_norm", "MACD_hist_norm", "RSI_14", "stoch_k", "stoch_d"]
    for w in MA_WINDOWS:
        sma = c.rolling(w, min_periods=w).mean()
        ema = c.ewm(span=w, adjust=False).mean()
        feat[f"SMA_{w}_ratio"] = (c / (sma + 1e-8)) - 1.0
        feat[f"EMA_{w}_ratio"] = (c / (ema + 1e-8)) - 1.0
        internal_cols.extend([f"SMA_{w}_ratio", f"EMA_{w}_ratio"])

    log_ret = np.log(c / c.shift(1))
    feat["ret_lag_0"] = log_ret
    internal_cols.append("ret_lag_0")
    for lag in range(1, 6):
        feat[f"ret_lag_{lag}"] = log_ret.shift(lag)
        internal_cols.append(f"ret_lag_{lag}")

    feat["hl_range"] = (h - l) / (c + 1e-8)
    feat["oc_change"] = (c - o) / (o + 1e-8)
    vol_ma20 = v.rolling(20, min_periods=20).mean()
    feat["vol_ratio"] = v / (vol_ma20 + 1e-8)
    obv = (np.sign(c.diff().fillna(0.0)) * v).cumsum()
    feat["obv_ratio"] = obv.diff(5) / (vol_ma20 * 5.0 + 1e-8)
    internal_cols.extend(["hl_range", "oc_change", "vol_ratio", "obv_ratio"])

    feature_cols = list(internal_cols)

    if include_exog and (DATA_CLEAN_DIR / "VNINDEX.csv").exists():
        vni = pd.read_csv(DATA_CLEAN_DIR / "VNINDEX.csv", parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
        vni_live, _ = _fetch_dnse_raw("VNINDEX", "1D", _gap_days(vni))
        if not vni_live.empty:
            vni_live = vni_live.rename(columns={"Datetime": "Date"})
            vni_live["Date"] = pd.to_datetime(vni_live["Date"]).dt.normalize()
            vni = pd.concat([vni, vni_live], ignore_index=True).sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
        vni["vni_ret_0"] = np.log(vni["Close"] / vni["Close"].shift(1)).fillna(0.0)
        vni["vni_ret_5"] = np.log(vni["Close"] / vni["Close"].shift(5)).fillna(0.0)
        vni["vni_rsi_14"] = compute_rsi(vni["Close"], 14).bfill()
        vni_sma15 = vni["Close"].rolling(15, min_periods=15).mean()
        vni["vni_sma15_ratio"] = ((vni["Close"] / (vni_sma15 + 1e-8)) - 1.0).bfill()
        vni_ex = vni[["Date", "vni_ret_0", "vni_ret_5", "vni_rsi_14", "vni_sma15_ratio"]].rename(columns={"Date": "vni_date"})
        feat = pd.merge_asof(feat, vni_ex.sort_values("vni_date"), left_on="Date", right_on="vni_date", direction="backward")

        fx = load_macro_full("USDVND")
        fx["usdvnd_ret"] = np.log(fx["Close"] / fx["Close"].shift(1)).fillna(0.0)
        feat = pd.merge_asof(feat, fx[["Date", "usdvnd_ret"]].rename(columns={"Date": "fx_date"}), left_on="Date", right_on="fx_date", direction="backward")

        for m_name, r_col in [("GOLD", "gold_ret"), ("BRENT_OIL", "oil_ret"), ("SP500", "sp500_ret")]:
            mdf = load_macro_full(m_name)
            mdf[r_col] = np.log(mdf["Close"] / mdf["Close"].shift(1)).fillna(0.0)
            m_sub = mdf[["Date", r_col]].rename(columns={"Date": f"{m_name.lower()}_us_date"}).copy()
            m_sub["avail_vn_date"] = m_sub[f"{m_name.lower()}_us_date"] + pd.Timedelta(days=1)
            feat = pd.merge_asof(feat, m_sub.sort_values("avail_vn_date"), left_on="Date", right_on="avail_vn_date", direction="backward").drop(columns=["avail_vn_date"])
        feature_cols.extend(EXOG_COLS)

    feat_ready = feat.dropna(subset=feature_cols).reset_index(drop=True)
    return feat_ready, feature_cols, src


def load_daily_with_features(symbol: str, include_exog: bool = True, horizon: int = 1):
    feat_ready, feature_cols, _ = load_daily_feature_frame(symbol, include_exog=include_exog)
    if feat_ready.empty:
        return pd.DataFrame(), [], None, pd.DataFrame()
    latest_ready = feat_ready.tail(1).copy()
    feat = feat_ready.copy()
    c = feat["Close"]
    feat["target_close"] = c.shift(-horizon)
    feat["target_return"] = np.log(feat["target_close"] / c)
    feat["target_trend"] = (feat["target_close"] > c).astype(float)
    train_df = feat.dropna(subset=["target_close", "target_return", "target_trend"]).reset_index(drop=True)
    train_df["target_trend"] = train_df["target_trend"].astype(int)
    return train_df, feature_cols, latest_ready, feat_ready


class FastStockLSTM(nn.Module):
    def __init__(self, input_size: int, out_dim: int = 1, hidden_size: int = 24, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(input_size)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, out_dim)

    def forward(self, x):
        out, _ = self.lstm(self.norm(x))
        y = self.fc(self.drop(out[:, -1, :]))
        return y.squeeze(-1) if y.shape[-1] == 1 else y


def make_seq(arr: np.ndarray, lookback: int = 15) -> np.ndarray:
    return np.asarray([arr[i - lookback + 1 : i + 1] for i in range(lookback - 1, len(arr))], dtype=np.float32)


def fit_and_predict_lstm(X_tr, y_tr, X_va, y_va, X_eval_list, task="regression", out_dim=1, lookback=15, epochs=16, batch_size=64):
    torch.manual_seed(SEED)
    s_tr = make_seq(X_tr, lookback)
    y_tr_s = y_tr[lookback - 1:].astype(np.float32)
    s_va = make_seq(np.vstack([X_tr[-(lookback - 1):], X_va]), lookback)

    model = FastStockLSTM(X_tr.shape[1], out_dim=out_dim, hidden_size=24, dropout=0.25)
    if task == "regression":
        criterion = nn.HuberLoss(delta=0.02)
    else:
        pos_w = torch.tensor([float((y_tr_s == 0).sum()) / max(float((y_tr_s == 1).sum()), 1.0)], dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-3)
    loader = DataLoader(TensorDataset(torch.from_numpy(s_tr), torch.from_numpy(y_tr_s)), batch_size=batch_size, shuffle=False)
    Xv, yv = torch.from_numpy(s_va), torch.from_numpy(y_va.astype(np.float32))

    best_loss, best_state, no_imp = float("inf"), copy.deepcopy(model.state_dict()), 0
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(criterion(model(Xv), yv).item())
        if vl < best_loss - 1e-6:
            best_loss, best_state, no_imp = vl, copy.deepcopy(model.state_dict()), 0
        else:
            no_imp += 1
            if no_imp >= 4:
                break
    model.load_state_dict(best_state)
    model.eval()

    outs = []
    with torch.no_grad():
        for seq_arr in X_eval_list:
            outs.append(model(torch.from_numpy(seq_arr.astype(np.float32))).numpy())
    return outs


@st.cache_data(ttl=300, show_spinner=False)
def run_live_1week_pipeline(symbol: str, include_exog: bool, include_svm: bool):
    feat_ready, fcols, src_status = load_daily_feature_frame(symbol, include_exog=include_exog)
    if len(feat_ready) < 360:
        return None

    horizons = [1, 2, 3, 4, 5]
    c = feat_ready["Close"]
    df = feat_ready.copy()
    for h in horizons:
        df[f"tgt_close_{h}"] = c.shift(-h)
        df[f"tgt_ret_{h}"] = np.log(df[f"tgt_close_{h}"] / c)

    df_hist = df.dropna(subset=[f"tgt_ret_{h}" for h in horizons]).reset_index(drop=True)
    latest_row = df.tail(1).copy().reset_index(drop=True)
    latest_close = float(latest_row["Close"].iloc[0])
    latest_date = pd.Timestamp(latest_row["Date"].iloc[0])
    future_dates = next_vn_trading_dates(latest_date, n_days=5)

    test_n = 60
    purge_gap = 5
    df_test = df_hist.iloc[-test_n:].copy().reset_index(drop=True)
    df_tv = df_hist.iloc[-(test_n + purge_gap + 500) : -(test_n + purge_gap)].copy().reset_index(drop=True)
    vc = int(len(df_tv) * 0.85)
    df_tr = df_tv.iloc[: vc - purge_gap].reset_index(drop=True)
    df_va = df_tv.iloc[vc:].reset_index(drop=True)

    sc = StandardScaler()
    X_tr = sc.fit_transform(df_tr[fcols].values)
    X_va = sc.transform(df_va[fcols].values)
    X_te = sc.transform(df_test[fcols].values)
    X_live = sc.transform(latest_row[fcols].values)
    tail_seq_raw = sc.transform(df[fcols].tail(15).values)
    s_live = tail_seq_raw[np.newaxis, :, :].astype(np.float32)

    lb = 15
    s_va = make_seq(sc.transform(df_tv[fcols].values[vc - lb + 1:]), lb)
    s_te = make_seq(sc.transform(df_hist[fcols].values[-(test_n + lb - 1):]), lb)

    def clip_ret(arr, h):
        return np.clip(arr, -0.068 * h, 0.068 * h)

    xgb_live_rets, xgb_te_rets, xgb_va_rets = {}, {}, {}
    for h in horizons:
        y_tr_h = df_tr[f"tgt_ret_{h}"].values
        y_va_h = df_va[f"tgt_ret_{h}"].values
        m_x = xgb.XGBRegressor(
            objective="reg:pseudohubererror",
            n_estimators=180, max_depth=2, learning_rate=0.03,
            min_child_weight=8, subsample=0.75, colsample_bytree=0.75,
            reg_alpha=0.1, reg_lambda=4.0, early_stopping_rounds=18,
            random_state=SEED, n_jobs=1,
        )
        m_x.fit(X_tr, y_tr_h, eval_set=[(X_va, y_va_h)], verbose=False)
        xgb_va_rets[h] = clip_ret(m_x.predict(X_va), h)
        xgb_te_rets[h] = clip_ret(m_x.predict(X_te), h)
        xgb_live_rets[h] = float(clip_ret(m_x.predict(X_live), h)[0])

    Y_tr_5 = df_tr[[f"tgt_ret_{h}" for h in horizons]].values
    Y_va_5 = df_va[[f"tgt_ret_{h}" for h in horizons]].values
    lstm_va_5, lstm_te_5, lstm_live_5 = fit_and_predict_lstm(
        X_tr, Y_tr_5, X_va, Y_va_5, [s_va, s_te, s_live],
        task="regression", out_dim=5, lookback=lb, epochs=18, batch_size=64,
    )
    lstm_va_rets, lstm_te_rets, lstm_live_rets = {}, {}, {}
    for h in horizons:
        y_va_h = df_va[f"tgt_ret_{h}"].values
        raw_va_h = lstm_va_5[:, h - 1]
        best_a, best_mae = 1.0, float("inf")
        for a in (0.15, 0.25, 0.40, 0.60, 0.80, 1.0):
            err = float(mean_absolute_error(y_va_h, clip_ret(a * raw_va_h, h)))
            if err < best_mae:
                best_mae, best_a = err, a
        lstm_va_rets[h] = clip_ret(best_a * raw_va_h, h)
        lstm_te_rets[h] = clip_ret(best_a * lstm_te_5[:, h - 1], h)
        lstm_live_rets[h] = float(clip_ret(best_a * lstm_live_5[0, h - 1], h))

    svm_live_rets, svm_te_rets = {}, {}
    if include_svm:
        for h in horizons:
            svr = SVR(kernel="rbf", C=0.04, epsilon=0.004 * np.sqrt(h), gamma="scale").fit(X_tr, df_tr[f"tgt_ret_{h}"].values)
            svm_te_rets[h] = clip_ret(svr.predict(X_te), h)
            svm_live_rets[h] = float(clip_ret(svr.predict(X_live), h)[0])

    forecast_rows = []
    for h, fdt in zip(horizons, future_dates):
        y_va_h = df_va[f"tgt_ret_{h}"].values
        ens_va_h = 0.5 * (xgb_va_rets[h] + lstm_va_rets[h])
        resid_std = float(np.std(y_va_h - ens_va_h))
        hist_vol_1d = float(df_tr["ret_lag_0"].std())
        sigma_h = max(resid_std, hist_vol_1d * np.sqrt(h) * 0.75)

        p_naive = latest_close
        p_xgb = latest_close * np.exp(xgb_live_rets[h])
        p_lstm = latest_close * np.exp(lstm_live_rets[h])
        if include_svm:
            p_svm = latest_close * np.exp(svm_live_rets[h])
            p_ens = (p_xgb + p_lstm + p_svm) / 3.0
        else:
            p_svm = np.nan
            p_ens = 0.5 * (p_xgb + p_lstm)

        row = {
            "Bước": f"t+{h}",
            "Ngày": f"{VN_WEEKDAYS[fdt.weekday()]} {fdt.strftime('%d/%m/%Y')}",
            "Date": fdt,
            "Naive": p_naive,
            "XGBoost": p_xgb,
            "LSTM": p_lstm,
            "Ensemble": p_ens,
            "Thay đổi (%)": (p_ens / latest_close - 1.0) * 100.0,
            "Lo_68": p_ens * np.exp(-sigma_h),
            "Hi_68": p_ens * np.exp(sigma_h),
            "Lo_95": p_ens * np.exp(-1.96 * sigma_h),
            "Hi_95": p_ens * np.exp(1.96 * sigma_h),
        }
        if include_svm:
            row["SVM"] = p_svm
        forecast_rows.append(row)

    bt_rows = []
    te_curr = df_test["Close"].values
    for h in horizons:
        y_true_c = df_test[f"tgt_close_{h}"].values
        ens_te_ret = (xgb_te_rets[h] + lstm_te_rets[h] + svm_te_rets[h]) / 3.0 if include_svm else 0.5 * (xgb_te_rets[h] + lstm_te_rets[h])
        preds_h = {
            "Naive": te_curr.copy(),
            "XGBoost": te_curr * np.exp(xgb_te_rets[h]),
            "LSTM": te_curr * np.exp(lstm_te_rets[h]),
            "Ensemble": te_curr * np.exp(ens_te_ret),
        }
        if include_svm:
            preds_h["SVM"] = te_curr * np.exp(svm_te_rets[h])
        for m_name, yp in preds_h.items():
            bt_rows.append({
                "Tầm dự báo": f"t+{h}",
                "Mô hình": m_name,
                "MAE": float(mean_absolute_error(y_true_c, yp)),
                "RMSE": float(np.sqrt(mean_squared_error(y_true_c, yp))),
                "MAPE (%)": float(np.mean(np.abs((y_true_c - yp) / y_true_c)) * 100.0),
            })

    y_tr_c5 = (df_tr["tgt_ret_5"].values > 0).astype(int)
    y_va_c5 = (df_va["tgt_ret_5"].values > 0).astype(int)
    spw = float((y_tr_c5 == 0).sum()) / max(float((y_tr_c5 == 1).sum()), 1.0)
    xc5 = xgb.XGBClassifier(
        n_estimators=180, max_depth=2, learning_rate=0.03,
        min_child_weight=8, subsample=0.75, colsample_bytree=0.75,
        reg_alpha=0.2, reg_lambda=4.0, scale_pos_weight=spw,
        early_stopping_rounds=18, eval_metric="logloss",
        random_state=SEED, n_jobs=1,
    )
    xc5.fit(X_tr, y_tr_c5, eval_set=[(X_va, y_va_c5)], verbose=False)
    p_up_xgb5 = float(xc5.predict_proba(X_live)[0, 1])

    _, lc5_live = fit_and_predict_lstm(
        X_tr, y_tr_c5, X_va, y_va_c5, [s_va, s_live],
        task="classification", out_dim=1, lookback=lb, epochs=15, batch_size=64,
    )
    p_up_lstm5 = float(1.0 / (1.0 + np.exp(-np.clip(lc5_live[0], -20, 20))))
    p_up_ens5 = 0.5 * (p_up_xgb5 + p_up_lstm5)

    hist_40 = df[["Date", "Close"]].tail(40).copy().reset_index(drop=True)

    return {
        "symbol": symbol,
        "source": src_status,
        "latest_date": latest_date,
        "latest_close": latest_close,
        "hist_40": hist_40,
        "forecast_df": pd.DataFrame(forecast_rows),
        "backtest_df": pd.DataFrame(bt_rows),
        "p_up_xgb5": p_up_xgb5,
        "p_up_lstm5": p_up_lstm5,
        "p_up_ens5": p_up_ens5,
        "n_features": len(fcols),
        "train_range": f"{df_tr['Date'].min().strftime('%Y-%m-%d')} → {df_va['Date'].max().strftime('%Y-%m-%d')}",
    }


def run_4sector_weekly_overview(include_exog: bool, include_svm: bool):
    rows = []
    for sym, label in SECTOR_STOCKS.items():
        res = run_live_1week_pipeline(sym, include_exog=include_exog, include_svm=include_svm)
        if res is None:
            continue
        close = res["hist_40"]["Close"]
        t5 = res["forecast_df"].iloc[-1]
        rows.append({
            "Ngành / Mã": label,
            "Phiên gốc": res["latest_date"].strftime("%d/%m"),
            "Giá hiện tại": res["latest_close"],
            "1D (%)": (close.iloc[-1] / close.iloc[-2] - 1.0) * 100.0,
            "Sau 5 phiên": t5["Ensemble"],
            "Thay đổi dự báo (%)": t5["Thay đổi (%)"],
            "Khả năng tăng": res["p_up_ens5"] * 100.0,
            "Xu hướng": "▲ Tăng" if res["p_up_ens5"] >= 0.50 else "▼ Không tăng",
        })
    return pd.DataFrame(rows)


@st.cache_data(ttl=300, show_spinner=False)
def run_live_regression_pipeline(symbol: str, include_exog: bool, include_svm: bool):
    df_all, fcols, latest_row, feat_ready = load_daily_with_features(symbol, include_exog=include_exog, horizon=1)
    if len(df_all) < 350 or latest_row is None or latest_row.empty:
        return None

    test_n = 60
    df_recent_test = df_all.iloc[-test_n:].copy().reset_index(drop=True)
    df_tv = df_all.iloc[-(test_n + 500) : -test_n].copy().reset_index(drop=True)
    vc = int(len(df_tv) * 0.85)
    df_tr, df_va = df_tv.iloc[:vc], df_tv.iloc[vc:]

    sc = StandardScaler()
    X_tr = sc.fit_transform(df_tr[fcols].values)
    X_va = sc.transform(df_va[fcols].values)
    X_te = sc.transform(df_recent_test[fcols].values)
    X_live = sc.transform(latest_row[fcols].values)

    y_tr, y_va = df_tr["target_return"].values, df_va["target_return"].values
    te_curr, te_true = df_recent_test["Close"].values, df_recent_test["target_close"].values
    live_close = float(latest_row["Close"].iloc[0])
    live_date = latest_row["Date"].iloc[0].strftime("%d/%m/%Y")

    preds_60 = {"Actual": te_true, "Naive": te_curr.copy()}
    next_preds = {"Naive": live_close}

    xgb_r = xgb.XGBRegressor(
        objective="reg:pseudohubererror",
        n_estimators=220, max_depth=3, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=3.0,
        early_stopping_rounds=20, random_state=SEED, n_jobs=1,
    )
    xgb_r.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    preds_60["XGBoost"] = te_curr * np.exp(np.clip(xgb_r.predict(X_te), -0.15, 0.15))
    next_preds["XGBoost"] = float(live_close * np.exp(np.clip(xgb_r.predict(X_live)[0], -0.15, 0.15)))

    lb = 15
    s_te = make_seq(np.vstack([X_va[-(lb - 1):], X_te]), lb)
    s_live = sc.transform(feat_ready[fcols].tail(lb).values)[np.newaxis, :, :].astype(np.float32)
    lstm_te_ret, lstm_live_ret = fit_and_predict_lstm(X_tr, y_tr, X_va, y_va, [s_te, s_live], task="regression", lookback=lb)
    preds_60["LSTM"] = te_curr * np.exp(np.clip(lstm_te_ret, -0.15, 0.15))
    next_preds["LSTM"] = float(live_close * np.exp(np.clip(lstm_live_ret[0], -0.15, 0.15)))

    if include_svm:
        svr = SVR(kernel="rbf", C=0.05, epsilon=0.005, gamma="scale").fit(X_tr, y_tr)
        preds_60["SVM"] = te_curr * np.exp(np.clip(svr.predict(X_te), -0.15, 0.15))
        next_preds["SVM"] = float(live_close * np.exp(np.clip(svr.predict(X_live)[0], -0.15, 0.15)))

    metrics_60 = []
    for m_name in [k for k in preds_60 if k != "Actual"]:
        yp = preds_60[m_name]
        metrics_60.append({
            "Mô hình": m_name,
            "MAE": float(mean_absolute_error(te_true, yp)),
            "RMSE": float(np.sqrt(mean_squared_error(te_true, yp))),
            "MAPE (%)": float(np.mean(np.abs((te_true - yp) / te_true)) * 100.0),
        })

    return {
        "dates": df_recent_test["Date"],
        "preds_60": preds_60,
        "next_preds": next_preds,
        "live_close": live_close,
        "live_date": live_date,
        "metrics_60": pd.DataFrame(metrics_60),
        "n_features": len(fcols),
        "train_range": f"{df_tr['Date'].min().strftime('%Y-%m-%d')} → {df_va['Date'].max().strftime('%Y-%m-%d')}",
    }


@st.cache_data(ttl=300, show_spinner=False)
def run_live_classification_pipeline(symbol: str, include_exog: bool, horizon: int, include_svm: bool):
    df_all, fcols, latest_row, feat_ready = load_daily_with_features(symbol, include_exog=include_exog, horizon=horizon)
    if len(df_all) < 350 or latest_row is None or latest_row.empty:
        return None

    test_n = 60
    gap = horizon if horizon > 1 else 0
    df_recent_test = df_all.iloc[-test_n:].copy().reset_index(drop=True)
    df_tv = df_all.iloc[-(test_n + gap + 500) : -(test_n + gap)].copy().reset_index(drop=True)
    vc = int(len(df_tv) * 0.85)
    df_tr = df_tv.iloc[: vc - gap] if gap > 0 else df_tv.iloc[:vc]
    df_va = df_tv.iloc[vc:]

    sc = StandardScaler()
    X_tr = sc.fit_transform(df_tr[fcols].values)
    X_va = sc.transform(df_va[fcols].values)
    X_te = sc.transform(df_recent_test[fcols].values)
    X_live = sc.transform(latest_row[fcols].values)

    y_tr, y_va, y_te = df_tr["target_trend"].values, df_va["target_trend"].values, df_recent_test["target_trend"].values
    live_close = float(latest_row["Close"].iloc[0])
    live_date = latest_row["Date"].iloc[0].strftime("%d/%m/%Y")

    def best_thr(yv, vp):
        b_t, b_f1 = 0.50, -1.0
        for t in np.round(np.arange(0.42, 0.59, 0.02), 2):
            pr = (vp >= t).astype(int)
            if 0.15 <= pr.mean() <= 0.85:
                s = float(f1_score(yv, pr, average="weighted", zero_division=0))
                if s > b_f1:
                    b_f1, b_t = s, float(t)
        return b_t

    maj_cls = int(np.round(y_tr.mean()))
    res_metrics = [{
        "Mô hình": "Majority Baseline",
        "Accuracy": float(accuracy_score(y_te, np.full_like(y_te, maj_cls))),
        "F1-score": float(f1_score(y_te, np.full_like(y_te, maj_cls), average="weighted", zero_division=0)),
        "F1-Up": float(f1_score(y_te, np.full_like(y_te, maj_cls), average="binary", zero_division=0)),
    }]
    next_signals = {}

    spw = float((y_tr == 0).sum()) / max(float((y_tr == 1).sum()), 1.0)
    xgb_c = xgb.XGBClassifier(
        n_estimators=220, max_depth=3, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
        scale_pos_weight=spw, early_stopping_rounds=20,
        eval_metric="logloss", random_state=SEED, n_jobs=1,
    )
    xgb_c.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    thr_x = best_thr(y_va, xgb_c.predict_proba(X_va)[:, 1])
    te_pred_x = (xgb_c.predict_proba(X_te)[:, 1] >= thr_x).astype(int)
    p_live_x = float(xgb_c.predict_proba(X_live)[0, 1])
    next_signals["XGBoost"] = {"prob_up": p_live_x, "thr": thr_x, "pred": int(p_live_x >= thr_x)}
    res_metrics.append({
        "Mô hình": "XGBoost",
        "Accuracy": float(accuracy_score(y_te, te_pred_x)),
        "F1-score": float(f1_score(y_te, te_pred_x, average="weighted", zero_division=0)),
        "F1-Up": float(f1_score(y_te, te_pred_x, average="binary", zero_division=0)),
    })

    fi_df = pd.DataFrame({
        "Feature": fcols,
        "Importance": xgb_c.feature_importances_,
        "Loại": ["Ngoại sinh" if col in EXOG_COLS else "Nội sinh" for col in fcols],
    }).sort_values("Importance", ascending=False).head(12)

    lb = 15
    s_va = make_seq(sc.transform(df_tv[fcols].values[vc - lb + 1:]), lb)
    s_te = make_seq(sc.transform(df_all[fcols].values[-(test_n + lb - 1):]), lb)
    s_live = sc.transform(feat_ready[fcols].tail(lb).values)[np.newaxis, :, :].astype(np.float32)
    lv_out, lt_out, ll_out = fit_and_predict_lstm(X_tr, y_tr, X_va, y_va, [s_va, s_te, s_live], task="classification", lookback=lb)
    vp_l = 1.0 / (1.0 + np.exp(-np.clip(lv_out, -20, 20)))
    tp_l = 1.0 / (1.0 + np.exp(-np.clip(lt_out, -20, 20)))
    lp_l = float(1.0 / (1.0 + np.exp(-np.clip(ll_out[0], -20, 20))))
    thr_l = best_thr(y_va, vp_l)
    te_pred_l = (tp_l >= thr_l).astype(int)
    next_signals["LSTM"] = {"prob_up": lp_l, "thr": thr_l, "pred": int(lp_l >= thr_l)}
    res_metrics.append({
        "Mô hình": "LSTM",
        "Accuracy": float(accuracy_score(y_te, te_pred_l)),
        "F1-score": float(f1_score(y_te, te_pred_l, average="weighted", zero_division=0)),
        "F1-Up": float(f1_score(y_te, te_pred_l, average="binary", zero_division=0)),
    })

    if include_svm:
        svc = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=SEED).fit(X_tr, y_tr)
        te_pred_s = svc.predict(X_te)
        live_dec = float(svc.decision_function(X_live)[0])
        p_live_s = float(1.0 / (1.0 + np.exp(-np.clip(live_dec, -10, 10))))
        next_signals["SVM"] = {"prob_up": p_live_s, "thr": 0.50, "pred": int(svc.predict(X_live)[0])}
        res_metrics.append({
            "Mô hình": "SVM",
            "Accuracy": float(accuracy_score(y_te, te_pred_s)),
            "F1-score": float(f1_score(y_te, te_pred_s, average="weighted", zero_division=0)),
            "F1-Up": float(f1_score(y_te, te_pred_s, average="binary", zero_division=0)),
        })

    return {
        "metrics_60": pd.DataFrame(res_metrics),
        "next_signals": next_signals,
        "fi_df": fi_df,
        "live_close": live_close,
        "live_date": live_date,
        "n_features": len(fcols),
        "train_range": f"{df_tr['Date'].min().strftime('%Y-%m-%d')} → {df_va['Date'].max().strftime('%Y-%m-%d')}",
    }


def render_1week_cone_chart(wk_res: dict, include_svm: bool, show_95: bool = True, height: int = 440):
    """ĐÃ FIX BUG ĐẢO NGƯỢC TRỤC X: khóa categoryorder='array' + categoryarray=all_x và tách Legend xuống dưới."""
    hist = wk_res["hist_40"]
    fdf = wk_res["forecast_df"]
    last_dt = wk_res["latest_date"]
    last_c = wk_res["latest_close"]

    hist_x = hist["Date"].dt.strftime("%d/%m").tolist()
    fut_x = [d.strftime("%d/%m") for d in fdf["Date"]]
    anchor_x = [hist_x[-1]] + fut_x
    all_x = hist_x + fut_x

    fig = go.Figure()

    if show_95:
        x_band = anchor_x + anchor_x[::-1]
        y_hi95 = [last_c] + fdf["Hi_95"].tolist()
        y_lo95 = [last_c] + fdf["Lo_95"].tolist()
        fig.add_trace(
            go.Scatter(
                x=x_band, y=y_hi95 + y_lo95[::-1],
                fill="toself", fillcolor="rgba(30, 64, 175, 0.08)",
                line=dict(color="rgba(0,0,0,0)"),
                hoverinfo="skip", name="Khoảng rộng (~95%)",
            )
        )

    x_band = anchor_x + anchor_x[::-1]
    y_hi68 = [last_c] + fdf["Hi_68"].tolist()
    y_lo68 = [last_c] + fdf["Lo_68"].tolist()
    fig.add_trace(
        go.Scatter(
            x=x_band, y=y_hi68 + y_lo68[::-1],
            fill="toself", fillcolor="rgba(16, 185, 129, 0.16)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip", name="Khoảng thường gặp (~68%)",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=hist_x, y=hist["Close"], mode="lines",
            name="Giá lịch sử (40 phiên)",
            line=dict(color="#334155", width=2.1),
        )
    )

    fig.add_trace(go.Scatter(x=anchor_x, y=[last_c] + fdf["Naive"].tolist(), mode="lines", name="Giá không đổi", line=dict(color="#94A3B8", width=1.4, dash="dot")))
    fig.add_trace(go.Scatter(x=anchor_x, y=[last_c] + fdf["XGBoost"].tolist(), mode="lines+markers", marker=dict(size=4.5), name="XGBoost", line=dict(color="#F59E0B", width=1.9)))
    fig.add_trace(go.Scatter(x=anchor_x, y=[last_c] + fdf["LSTM"].tolist(), mode="lines+markers", marker=dict(size=4.5), name="LSTM", line=dict(color="#10B981", width=1.9)))
    fig.add_trace(go.Scatter(x=anchor_x, y=[last_c] + fdf["Ensemble"].tolist(), mode="lines+markers", marker=dict(size=6.5), name="Ensemble (TB)", line=dict(color="#1E40AF", width=2.8)))
    if include_svm and "SVM" in fdf.columns:
        fig.add_trace(go.Scatter(x=anchor_x, y=[last_c] + fdf["SVM"].tolist(), mode="lines+markers", name="SVM", line=dict(color="#EF4444", width=1.5, dash="dash")))

    fig.add_vline(x=hist_x[-1], line_dash="dash", line_color="#64748B", line_width=1.3)
    fig.add_annotation(
        x=hist_x[-1], y=1.08, yref="paper",
        text=f"Phiên gốc ({last_dt.strftime('%d/%m')}) → Dự báo 5 phiên",
        showarrow=False, font=dict(size=10.5, color="#1E293B", family="Inter, sans-serif"),
        bgcolor="#F1F5F9", bordercolor="#CBD5E1", borderwidth=1, borderpad=4,
    )

    step = max(1, len(all_x) // 10)
    fig.update_layout(
        template="plotly_white",
        title=dict(
            text=f"Quỹ đạo Dự báo 1 Tuần Tới ({wk_res['symbol']} · t+1 → t+5 · {wk_res['n_features']} biến)",
            font=dict(size=14, color="#0F172A", family="Inter, sans-serif"),
            x=0, y=0.97,
        ),
        yaxis_title="Giá đóng cửa",
        hovermode="x unified",
        height=height,
        margin=dict(l=45, r=20, t=72, b=68),
        legend=dict(
            orientation="h",
            yanchor="top", y=-0.18,
            xanchor="center", x=0.5,
            font=dict(size=11),
        ),
        plot_bgcolor="#FFFFFF",
    )
    fig.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=all_x,
        tickmode="array",
        tickvals=all_x[::step],
        showgrid=False,
    )
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9")
    return fig


def render_ticker_strip(snaps: list):
    if not snaps:
        return
    chips_html = ['<div class="ticker-strip">']
    for s in snaps:
        cls_chip = "chip-up" if s["Change"] > 0 else ("chip-dn" if s["Change"] < 0 else "chip-fl")
        cls_chg = "chip-chg-up" if s["Change"] > 0 else ("chip-chg-dn" if s["Change"] < 0 else "chip-chg-fl")
        arrow = "▲" if s["Change"] > 0 else ("▼" if s["Change"] < 0 else "■")
        sign = "+" if s["Change"] > 0 else ""
        chips_html.append(
            f'<div class="ticker-chip {cls_chip}">'
            f'<div class="chip-sym">{s["Symbol"]} · {s["Date"]}</div>'
            f'<div class="chip-price">{s["Close"]:,.2f}</div>'
            f'<div class="{cls_chg}">{arrow} {sign}{s["Change"]:.2f} ({sign}{s["Pct"]:.2f}%)</div>'
            f"</div>"
        )
    chips_html.append("</div>")
    st.markdown("".join(chips_html), unsafe_allow_html=True)


# =============================================================================
# 4. SIDEBAR ĐIỀU KHIỂN
# =============================================================================
with st.sidebar:
    PAGES = ["🏠 Tổng quan", "📺 Biểu đồ", "📈 Dự báo giá", "🧭 Xu hướng", "📊 Phân tích"]
    page = st.radio("Trang", PAGES, label_visibility="collapsed")
    st.divider()
    preset_choice = st.selectbox(
        "Mã cổ phiếu / chỉ số",
        options=list(ALL_PRESET.keys()),
        format_func=lambda k: ALL_PRESET[k],
        index=0,
    )
    custom_sym = st.text_input("Hoặc nhập mã HOSE/HNX", value="", placeholder="VD: FPT, MWG, ACB").strip().upper()
    custom_sym = "".join(ch for ch in custom_sym if ch.isalnum())
    active_symbol = custom_sym if custom_sym else preset_choice

    st.divider()
    st.markdown("#### 🤖 Cấu hình Mô hình")
    exog_mode = st.radio(
        "Tập đặc trưng",
        ["36 biến (Có ngoại sinh)", "28 biến (Chỉ nội sinh)"],
        index=0,
    )
    include_exog = exog_mode.startswith("36")
    include_svm = st.checkbox("Thêm SVM vào dự báo trung bình", value=False)

    st.divider()
    if page == PAGES[1]:
        st.markdown("#### 📺 Biểu đồ Real-time")
        res_map = {
            "1 phút (Intraday)": ("1", 5),
            "5 phút (Intraday)": ("5", 10),
            "15 phút (Intraday)": ("15", 25),
            "30 phút (Intraday)": ("30", 45),
            "1 giờ (Intraday)": ("1H", 90),
            "1 ngày (Daily)": ("1D", 365),
            "1 tuần (Weekly)": ("1W", 900),
        }
        res_label = st.selectbox("Khung nến", list(res_map.keys()), index=2)
        res_code, lookback_days = res_map[res_label]

        refresh_opt = st.selectbox("Tự động cập nhật", ["Thủ công", "Mỗi 15 giây", "Mỗi 30 giây", "Mỗi 60 giây"], index=0)
        refresh_sec = {"Thủ công": None, "Mỗi 15 giây": 15, "Mỗi 30 giây": 30, "Mỗi 60 giây": 60}[refresh_opt]

        overlays = st.multiselect("Chỉ báo phủ", ["EMA 7", "SMA 20", "SMA 60", "Bollinger Bands"], default=["EMA 7", "SMA 20"])
        sub_ind = st.radio("Chỉ báo phụ", ["RSI (14)", "MACD (12,26,9)"], horizontal=True)

    st.divider()
    if st.button("🔄 Làm mới dữ liệu Live", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# =============================================================================
# 5. TIÊU ĐỀ CHÍNH
# =============================================================================
vn_time_str, vn_status_str = get_vn_market_status()
st.markdown(
    f"""
<div class="hero-banner">
    <div class="hero-title">📈 Dashboard Real-time &amp; Dự báo 1 Tuần Chứng khoán Việt Nam</div>
    <div class="hero-sub">
        4 Nhóm ngành (VNM · HPG · GAS · HVN) &nbsp;·&nbsp; 28 Nội sinh vs 36 Ngoại sinh &nbsp;·&nbsp; {vn_time_str} &nbsp;·&nbsp; {vn_status_str}
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# =============================================================================
# 6. NĂM TAB CHỨC NĂNG
# =============================================================================


# -----------------------------------------------------------------------------
# TAB 1: DASHBOARD TỔNG QUAN & DỰ BÁO 1 TUẦN TỚI
# -----------------------------------------------------------------------------
if page == PAGES[0]:
    tape_syms = ("VNINDEX", "VNM", "HPG", "GAS", "HVN")
    snaps = fetch_ticker_snapshot(tape_syms)
    render_ticker_strip(snaps)

    with st.spinner(f"Đang tổng hợp dự báo 1 tuần tới cho {active_symbol}..."):
        wk_res = run_live_1week_pipeline(active_symbol, include_exog=include_exog, include_svm=include_svm)

    if wk_res is None:
        st.warning(f"Mã `{active_symbol}` chưa đủ dữ liệu lịch sử tối thiểu (~360 phiên) để tạo dự báo 1 tuần tới.")
    else:
        fdf = wk_res["forecast_df"]
        last_t5 = fdf.iloc[-1]
        p_now = wk_res["latest_close"]
        unit = "điểm" if active_symbol in ("VNINDEX", "HNINDEX", "VN30") else "nghìn VNĐ"
        badge_cls = "badge-live" if wk_res["source"] == "LIVE" else "badge-cache"
        badge_txt = "🟢 LIVE DNSE + Yahoo" if wk_res["source"] == "LIVE" else "🟡 Cache cục bộ"
        st.markdown(
            f'**Mã trọng tâm:** `{active_symbol}` ({ALL_PRESET.get(active_symbol, "Mã tùy chỉnh")}) · '
            f'Phiên gốc: `{wk_res["latest_date"].strftime("%d/%m/%Y")}` · **{wk_res["n_features"]} biến** · '
            f'<span class="live-badge {badge_cls}">{badge_txt}</span>',
            unsafe_allow_html=True,
        )

        pct_xgb5 = (float(last_t5["XGBoost"]) / p_now - 1.0) * 100.0
        pct_lstm5 = (float(last_t5["LSTM"]) / p_now - 1.0) * 100.0
        pct_ens5 = float(last_t5["Thay đổi (%)"])
        p_up5 = wk_res["p_up_ens5"] * 100.0
        is_up5 = wk_res["p_up_ens5"] >= 0.50

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Giá phiên gốc ({unit})</div>'
            f'<div class="kpi-val">{p_now:,.2f}</div>'
            f'<div class="kpi-sub-fl">Ngày {wk_res["latest_date"].strftime("%d/%m/%Y")}</div></div>',
            unsafe_allow_html=True,
        )
        k2.markdown(
            f'<div class="kpi-card" style="border-top-color:#F59E0B"><div class="kpi-label">XGBoost, sau 5 phiên</div>'
            f'<div class="kpi-val">{last_t5["XGBoost"]:,.2f}</div>'
            f'<div class="{"kpi-sub-up" if pct_xgb5 >= 0 else "kpi-sub-dn"}">{pct_xgb5:+.2f}% sau 1 tuần</div></div>',
            unsafe_allow_html=True,
        )
        k3.markdown(
            f'<div class="kpi-card" style="border-top-color:#10B981"><div class="kpi-label">LSTM, sau 5 phiên</div>'
            f'<div class="kpi-val">{last_t5["LSTM"]:,.2f}</div>'
            f'<div class="{"kpi-sub-up" if pct_lstm5 >= 0 else "kpi-sub-dn"}">{pct_lstm5:+.2f}% sau 1 tuần</div></div>',
            unsafe_allow_html=True,
        )
        k4.markdown(
            f'<div class="kpi-card" style="border-top-color:{"#10B981" if is_up5 else "#EF4444"}"><div class="kpi-label">Xu hướng 1 tuần</div>'
            f'<div class="kpi-val">{"▲ TĂNG" if is_up5 else "▼ KHÔNG TĂNG"}</div>'
            f'<div class="{"kpi-sub-up" if is_up5 else "kpi-sub-dn"}">Khả năng tăng: {p_up5:.1f}%</div></div>',
            unsafe_allow_html=True,
        )
        k5.markdown(
            f'<div class="kpi-card" style="border-top-color:#64748B"><div class="kpi-label">Khoảng thường gặp sau 5 phiên</div>'
            f'<div class="kpi-val">{last_t5["Lo_68"]:,.1f}–{last_t5["Hi_68"]:,.1f}</div>'
            f'<div class="kpi-sub-fl">TB: {last_t5["Ensemble"]:,.2f} ({pct_ens5:+.2f}%)</div></div>',
            unsafe_allow_html=True,
        )

        if (pct_ens5 >= 0) != is_up5:
            st.info("Mô hình giá và mô hình xu hướng đang trái chiều, nên xem tín hiệu này là chưa rõ ràng.")
        bt = wk_res["backtest_df"]
        mape = bt[bt["Tầm dự báo"] == "t+5"].set_index("Mô hình")["MAPE (%)"]
        msg = (f"Kiểm chứng 60 phiên gần nhất, dự báo sau 5 phiên: mô hình trung bình sai {mape['Ensemble']:.2f}%, "
               f"cách đoán “giá không đổi” sai {mape['Naive']:.2f}%.")
        if mape["Ensemble"] < mape["Naive"]:
            st.success(msg + " Mô hình nhỉnh hơn trong giai đoạn này, nhưng không bảo đảm cho tương lai.")
        else:
            st.warning(msg + " Mô hình không tốt hơn đoán giá đứng yên, đừng dựa vào con số dự báo.")
        st.write("")
        c_chart, c_side = st.columns([1.85, 1.0])
        with c_chart:
            with st.container(border=True):
                st.plotly_chart(
                    render_1week_cone_chart(wk_res, include_svm=include_svm, show_95=True, height=445),
                    use_container_width=True, config=PLOT_CFG,
                )
        with c_side:
            with st.container(border=True):
                g_fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=p_up5,
                        number={"suffix": "%", "valueformat": ".1f"},
                        title={"text": f"Xác suất Tăng 1 tuần ({active_symbol})<br><sub>XGB: {wk_res['p_up_xgb5']*100:.1f}% · LSTM: {wk_res['p_up_lstm5']*100:.1f}%</sub>", "font": {"size": 12.5}},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#10B981" if is_up5 else "#EF4444"},
                            "steps": [
                                {"range": [0, 50], "color": "#FEE2E2"},
                                {"range": [50, 100], "color": "#DCFCE7"},
                            ],
                            "threshold": {"line": {"color": "#0F172A", "width": 2.5}, "value": 50},
                        },
                    )
                )
                g_fig.update_layout(height=195, margin=dict(l=18, r=18, t=42, b=5))
                st.plotly_chart(g_fig, use_container_width=True, config=PLOT_CFG)

                st.markdown("##### 📅 5 phiên kế tiếp (t+1 → t+5)")
                short_df = fdf[["Ngày", "XGBoost", "LSTM", "Ensemble", "Thay đổi (%)"]].copy()
                short_df["Khoảng thường gặp"] = fdf.apply(lambda r: f"{r['Lo_68']:.2f}–{r['Hi_68']:.2f}", axis=1)
                st.dataframe(
                    short_df.style.format({"XGBoost": "{:.2f}", "LSTM": "{:.2f}", "Ensemble": "{:.2f}", "Thay đổi (%)": "{:+.2f}%"}),
                    use_container_width=True, hide_index=True, height=215,
                )

        st.caption(
            "⚠️ Lưu ý: Dự báo 1 tuần tới dùng Direct Multi-Step (XGBoost) và Multi-Output (LSTM); dải ±1σ / ±1.96σ ước lượng từ sai số Validation. Chỉ phục vụ nghiên cứu, không phải khuyến nghị đầu tư."
        )

    c_ov1, c_ov2 = st.columns([1.55, 1.0])
    with c_ov1:
        with st.container(border=True):
            st.markdown("#### 🏢 Tổng quan Dự báo 1 Tuần tới (4 Nhóm ngành)")
            with st.spinner("Đang cập nhật..."):
                ov_df = run_4sector_weekly_overview(include_exog=include_exog, include_svm=include_svm)
            if not ov_df.empty:
                st.dataframe(
                    ov_df.style.format({
                        "Giá hiện tại": "{:,.2f}", "1D (%)": "{:+.2f}%",
                        "Sau 5 phiên": "{:,.2f}", "Thay đổi dự báo (%)": "{:+.2f}%",
                        "Khả năng tăng": "{:.1f}%",
                    }),
                    use_container_width=True, hide_index=True,
                )
    with c_ov2:
        with st.container(border=True):
            st.markdown("#### 🌍 Nhân tố Ngoại sinh Mới nhất")
            df_mac_d = fetch_macro_snapshot()
            if not df_mac_d.empty:
                st.dataframe(
                    df_mac_d.style.format({"Giá trị": "{:,.2f}", "Thay đổi (%)": "{:+.2f}%"}),
                    use_container_width=True, hide_index=True,
                )

    abl_p = RESULTS_DIR / "sector_exog_ablation_mean.csv"
    if abl_p.exists():
        with st.container(border=True):
            st.markdown("#### 📐 Tóm tắt Thực nghiệm Walk-Forward `2 năm → 1 năm` (2017–2026)")
            df_ab = pd.read_csv(abl_p)
            b_row = df_ab[df_ab["Model"] == "Baseline"].iloc[0]
            m_df = df_ab[df_ab["Model"] != "Baseline"].copy()
            if not include_svm:
                m_df = m_df[m_df["Model"] != "SVM"]

            c_p1, c_p2 = st.columns(2)
            with c_p1:
                fig_m1 = go.Figure()
                fig_m1.add_trace(go.Bar(name="28 Nội sinh", x=m_df["Model"], y=m_df["MAPE (%)_NoExog28"], marker_color="#93C5FD", text=m_df["MAPE (%)_NoExog28"].round(3), textposition="outside"))
                fig_m1.add_trace(go.Bar(name="36 Ngoại sinh", x=m_df["Model"], y=m_df["MAPE (%)_WithExog36"], marker_color="#1E40AF", text=m_df["MAPE (%)_WithExog36"].round(3), textposition="outside"))
                fig_m1.add_hline(y=float(b_row["MAPE (%)_NoExog28"]), line_dash="dash", line_color="#475569", annotation_text=f"Naive: {b_row['MAPE (%)_NoExog28']:.3f}%")
                fig_m1.update_layout(template="plotly_white", barmode="group", title="Hồi quy — MAPE (%) [Thấp hơn = Tốt]", yaxis_title="MAPE (%)", height=310, margin=dict(l=40, r=20, t=42, b=30), yaxis_range=[0, max(2.1, m_df["MAPE (%)_WithExog36"].max() * 1.25)])
                st.plotly_chart(fig_m1, use_container_width=True, config=PLOT_CFG)
            with c_p2:
                fig_m2 = go.Figure()
                fig_m2.add_trace(go.Bar(name="28 Nội sinh", x=m_df["Model"], y=m_df["F1-score_NoExog28"], marker_color="#FCD34D", text=m_df["F1-score_NoExog28"].round(3), textposition="outside"))
                fig_m2.add_trace(go.Bar(name="36 Ngoại sinh", x=m_df["Model"], y=m_df["F1-score_WithExog36"], marker_color="#D97706", text=m_df["F1-score_WithExog36"].round(3), textposition="outside"))
                fig_m2.add_hline(y=float(b_row["F1-score_NoExog28"]), line_dash="dash", line_color="#475569", annotation_text=f"Majority: {b_row['F1-score_NoExog28']:.3f}")
                fig_m2.update_layout(template="plotly_white", barmode="group", title="Phân loại — F1-score [Cao hơn = Tốt]", yaxis_title="F1-score", height=310, margin=dict(l=40, r=20, t=42, b=30), yaxis_range=[0, max(0.65, m_df[["F1-score_NoExog28", "F1-score_WithExog36"]].max().max() * 1.2)])
                st.plotly_chart(fig_m2, use_container_width=True, config=PLOT_CFG)


# -----------------------------------------------------------------------------
# TAB 2: BIỂU ĐỒ CHỨNG KHOÁN REAL-TIME
# -----------------------------------------------------------------------------
if page == PAGES[1]:
    def render_realtime_board():
        col_btn1, col_btn2 = st.columns([5, 1])
        with col_btn2:
            if st.button("🔄 Làm mới nến", use_container_width=True):
                fetch_dnse_ohlcv_live.clear()
                fetch_ticker_snapshot.clear()
                fetch_macro_snapshot.clear()

        snaps_rt = fetch_ticker_snapshot(("VNINDEX", "VNM", "HPG", "GAS", "HVN"))
        render_ticker_strip(snaps_rt)

        df_rt, src_status = fetch_dnse_ohlcv_live(active_symbol, resolution=res_code, lookback_days=lookback_days)
        if df_rt.empty:
            st.error(f"Không tìm thấy dữ liệu cho mã `{active_symbol}`.")
            return

        df_plot = df_rt.tail(180).copy().reset_index(drop=True)
        last_bar = df_plot.iloc[-1]
        prev_bar = df_plot.iloc[-2] if len(df_plot) >= 2 else last_bar
        diff_val = float(last_bar["Close"] - prev_bar["Close"])
        diff_pct = (diff_val / float(prev_bar["Close"]) * 100.0) if prev_bar["Close"] > 0 else 0.0

        badge_cls = "badge-live" if src_status == "LIVE" else "badge-cache"
        badge_txt = "🟢 LIVE DNSE API" if src_status == "LIVE" else "🟡 CACHE CỤC BỘ"
        if src_status != "LIVE" and res_code != "1D":
            st.warning("Mất kết nối DNSE: đang hiển thị nến ngày từ cache, không phải khung bạn chọn.")
        now_str, _ = get_vn_market_status()
        with col_btn1:
            st.markdown(
                f'**Mã:** `{active_symbol}` · Khung: `{res_label}` · <span class="live-badge {badge_cls}">{badge_txt}</span> · `{now_str}`',
                unsafe_allow_html=True,
            )

        m1, m2, m3, m4, m5 = st.columns(5)
        unit = "điểm" if active_symbol in ("VNINDEX", "HNINDEX", "VN30") else "nghìn VNĐ"
        m1.metric(f"Giá nến cuối ({unit})", f"{last_bar['Close']:,.2f}", f"{diff_val:+.2f} ({diff_pct:+.2f}%)")
        m2.metric("Mở cửa", f"{last_bar['Open']:,.2f}")
        m3.metric("Cao / Thấp", f"{last_bar['High']:,.2f} / {last_bar['Low']:,.2f}")
        m4.metric("Khối lượng", f"{int(last_bar['Volume']):,}")
        m5.metric("Biên độ khung", f"{df_plot['Low'].min():,.2f} – {df_plot['High'].max():,.2f}")

        c_full = df_rt["Close"]
        ema7 = c_full.ewm(span=7, adjust=False).mean().tail(len(df_plot)).values
        sma20 = c_full.rolling(20, min_periods=5).mean().tail(len(df_plot)).values
        sma60 = c_full.rolling(60, min_periods=10).mean().tail(len(df_plot)).values
        std20 = c_full.rolling(20, min_periods=5).std().tail(len(df_plot)).values
        rsi14 = compute_rsi(c_full, 14).tail(len(df_plot)).values
        macd_l, macd_s, macd_h = compute_macd(c_full)
        macd_l, macd_s, macd_h = macd_l.tail(len(df_plot)).values, macd_s.tail(len(df_plot)).values, macd_h.tail(len(df_plot)).values

        fmt = "%d/%m %H:%M" if res_code in ("1", "5", "15", "30", "1H") else "%d/%m/%Y"
        x_labels = df_plot["Datetime"].dt.strftime(fmt).tolist()
        vol_colors = ["#10B981" if c >= o else "#EF4444" for c, o in zip(df_plot["Close"], df_plot["Open"])]

        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.035,
            row_heights=[0.60, 0.18, 0.22],
            subplot_titles=(f"Biểu đồ Nến Nhật {active_symbol} ({res_label})", "Khối lượng", sub_ind),
        )
        fig.add_trace(
            go.Candlestick(
                x=x_labels, open=df_plot["Open"], high=df_plot["High"],
                low=df_plot["Low"], close=df_plot["Close"],
                increasing_line_color="#10B981", decreasing_line_color="#EF4444",
                increasing_fillcolor="#10B981", decreasing_fillcolor="#EF4444",
                name="OHLC",
            ), row=1, col=1,
        )
        if "EMA 7" in overlays:
            fig.add_trace(go.Scatter(x=x_labels, y=ema7, mode="lines", name="EMA 7", line=dict(color="#38BDF8", width=1.4)), row=1, col=1)
        if "SMA 20" in overlays:
            fig.add_trace(go.Scatter(x=x_labels, y=sma20, mode="lines", name="SMA 20", line=dict(color="#F59E0B", width=1.5)), row=1, col=1)
        if "SMA 60" in overlays:
            fig.add_trace(go.Scatter(x=x_labels, y=sma60, mode="lines", name="SMA 60", line=dict(color="#A855F7", width=1.5)), row=1, col=1)
        if "Bollinger Bands" in overlays:
            fig.add_trace(go.Scatter(x=x_labels, y=sma20 + 2 * std20, mode="lines", name="BB Upper", line=dict(color="#94A3B8", width=1, dash="dot")), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_labels, y=sma20 - 2 * std20, mode="lines", name="BB Lower", line=dict(color="#94A3B8", width=1, dash="dot"), fill="tonexty", fillcolor="rgba(148,163,184,0.08)"), row=1, col=1)

        fig.add_trace(go.Bar(x=x_labels, y=df_plot["Volume"], marker_color=vol_colors, name="Volume", opacity=0.85), row=2, col=1)

        if sub_ind.startswith("RSI"):
            fig.add_trace(go.Scatter(x=x_labels, y=rsi14, mode="lines", name="RSI 14", line=dict(color="#38BDF8", width=1.6)), row=3, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color="#EF4444", line_width=1, row=3, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="#10B981", line_width=1, row=3, col=1)
            fig.update_yaxes(range=[0, 100], row=3, col=1)
        else:
            mh_cols = ["#10B981" if v >= 0 else "#EF4444" for v in macd_h]
            fig.add_trace(go.Bar(x=x_labels, y=macd_h, marker_color=mh_cols, name="Histogram", opacity=0.75), row=3, col=1)
            fig.add_trace(go.Scatter(x=x_labels, y=macd_l, mode="lines", name="MACD", line=dict(color="#38BDF8", width=1.4)), row=3, col=1)
            fig.add_trace(go.Scatter(x=x_labels, y=macd_s, mode="lines", name="Signal", line=dict(color="#F59E0B", width=1.4)), row=3, col=1)

        step = max(1, len(x_labels) // 10)
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="#0F172A", plot_bgcolor="#0F172A",
            height=620, margin=dict(l=45, r=20, t=42, b=30),
            xaxis_rangeslider_visible=False, hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.015, xanchor="right", x=1, font=dict(size=11)),
        )
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=x_labels, tickmode="array", tickvals=x_labels[::step], showgrid=True, gridcolor="rgba(148,163,184,0.10)")
        fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.10)")
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)

        c_left, c_right = st.columns(2)
        with c_left:
            with st.container(border=True):
                st.markdown("##### 🏢 Bảng giá 4 Nhóm ngành & VN-Index")
                if snaps_rt:
                    df_snap = pd.DataFrame(snaps_rt)[["Symbol", "Close", "Change", "Pct", "Volume", "Date"]]
                    df_snap.columns = ["Mã", "Giá đóng cửa", "Thay đổi", "Thay đổi (%)", "Khối lượng", "Phiên"]
                    st.dataframe(df_snap.style.format({"Giá đóng cửa": "{:,.2f}", "Thay đổi": "{:+.2f}", "Thay đổi (%)": "{:+.2f}%", "Khối lượng": "{:,.0f}"}), use_container_width=True, hide_index=True)
        with c_right:
            with st.container(border=True):
                st.markdown("##### 🌍 Biến ngoại sinh Vĩ mô")
                df_mac = fetch_macro_snapshot()
                if not df_mac.empty:
                    st.dataframe(df_mac.style.format({"Giá trị": "{:,.2f}", "Thay đổi (%)": "{:+.2f}%"}), use_container_width=True, hide_index=True)

    if refresh_sec is not None:
        @st.fragment(run_every=refresh_sec)
        def _live_frag():
            render_realtime_board()
        _live_frag()
    else:
        render_realtime_board()


# -----------------------------------------------------------------------------
# TAB 3: HỒI QUY GIÁ ĐÓNG CỬA
# -----------------------------------------------------------------------------
if page == PAGES[2]:
    st.markdown(
        """
<div class="def-box">
    <b>Hồi quy giá đóng cửa (Price Regression):</b> Dự báo qua miền dừng <b>Log-Return</b>
    <code>r_{t→t+h} = ln(P_{t+h} / P_t)</code> rồi quy đổi ngược <code>P̂_{t+h} = P_t × exp(r̂_{t→t+h})</code>.
    Đánh giá bằng <b>MAE, RMSE, MAPE (%)</b> đối chứng trực tiếp với <b>Naive Baseline</b>.
</div>
""",
        unsafe_allow_html=True,
    )

    reg_mode = st.radio(
        "Chọn tầm dự báo hồi quy",
        ["1 tuần tới (5 phiên: t+1 → t+5)", "1 phiên kế tiếp (t+1)"],
        horizontal=True,
    )

    if reg_mode.startswith("1 tuần"):
        wk_r = run_live_1week_pipeline(active_symbol, include_exog=include_exog, include_svm=include_svm)
        if wk_r is None:
            st.warning(f"Mã `{active_symbol}` chưa đủ dữ liệu lịch sử để dự báo 1 tuần tới.")
        else:
            with st.container(border=True):
                st.plotly_chart(
                    render_1week_cone_chart(wk_r, include_svm=include_svm, show_95=True, height=455),
                    use_container_width=True, config=PLOT_CFG,
                )

            with st.container(border=True):
                st.markdown("##### Bảng giá dự báo chi tiết 5 phiên giao dịch tới")
                fdf = wk_r["forecast_df"].copy()
                cols_base = ["Bước", "Ngày", "Naive", "XGBoost", "LSTM"] + (["SVM"] if include_svm else []) + ["Ensemble", "Thay đổi (%)"]
                clean_wk = fdf[cols_base].copy()
                clean_wk["Vùng 68% (±1σ)"] = fdf.apply(lambda r: f"{r['Lo_68']:.2f} – {r['Hi_68']:.2f}", axis=1)
                clean_wk["Vùng 95% (±1.96σ)"] = fdf.apply(lambda r: f"{r['Lo_95']:.2f} – {r['Hi_95']:.2f}", axis=1)
                fmt_dict = {c: "{:,.2f}" for c in ["Naive", "XGBoost", "LSTM", "Ensemble"] + (["SVM"] if include_svm else [])}
                fmt_dict["Thay đổi (%)"] = "{:+.2f}%"
                st.dataframe(clean_wk.style.format(fmt_dict), use_container_width=True, hide_index=True)

            with st.container(border=True):
                st.markdown("##### Kiểm chứng Backtest 60 phiên gần nhất (`t+1` → `t+5`)")
                bt_df = wk_r["backtest_df"]
                c_bt1, c_bt2 = st.columns([1.2, 1.0])
                with c_bt1:
                    st.dataframe(bt_df.style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "MAPE (%)": "{:.3f}%"}), use_container_width=True, hide_index=True, height=285)
                with c_bt2:
                    fig_bt = go.Figure()
                    for mn, col_hex in [("Naive", "#94A3B8"), ("XGBoost", "#F59E0B"), ("LSTM", "#10B981"), ("Ensemble", "#1E40AF"), ("SVM", "#EF4444")]:
                        sub = bt_df[bt_df["Mô hình"] == mn]
                        if sub.empty:
                            continue
                        fig_bt.add_trace(go.Scatter(x=sub["Tầm dự báo"], y=sub["MAPE (%)"], mode="lines+markers", name=mn, line=dict(color=col_hex, width=2.2, dash="dot" if mn == "Naive" else "solid")))
                    fig_bt.update_layout(template="plotly_white", title="Sai số MAPE (%) theo tầm dự báo", yaxis_title="MAPE (%)", height=285, margin=dict(l=40, r=20, t=42, b=30))
                    st.plotly_chart(fig_bt, use_container_width=True, config=PLOT_CFG)
    else:
        with st.spinner(f"Đang huấn luyện mô hình Hồi quy t+1 cho {active_symbol}..."):
            reg_res = run_live_regression_pipeline(active_symbol, include_exog=include_exog, include_svm=include_svm)

        if reg_res is None:
            st.warning(f"Mã `{active_symbol}` chưa đủ dữ liệu lịch sử tối thiểu (~350 phiên).")
        else:
            st.markdown(f"#### Dự báo phiên kế tiếp (`t+1`) — `{active_symbol}` ({reg_res['n_features']} biến)")
            cols_k = st.columns(4 if include_svm else 3)
            p_now = reg_res["live_close"]
            cols_k[0].metric(f"Giá {reg_res['live_date']} (Naive)", f"{p_now:,.2f}", "0.00% (Mốc chuẩn)")
            p_xgb = reg_res["next_preds"]["XGBoost"]
            cols_k[1].metric("XGBoost (P̂ t+1)", f"{p_xgb:,.2f}", f"{p_xgb - p_now:+.2f} ({(p_xgb/p_now - 1)*100:+.2f}%)")
            p_lstm = reg_res["next_preds"]["LSTM"]
            cols_k[2].metric("LSTM (P̂ t+1)", f"{p_lstm:,.2f}", f"{p_lstm - p_now:+.2f} ({(p_lstm/p_now - 1)*100:+.2f}%)")
            if include_svm:
                p_svm = reg_res["next_preds"]["SVM"]
                cols_k[3].metric("SVM (P̂ t+1)", f"{p_svm:,.2f}", f"{p_svm - p_now:+.2f} ({(p_svm/p_now - 1)*100:+.2f}%)")

            with st.container(border=True):
                fig_r = go.Figure()
                dates_str = reg_res["dates"].dt.strftime("%Y-%m-%d").tolist()
                fig_r.add_trace(go.Scatter(x=dates_str, y=reg_res["preds_60"]["Actual"], mode="lines", name="Giá thực tế", line=dict(color="#0F172A", width=2.4)))
                fig_r.add_trace(go.Scatter(x=dates_str, y=reg_res["preds_60"]["Naive"], mode="lines", name="Giá không đổi", line=dict(color="#94A3B8", width=1.4, dash="dot")))
                fig_r.add_trace(go.Scatter(x=dates_str, y=reg_res["preds_60"]["XGBoost"], mode="lines", name="XGBoost", line=dict(color="#F59E0B", width=1.8)))
                fig_r.add_trace(go.Scatter(x=dates_str, y=reg_res["preds_60"]["LSTM"], mode="lines", name="LSTM", line=dict(color="#10B981", width=1.8)))
                if include_svm:
                    fig_r.add_trace(go.Scatter(x=dates_str, y=reg_res["preds_60"]["SVM"], mode="lines", name="SVM", line=dict(color="#1E40AF", width=1.5, dash="dash")))
                fig_r.update_layout(
                    template="plotly_white",
                    title=f"Kiểm chứng Hồi quy 60 phiên gần nhất ({active_symbol})",
                    xaxis_title="Ngày", yaxis_title="Giá đóng cửa",
                    hovermode="x unified", height=400, margin=dict(l=40, r=20, t=50, b=55),
                    legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
                )
                st.plotly_chart(fig_r, use_container_width=True, config=PLOT_CFG)

            with st.container(border=True):
                st.markdown("##### Sai số trên 60 phiên kiểm chứng gần nhất")
                st.dataframe(reg_res["metrics_60"].style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "MAPE (%)": "{:.3f}%"}), use_container_width=True, hide_index=True)

    abl_mean_p = RESULTS_DIR / "sector_exog_ablation_mean.csv"
    opt_comp_p = OPT_RES_DIR / "expA_before_vs_after_nb02.csv"
    if abl_mean_p.exists() or opt_comp_p.exists():
        c1, c2 = st.columns(2)
        with c1:
            if abl_mean_p.exists():
                with st.container(border=True):
                    df_m = pd.read_csv(abl_mean_p)
                    if not include_svm:
                        df_m = df_m[df_m["Model"] != "SVM"]
                    st.markdown("**So sánh 28 Nội sinh vs 36 Ngoại sinh**")
                    show_cols = ["Model", "MAE_NoExog28", "MAE_WithExog36", "RMSE_NoExog28", "RMSE_WithExog36", "MAPE (%)_NoExog28", "MAPE (%)_WithExog36"]
                    st.dataframe(df_m[show_cols].round(4), use_container_width=True, hide_index=True)
        with c2:
            if opt_comp_p.exists():
                with st.container(border=True):
                    df_o = pd.read_csv(opt_comp_p)
                    if not include_svm:
                        df_o = df_o[df_o["Model"] != "SVM"]
                    st.markdown("**Hiệu quả Tối ưu Hồi quy**")
                    show_o = ["Model", "NB02_WithExog_MAPE%", "OPT_WithExog_MAPE%", "Delta_MAPE_WithExog%", "NB02_WithExog_RMSE", "OPT_WithExog_RMSE"]
                    st.dataframe(df_o[show_o].round(4), use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# TAB 4: PHÂN LOẠI XU HƯỚNG
# -----------------------------------------------------------------------------
if page == PAGES[3]:
    st.markdown(
        """
<div class="def-box">
    <b>Phân loại Xu hướng (Trend Classification):</b> Nhãn <b>1 (Tăng)</b> khi <code>P_{t+h} &gt; P_t</code>, nhãn <b>0 (Không tăng / Giảm)</b> khi <code>P_{t+h} &le; P_t</code>.
    Đánh giá bằng <b>Accuracy, F1-score, F1-Up</b> và đối chứng với <b>Majority Baseline</b> (có <i>Purged Gap = 5</i> cho khung tuần).
</div>
""",
        unsafe_allow_html=True,
    )

    horizon_choice = st.radio(
        "Tầm dự báo xu hướng",
        ["Theo Tuần (5 phiên — t+5)", "Theo Ngày (1 phiên — t+1)"],
        horizontal=True,
    )
    horizon = 5 if horizon_choice.startswith("Theo Tuần") else 1
    h_text = "tuần tới (t+5)" if horizon == 5 else "phiên kế tiếp (t+1)"

    with st.spinner(f"Đang huấn luyện mô hình Phân loại ({h_text}) cho {active_symbol}..."):
        cls_res = run_live_classification_pipeline(active_symbol, include_exog=include_exog, horizon=horizon, include_svm=include_svm)

    if cls_res is None:
        st.warning(f"Mã `{active_symbol}` chưa đủ lịch sử phiên để chạy mô hình phân loại.")
    else:
        st.markdown(f"#### Tín hiệu Xu hướng ({h_text}) — `{active_symbol}` · Phiên gốc `{cls_res['live_date']}`")
        sig_models = ["XGBoost", "LSTM"] + (["SVM"] if include_svm else [])
        s_cols = st.columns(len(sig_models))
        for idx, m_name in enumerate(sig_models):
            info = cls_res["next_signals"][m_name]
            prob = info["prob_up"] * 100.0
            is_up = info["pred"] == 1
            with s_cols[idx]:
                with st.container(border=True):
                    cls_css = "signal-up" if is_up else "signal-dn"
                    lbl = "▲ XU HƯỚNG TĂNG (1)" if is_up else "▼ KHÔNG TĂNG / GIẢM (0)"
                    st.markdown(f'<div class="{cls_css}">{m_name}<br>{lbl}</div>', unsafe_allow_html=True)
                    g_fig = go.Figure(
                        go.Indicator(
                            mode="gauge+number",
                            value=prob,
                            number={"suffix": "%", "valueformat": ".1f"},
                            title={"text": f"{'Điểm SVM' if m_name == 'SVM' else 'P(Up)'} · Ngưỡng {info['thr']:.2f}", "font": {"size": 12}},
                            gauge={
                                "axis": {"range": [0, 100]},
                                "bar": {"color": "#10B981" if is_up else "#EF4444"},
                                "steps": [
                                    {"range": [0, info["thr"] * 100], "color": "#FEE2E2"},
                                    {"range": [info["thr"] * 100, 100], "color": "#DCFCE7"},
                                ],
                                "threshold": {"line": {"color": "#0F172A", "width": 2.5}, "value": info["thr"] * 100},
                            },
                        )
                    )
                    g_fig.update_layout(height=210, margin=dict(l=18, r=18, t=35, b=5))
                    st.plotly_chart(g_fig, use_container_width=True, config=PLOT_CFG)

        c_m, c_fi = st.columns([1.05, 1.35])
        with c_m:
            with st.container(border=True):
                st.markdown(f"##### Hiệu năng 60 phiên gần nhất")
                st.dataframe(cls_res["metrics_60"].style.format({"Accuracy": "{:.4f}", "F1-score": "{:.4f}", "F1-Up": "{:.4f}"}), use_container_width=True, hide_index=True)
        with c_fi:
            with st.container(border=True):
                st.markdown(f"##### Top 12 Đặc trưng đóng góp mạnh nhất")
                fi_plot = cls_res["fi_df"].iloc[::-1]
                fi_colors = ["#EF4444" if t == "Ngoại sinh" else "#1E40AF" for t in fi_plot["Loại"]]
                fig_fi = go.Figure(go.Bar(x=fi_plot["Importance"], y=fi_plot["Feature"], orientation="h", marker_color=fi_colors, text=fi_plot["Loại"], textposition="outside"))
                fig_fi.update_layout(template="plotly_white", height=300, margin=dict(l=10, r=60, t=10, b=25), xaxis_title="Gain")
                st.plotly_chart(fig_fi, use_container_width=True, config=PLOT_CFG)

    sec_p = RESULTS_DIR / "sector_exog_ablation_by_sector.csv"
    b_p = OPT_RES_DIR / "expB_tech4_classification_summary.csv"
    if sec_p.exists() or b_p.exists():
        c_a, c_b = st.columns(2)
        with c_a:
            if sec_p.exists():
                with st.container(border=True):
                    st.markdown("**Phân loại theo từng ngành (28 vs 36 biến)**")
                    df_s = pd.read_csv(sec_p)
                    if not include_svm:
                        df_s = df_s[df_s["Model"] != "SVM"]
                    st.dataframe(df_s[["Sector", "Model", "Accuracy_NoExog28", "Accuracy_WithExog36", "F1-score_NoExog28", "F1-score_WithExog36", "Delta_F1-score"]].round(4), use_container_width=True, hide_index=True, height=280)
        with c_b:
            if b_p.exists():
                with st.container(border=True):
                    st.markdown("**So sánh Ngày (`1D`) vs Tuần (`5D`)**")
                    df_b = pd.read_csv(b_p)
                    if not include_svm:
                        df_b = df_b[df_b["Model"] != "SVM"]
                    st.dataframe(df_b.round(4), use_container_width=True, hide_index=True, height=280)


# -----------------------------------------------------------------------------
# TAB 5: EDA ĐUÔI DÀY & VJOL 2025
# -----------------------------------------------------------------------------
if page == PAGES[4]:
    st.markdown("#### 1. Tính dừng (ADF) & Hiện tượng Đuôi dày (*Fat Tails*)")
    eda_sym = st.selectbox("Chọn cổ phiếu ngành", list(SECTOR_STOCKS.keys()), format_func=lambda k: SECTOR_STOCKS[k])
    eda_path = DATA_CLEAN_DIR / f"{eda_sym}.csv"
    if not eda_path.exists():
        st.warning(f"Chưa tìm thấy file dữ liệu cục bộ `{eda_path.name}` trong `data/clean/` để vẽ phân tích EDA.")
    else:
        df_e = pd.read_csv(eda_path, parse_dates=["Date"]).sort_values("Date")
        ret_pct = np.log(df_e["Close"] / df_e["Close"].shift(1)).dropna() * 100.0
        mu, sd, kurt = float(ret_pct.mean()), float(ret_pct.std()), float(ret_pct.kurtosis())
        adf_c_p = float(adfuller(df_e["Close"], autolag="AIC")[1])
        adf_r_p = float(adfuller(ret_pct, autolag="AIC")[1])
        extreme_pct = float((ret_pct.abs() > 2.5 * sd).mean() * 100.0)

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("ADF p-value (Giá gốc)", f"{adf_c_p:.4f}", "Không dừng (≥0.05)" if adf_c_p >= 0.05 else "Dừng (<0.05)", delta_color="off")
        e2.metric("ADF p-value (Log-Return)", f"{adf_r_p:.2e}", "Dừng (<0.05)" if adf_r_p < 0.05 else "Không dừng (≥0.05)", delta_color="off")
        e3.metric("Excess Kurtosis", f"{kurt:.3f}", "Đuôi dày (> 0)" if kurt > 0 else "Không có đuôi dày", delta_color="off")
        e4.metric("Phiên cực đoan |r| > 2.5σ", f"{extreme_pct:.2f}%", "Chuẩn: 1.24%", delta_color="off")

        x_grid = np.linspace(ret_pct.min(), ret_pct.max(), 300)
        norm_pdf = (1.0 / (sd * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_grid - mu) / sd) ** 2)

        with st.container(border=True):
            fig_ft = go.Figure()
            fig_ft.add_trace(go.Histogram(x=ret_pct, nbinsx=70, histnorm="probability density", name=f"Thực tế {eda_sym}", marker_color="#1E40AF", opacity=0.65))
            fig_ft.add_trace(go.Scatter(x=x_grid, y=norm_pdf, mode="lines", name="Phân phối Chuẩn", line=dict(color="#F59E0B", width=2.5, dash="dash")))
            fig_ft.add_vrect(x0=ret_pct.min(), x1=-2.5 * sd, fillcolor="#EF4444", opacity=0.10, line_width=0)
            fig_ft.add_vrect(x0=2.5 * sd, x1=ret_pct.max(), fillcolor="#10B981", opacity=0.10, line_width=0)
            fig_ft.update_layout(
                template="plotly_white",
                title=f"Phân phối Log-Return của {eda_sym} (Kurtosis = {kurt:.2f})",
                xaxis_title="Log-Return (%)", yaxis_title="Mật độ xác suất",
                height=385, margin=dict(l=40, r=20, t=45, b=55),
                legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_ft, use_container_width=True, config=PLOT_CFG)

        st.info(
            f"Trên `{eda_sym}`, `Kurtosis = {kurt:.2f}` và có **`{extreme_pct:.2f}%`** phiên vượt `±2.5σ` (mức tham chiếu của phân phối chuẩn là 1.24%). Với dữ liệu đuôi dày nên dùng hàm mất mát bền vững ngoại lai (`Huber` / `SmoothL1`)."
        )

    with st.container(border=True):
        st.markdown("#### 2. Bảng Đầu vào: `28` Nội sinh + `8` Ngoại sinh = `36` Biến")
        feat_table = pd.DataFrame([
            ("Nội sinh (OHLCV)", "Động lượng & Hội tụ (6 biến)", "MACD_norm, MACD_sig_norm, MACD_hist_norm, RSI_14, stoch_k, stoch_d", "Chuẩn hóa chia Close"),
            ("Nội sinh (OHLCV)", "Trung bình trượt (12 biến)", "(Close/SMA_w)-1 và (Close/EMA_w)-1, w ∈ {7,9,10,15,30,90}", "Tỷ lệ không thứ nguyên"),
            ("Nội sinh (OHLCV)", "Tự hồi quy Log-Return (6 biến)", "ret_lag_0 .. ret_lag_5", "Chuỗi lợi suất dừng"),
            ("Nội sinh (OHLCV)", "Biên độ & Thanh khoản (4 biến)", "hl_range, oc_change, vol_ratio, obv_ratio", "Áp lực dòng tiền"),
            ("Ngoại sinh (VN)", "Chỉ số VN-Index (4 biến)", "vni_ret_0, vni_ret_5, vni_rsi_14, vni_sma15_ratio", "Ghép lùi ngày ≤ t"),
            ("Ngoại sinh (FX)", "Tỷ giá USD/VND (1 biến)", "usdvnd_ret", "Ghép lùi từ VND=X"),
            ("Ngoại sinh (Mỹ)", "Vàng, Dầu Brent, S&P 500 (3 biến)", "gold_ret, oil_ret, sp500_ret", "Dịch +1 ngày chống rò rỉ"),
        ], columns=["Nguồn", "Nhóm đặc trưng", "Danh sách biến", "Cơ chế xử lý"])
        st.dataframe(feat_table, use_container_width=True, hide_index=True)

    paper_p = RESULTS_DIR / "paper_benchmark_comparison.csv"
    if paper_p.exists():
        with st.container(border=True):
            st.markdown("#### 3. Đối chiếu Bài báo (*Truong Dinh Tu & Bhagawan Nath, VJOL 2025*)")
            st.dataframe(pd.read_csv(paper_p).round(4), use_container_width=True, hide_index=True)