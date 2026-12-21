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
# 1. CẤU HÌNH TRANG & GIAO DIỆN CHUYÊN NGHIỆP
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

# CSS tối ưu thẩm mỹ Dashboard & bảng điện tử
st.markdown(
    """
<style>
    .hero-banner {
        background: linear-gradient(135deg, #0F2537 0%, #1B4D89 100%);
        padding: 1.05rem 1.45rem;
        border-radius: 12px;
        color: #F8FAFC;
        margin-bottom: 0.85rem;
        border: 1px solid #26425A;
    }
    .hero-title {
        font-size: 1.50rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.01em;
    }
    .hero-sub {
        font-size: 0.90rem;
        color: #CBD5E1;
        margin-top: 0.25rem;
    }
    .ticker-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
        margin-bottom: 0.85rem;
    }
    .ticker-chip {
        flex: 1 1 140px;
        background: #0F172A;
        color: #F8FAFC;
        border-radius: 9px;
        padding: 0.55rem 0.85rem;
        border-left: 4px solid #38BDF8;
        box-shadow: 0 2px 6px rgba(15,23,42,0.12);
    }
    .chip-up { border-left-color: #00C853; }
    .chip-dn { border-left-color: #FF1744; }
    .chip-fl { border-left-color: #FFD600; }
    .chip-sym { font-size: 0.78rem; color: #94A3B8; font-weight: 600; text-transform: uppercase; }
    .chip-price { font-size: 1.15rem; font-weight: 700; margin-top: 2px; }
    .chip-chg-up { font-size: 0.80rem; color: #00E676; font-weight: 600; }
    .chip-chg-dn { font-size: 0.80rem; color: #FF5252; font-weight: 600; }
    .chip-chg-fl { font-size: 0.80rem; color: #FFD600; font-weight: 600; }
    .def-box {
        background: #F1F5F9;
        border-left: 4px solid #1B4D89;
        padding: 0.80rem 1.05rem;
        border-radius: 8px;
        margin-bottom: 0.85rem;
        color: #0F172A;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #1B4D89;
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        box-shadow: 0 1px 4px rgba(15,23,42,0.05);
    }
    .kpi-label { font-size: 0.78rem; color: #64748B; font-weight: 600; }
    .kpi-val { font-size: 1.32rem; font-weight: 700; color: #0F172A; margin-top: 2px; }
    .kpi-sub-up { font-size: 0.82rem; color: #0E7C66; font-weight: 600; }
    .kpi-sub-dn { font-size: 0.82rem; color: #B42318; font-weight: 600; }
    .kpi-sub-fl { font-size: 0.82rem; color: #475569; font-weight: 600; }
    .signal-up {
        background: #E8F5E9; border: 1.5px solid #2E7D32; color: #1B5E20;
        padding: 0.78rem 1rem; border-radius: 10px; font-weight: 700; text-align: center;
    }
    .signal-dn {
        background: #FFEBEE; border: 1.5px solid #C62828; color: #B71C1C;
        padding: 0.78rem 1rem; border-radius: 10px; font-weight: 700; text-align: center;
    }
    .live-badge {
        display: inline-block; padding: 0.16rem 0.62rem; border-radius: 999px;
        font-size: 0.76rem; font-weight: 700;
    }
    .badge-live { background: #064E3B; color: #34D399; border: 1px solid #10B981; }
    .badge-cache { background: #78350F; color: #FDE68A; border: 1px solid #F59E0B; }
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
        status = "Cuối tuần (Thị trường đóng cửa — hiển thị phiên gần nhất)"
    elif 9 * 60 <= hm <= 11 * 60 + 30:
        status = "🟢 Đang giao dịch — Phiên sáng HOSE/HNX"
    elif 11 * 60 + 30 < hm < 13 * 60:
        status = "🟡 Nghỉ trưa (11:30 – 13:00)"
    elif 13 * 60 <= hm <= 14 * 60 + 45:
        status = "🟢 Đang giao dịch — Phiên chiều / ATC"
    else:
        status = "⚪ Ngoài giờ giao dịch (09:00–14:45 ICT) — dữ liệu phiên mới nhất"
    return now_vn.strftime("%H:%M:%S · %d/%m/%Y (UTC+7)"), status


def next_vn_trading_dates(start_date: pd.Timestamp, n_days: int = 5):
    """Sinh n phiên giao dịch kế tiếp (bỏ Thứ 7 & Chủ Nhật)."""
    out = []
    cur = pd.Timestamp(start_date).normalize()
    while len(out) < n_days:
        cur = cur + pd.Timedelta(days=1)
        if cur.weekday() < 5:
            out.append(cur)
    return out


def _fetch_dnse_raw(symbol: str, resolution: str = "15", lookback_days: int = 21):
    """Truy vấn trực tiếp API DNSE hỗ trợ intraday (1, 5, 15, 30, 1H) và daily (1D, 1W)."""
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


@st.cache_data(ttl=20, show_spinner=False)
def fetch_dnse_ohlcv_live(symbol: str, resolution: str = "15", lookback_days: int = 21):
    return _fetch_dnse_raw(symbol, resolution, lookback_days)


@st.cache_data(ttl=45, show_spinner=False)
def fetch_ticker_snapshot(symbols: tuple):
    """Lấy song song giá mới nhất và % thay đổi so với phiên liền trước cho thanh bảng điện tử."""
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
        df_live = _fetch_yahoo_recent_df(ysym, lookback_days=35)
        df = pd.concat([df_loc, df_live], ignore_index=True) if not df_loc.empty else df_live
    except Exception:
        df = df_loc
    if df.empty:
        return df
    df = df.sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df["Close"] = df["Close"].where(df["Close"] > 0).interpolate("linear").ffill().bfill()
    return df


# =============================================================================
# 3. CHỈ BÁO KỸ THUẬT & CÁC ĐƯỜNG ỐNG DỰ BÁO (1D & 1 TUẦN ĐA BƯỚC TRỰC TIẾP)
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
    return rsi.where(loss > 0, np.where(gain > 0, 100.0, 50.0))


def compute_stochastic(high: pd.Series, low: pd.Series, close: pd.Series, k_w: int = 14, d_w: int = 3):
    lmin = low.rolling(k_w, min_periods=k_w).min()
    hmax = high.rolling(k_w, min_periods=k_w).max()
    denom = (hmax - lmin).replace(0.0, np.nan)
    sk = (100.0 * (close - lmin) / denom).fillna(50.0).clip(0.0, 100.0)
    sd = sk.rolling(d_w, min_periods=d_w).mean()
    return sk, sd


@st.cache_data(ttl=300, show_spinner=False)
def load_daily_feature_frame(symbol: str, include_exog: bool = True):
    """Nạp dữ liệu OHLCV ngày mới nhất (ghép cache cục bộ + LIVE DNSE & Yahoo) và tính 28 hoặc 36 đặc trưng."""
    sym = symbol.strip().upper()
    clean_p = DATA_CLEAN_DIR / f"{sym}.csv"
    df_local = pd.read_csv(clean_p, parse_dates=["Date"]) if clean_p.exists() else pd.DataFrame()
    df_live, src = _fetch_dnse_raw(sym, resolution="1D", lookback_days=750 if df_local.empty else 60)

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
        vni_live, _ = _fetch_dnse_raw("VNINDEX", "1D", 60)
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
            # Dịch +1 ngày lịch chống rò rỉ lệch múi giờ Mỹ -> Việt Nam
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
    """
    Dự báo trực tiếp 1 tuần tới (5 phiên giao dịch: t+1 → t+5) KHÔNG RÒ RỈ:
    - XGBoost: Direct Multi-Step (5 mô hình độc lập, mỗi bước h ∈ {1..5} có purge_gap = h).
    - LSTM: Multi-Output (1 mạng dự báo đồng thời 5 bước [r_{t+1}..r_{t+5}], purge_gap = 5).
    - SVM (tùy chọn): Direct SVR 5 bước.
    - Khoảng tin cậy ±1σ & ±1.96σ ước lượng từ sai số phần dư trên tập Validation (mở rộng theo từng bước h).
    - Kèm phân loại xu hướng tuần (t+5) bằng XGBoost Classifier & LSTM Classifier.
    """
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
    # Ghép 15 phiên cuối từ df (không chỉ df_hist!) để chuỗi LSTM đầu vào dự báo tương lai chạm đúng phiên mới nhất
    tail_seq_raw = sc.transform(df[fcols].tail(15).values)
    s_live = tail_seq_raw[np.newaxis, :, :].astype(np.float32)

    lb = 15
    s_va = make_seq(np.vstack([X_tr[-(lb - 1):], X_va]), lb)
    s_te = make_seq(np.vstack([X_va[-(lb - 1):], X_te]), lb)

    # Giới hạn biên độ an toàn tương ứng cơ chế trần/sàn HOSE (±6.8% log mỗi phiên)
    def clip_ret(arr, h):
        return np.clip(arr, -0.068 * h, 0.068 * h)

    # 1. XGBoost Direct Multi-Step (5 mô hình)
    xgb_live_rets = {}
    xgb_te_rets = {}
    xgb_va_rets = {}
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

    # 2. LSTM Multi-Output (1 mạng dự báo đồng thời 5 bước + hiệu chuẩn hệ số co trên Validation)
    Y_tr_5 = df_tr[[f"tgt_ret_{h}" for h in horizons]].values
    Y_va_5 = df_va[[f"tgt_ret_{h}" for h in horizons]].values
    lstm_va_5, lstm_te_5, lstm_live_5 = fit_and_predict_lstm(
        X_tr, Y_tr_5, X_va, Y_va_5, [s_va, s_te, s_live],
        task="regression", out_dim=5, lookback=lb, epochs=18, batch_size=64,
    )
    lstm_va_rets = {}
    lstm_te_rets = {}
    lstm_live_rets = {}
    for h in horizons:
        y_va_h = df_va[f"tgt_ret_{h}"].values
        raw_va_h = lstm_va_5[:, h - 1]
        # Hệ số co α ∈ [0.15, 1.0] tối ưu trên Validation giúp khử dao động nhiễu ở LSTM đa bước
        best_a, best_mae = 1.0, float("inf")
        for a in (0.15, 0.25, 0.40, 0.60, 0.80, 1.0):
            err = float(mean_absolute_error(y_va_h, clip_ret(a * raw_va_h, h)))
            if err < best_mae:
                best_mae, best_a = err, a
        lstm_va_rets[h] = clip_ret(best_a * raw_va_h, h)
        lstm_te_rets[h] = clip_ret(best_a * lstm_te_5[:, h - 1], h)
        lstm_live_rets[h] = float(clip_ret(best_a * lstm_live_5[0, h - 1], h))

    # 3. SVM Direct Multi-Step (tùy chọn đối chứng phụ)
    svm_live_rets = {}
    svm_te_rets = {}
    if include_svm:
        for h in horizons:
            svr = SVR(kernel="rbf", C=0.04, epsilon=0.004 * np.sqrt(h), gamma="scale").fit(X_tr, df_tr[f"tgt_ret_{h}"].values)
            svm_te_rets[h] = clip_ret(svr.predict(X_te), h)
            svm_live_rets[h] = float(clip_ret(svr.predict(X_live), h)[0])

    # 4. Khoảng tin cậy thực nghiệm (±1σ & ±1.96σ) từ độ lệch chuẩn sai số Validation ở từng bước h
    sigma_by_h = {}
    forecast_rows = []
    for h, fdt in zip(horizons, future_dates):
        y_va_h = df_va[f"tgt_ret_{h}"].values
        ens_va_h = 0.5 * (xgb_va_rets[h] + lstm_va_rets[h])
        resid_std = float(np.std(y_va_h - ens_va_h))
        # Bảo vệ tối thiểu theo độ biến động lịch sử ngày * sqrt(h)
        hist_vol_1d = float(df_tr["ret_lag_0"].std())
        sigma_h = max(resid_std, hist_vol_1d * np.sqrt(h) * 0.75)
        sigma_by_h[h] = sigma_h

        p_naive = latest_close
        p_xgb = latest_close * np.exp(xgb_live_rets[h])
        p_lstm = latest_close * np.exp(lstm_live_rets[h])
        if include_svm:
            p_svm = latest_close * np.exp(svm_live_rets[h])
            p_ens = (p_xgb + p_lstm + p_svm) / 3.0
        else:
            p_svm = np.nan
            p_ens = 0.5 * (p_xgb + p_lstm)

        lo_68 = p_ens * np.exp(-sigma_h)
        hi_68 = p_ens * np.exp(sigma_h)
        lo_95 = p_ens * np.exp(-1.96 * sigma_h)
        hi_95 = p_ens * np.exp(1.96 * sigma_h)

        row = {
            "Bước": f"t+{h}",
            "Ngày": f"{VN_WEEKDAYS[fdt.weekday()]} {fdt.strftime('%d/%m/%Y')}",
            "Date": fdt,
            "Naive": p_naive,
            "XGBoost": p_xgb,
            "LSTM": p_lstm,
            "Ensemble": p_ens,
            "Thay đổi (%)": (p_ens / latest_close - 1.0) * 100.0,
            "Lo_68": lo_68,
            "Hi_68": hi_68,
            "Lo_95": lo_95,
            "Hi_95": hi_95,
        }
        if include_svm:
            row["SVM"] = p_svm
        forecast_rows.append(row)

    # 5. Bảng sai số backtest 60 phiên gần nhất cho từng tầm dự báo h=1..5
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

    # 6. Tín hiệu phân loại xu hướng 1 tuần tới (t+5): XGBoost & LSTM Classifier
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

    # Lịch sử 40 phiên gần nhất để nối liền với đường dự báo 5 phiên tới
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


@st.cache_data(ttl=300, show_spinner=False)
def run_4sector_weekly_overview(include_exog: bool):
    """Bảng tổng hợp nhanh dự báo 1 tuần tới (XGBoost Direct t+5) cho cả 4 nhóm ngành trên Dashboard."""
    rows = []
    for sym, label in SECTOR_STOCKS.items():
        feat_ready, fcols, src = load_daily_feature_frame(sym, include_exog=include_exog)
        if len(feat_ready) < 360:
            continue
        df = feat_ready.copy()
        df["tgt_ret_5"] = np.log(df["Close"].shift(-5) / df["Close"])
        df_hist = df.dropna(subset=["tgt_ret_5"]).reset_index(drop=True)
        latest = df.tail(1)
        p_now = float(latest["Close"].iloc[0])
        prev_c = float(df["Close"].iloc[-2]) if len(df) >= 2 else p_now
        chg_1d = (p_now / prev_c - 1.0) * 100.0

        df_tv = df_hist.iloc[-520:].reset_index(drop=True)
        vc = int(len(df_tv) * 0.85)
        df_tr, df_va = df_tv.iloc[: vc - 5], df_tv.iloc[vc:]

        sc = StandardScaler()
        X_tr = sc.fit_transform(df_tr[fcols].values)
        X_va = sc.transform(df_va[fcols].values)
        X_live = sc.transform(latest[fcols].values)

        xr = xgb.XGBRegressor(
            objective="reg:pseudohubererror", n_estimators=150, max_depth=2,
            learning_rate=0.03, min_child_weight=8, subsample=0.75,
            colsample_bytree=0.75, reg_lambda=4.0, early_stopping_rounds=15,
            random_state=SEED, n_jobs=1,
        )
        xr.fit(X_tr, df_tr["tgt_ret_5"].values, eval_set=[(X_va, df_va["tgt_ret_5"].values)], verbose=False)
        r_hat = float(np.clip(xr.predict(X_live)[0], -0.25, 0.25))
        p_t5 = p_now * np.exp(r_hat)

        y_tr_c = (df_tr["tgt_ret_5"].values > 0).astype(int)
        y_va_c = (df_va["tgt_ret_5"].values > 0).astype(int)
        spw = float((y_tr_c == 0).sum()) / max(float((y_tr_c == 1).sum()), 1.0)
        xc = xgb.XGBClassifier(
            n_estimators=150, max_depth=2, learning_rate=0.03,
            min_child_weight=8, subsample=0.75, colsample_bytree=0.75,
            reg_lambda=4.0, scale_pos_weight=spw, early_stopping_rounds=15,
            eval_metric="logloss", random_state=SEED, n_jobs=1,
        )
        xc.fit(X_tr, y_tr_c, eval_set=[(X_va, y_va_c)], verbose=False)
        p_up = float(xc.predict_proba(X_live)[0, 1])

        rows.append({
            "Ngành / Mã": label,
            "Phiên gốc": pd.Timestamp(latest["Date"].iloc[0]).strftime("%d/%m"),
            "Giá hiện tại": p_now,
            "1D (%)": chg_1d,
            "Dự báo 1 tuần (t+5)": p_t5,
            "Kỳ vọng 5D (%)": (p_t5 / p_now - 1.0) * 100.0,
            "Xác suất Tăng": p_up * 100.0,
            "Tín hiệu 1 tuần": "▲ Tăng" if p_up >= 0.50 else "▼ Không tăng",
        })
    return pd.DataFrame(rows)


@st.cache_data(ttl=300, show_spinner=False)
def run_live_regression_pipeline(symbol: str, include_exog: bool, include_svm: bool):
    """Huấn luyện trên cửa sổ 2 năm gần nhất (Hồi quy t+1) & dự báo phiên kế tiếp."""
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
    """Huấn luyện trên cửa sổ 2 năm gần nhất (Phân loại 1D / 5D có Purged Gap)."""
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
    s_va = make_seq(np.vstack([X_tr[-(lb - 1):], X_va]), lb)
    s_te = make_seq(np.vstack([X_va[-(lb - 1):], X_te]), lb)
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


def render_1week_cone_chart(wk_res: dict, include_svm: bool, show_95: bool = True, height: int = 430):
    """Vẽ biểu đồ nối liền lịch sử 40 phiên gần nhất với quỹ đạo dự báo 5 phiên tới (t+1 → t+5) và dải bất định ±1σ / ±1.96σ."""
    hist = wk_res["hist_40"]
    fdf = wk_res["forecast_df"]
    last_dt = wk_res["latest_date"]
    last_c = wk_res["latest_close"]

    hist_x = hist["Date"].dt.strftime("%d/%m").tolist()
    fut_x = [d.strftime("%d/%m") for d in fdf["Date"]]
    anchor_x = [hist_x[-1]] + fut_x

    fig = go.Figure()

    # Dải 95% (±1.96σ)
    if show_95:
        x_band = anchor_x + anchor_x[::-1]
        y_hi95 = [last_c] + fdf["Hi_95"].tolist()
        y_lo95 = [last_c] + fdf["Lo_95"].tolist()
        fig.add_trace(
            go.Scatter(
                x=x_band, y=y_hi95 + y_lo95[::-1],
                fill="toself", fillcolor="rgba(27, 77, 137, 0.10)",
                line=dict(color="rgba(0,0,0,0)"),
                hoverinfo="skip", name="Vùng bất định ±1.96σ (~95%)",
            )
        )

    # Dải 68% (±1σ)
    x_band = anchor_x + anchor_x[::-1]
    y_hi68 = [last_c] + fdf["Hi_68"].tolist()
    y_lo68 = [last_c] + fdf["Lo_68"].tolist()
    fig.add_trace(
        go.Scatter(
            x=x_band, y=y_hi68 + y_lo68[::-1],
            fill="toself", fillcolor="rgba(14, 124, 102, 0.18)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip", name="Vùng bất định ±1σ (~68%)",
        )
    )

    # Lịch sử 40 phiên gần nhất
    fig.add_trace(
        go.Scatter(
            x=hist_x, y=hist["Close"], mode="lines+markers",
            marker=dict(size=3.5), name="Giá lịch sử (40 phiên)",
            line=dict(color="#0F172A", width=2.3),
        )
    )

    # Các đường dự báo 1 tuần tới
    fig.add_trace(go.Scatter(x=anchor_x, y=[last_c] + fdf["Naive"].tolist(), mode="lines", name="Naive Baseline", line=dict(color="#94A3B8", width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=anchor_x, y=[last_c] + fdf["XGBoost"].tolist(), mode="lines+markers", name="XGBoost (Direct 5D)", line=dict(color="#D97706", width=2.2)))
    fig.add_trace(go.Scatter(x=anchor_x, y=[last_c] + fdf["LSTM"].tolist(), mode="lines+markers", name="LSTM (Multi-Output)", line=dict(color="#0E7C66", width=2.2)))
    fig.add_trace(go.Scatter(x=anchor_x, y=[last_c] + fdf["Ensemble"].tolist(), mode="lines+markers", marker=dict(size=7), name="Ensemble (TB)", line=dict(color="#1B4D89", width=2.7)))
    if include_svm and "SVM" in fdf.columns:
        fig.add_trace(go.Scatter(x=anchor_x, y=[last_c] + fdf["SVM"].tolist(), mode="lines+markers", name="SVM (Direct 5D)", line=dict(color="#B42318", width=1.6, dash="dash")))

    # Vạch dọc đánh dấu ranh giới hiện tại -> tương lai
    fig.add_vline(x=len(hist_x) - 1, line_dash="dash", line_color="#475569", line_width=1.4)
    fig.add_annotation(
        x=len(hist_x) - 1, y=1.02, yref="paper",
        text=f"Phiên gốc ({last_dt.strftime('%d/%m')}) → Dự báo 5 phiên",
        showarrow=False, font=dict(size=10.5, color="#334155"),
        bgcolor="#E2E8F0", borderpad=3,
    )

    all_x = hist_x + fut_x
    step = max(1, len(all_x) // 11)
    fig.update_layout(
        title=f"Quỹ đạo Dự báo 1 Tuần Tới ({wk_res['symbol']} · t+1 → t+5 · {wk_res['n_features']} biến)",
        xaxis_title="Ngày giao dịch (loại bỏ Thứ 7 / Chủ Nhật)",
        yaxis_title="Giá đóng cửa",
        hovermode="x unified",
        height=height,
        margin=dict(l=45, r=20, t=55, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1, font=dict(size=10.5)),
        plot_bgcolor="#FFFFFF",
    )
    fig.update_xaxes(type="category", tickmode="array", tickvals=all_x[::step], showgrid=True, gridcolor="#F1F5F9")
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0")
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
    st.markdown("### ⚙️ Bảng điều khiển Hệ thống")
    preset_choice = st.selectbox(
        "Chọn mã cổ phiếu / chỉ số",
        options=list(ALL_PRESET.keys()),
        format_func=lambda k: ALL_PRESET[k],
        index=0,
    )
    custom_sym = st.text_input("Hoặc nhập mã HOSE/HNX bất kỳ (VD: FPT, MWG, ACB)", value="").strip().upper()
    active_symbol = custom_sym if custom_sym else preset_choice

    st.divider()
    st.markdown("#### 🤖 Cấu hình Mô hình Dự báo")
    exog_mode = st.radio(
        "Tập đặc trưng đầu vào",
        ["36 biến (Có biến ngoại sinh)", "28 biến (Chỉ nội sinh OHLCV)"],
        index=0,
    )
    include_exog = exog_mode.startswith("36")
    include_svm = st.checkbox("Hiển thị thêm SVM (đối chứng phụ)", value=False)
    st.caption("Trọng tâm: Baseline (Naive/Majority) · XGBoost · PyTorch LSTM")

    st.divider()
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
    res_label = st.selectbox("Khung thời gian nến", list(res_map.keys()), index=2)
    res_code, lookback_days = res_map[res_label]

    refresh_opt = st.selectbox("Tự động cập nhật Real-time", ["Tắt (Thủ công)", "Mỗi 15 giây", "Mỗi 30 giây", "Mỗi 60 giây"], index=0)
    refresh_sec = {"Tắt (Thủ công)": None, "Mỗi 15 giây": 15, "Mỗi 30 giây": 30, "Mỗi 60 giây": 60}[refresh_opt]

    overlays = st.multiselect("Lớp phủ kỹ thuật", ["EMA 7", "SMA 20", "SMA 60", "Bollinger Bands"], default=["EMA 7", "SMA 20"])
    sub_ind = st.radio("Chỉ báo phụ phía dưới", ["RSI (14)", "MACD (12,26,9)"], horizontal=True)

    st.divider()
    if st.button("🔄 Làm mới toàn bộ dữ liệu Live", width="stretch"):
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
        4 Nhóm ngành (VNM · HPG · GAS · HVN) · 28 Nội sinh vs 36 Ngoại sinh · Rolling 2 năm → 1 năm · {vn_time_str} · {vn_status_str}
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# =============================================================================
# 6. NĂM TAB CHỨC NĂNG TÁCH BIỆT RÕ RÀNG
# =============================================================================
tab_dash, tab_rt, tab_reg, tab_cls, tab_eda = st.tabs([
    "🏠 Dashboard & Dự báo 1 Tuần",
    "📺 Biểu đồ Real-time",
    "📈 Dự báo Giá (Hồi quy)",
    "🧭 Dự báo Xu hướng (Phân loại)",
    "📊 EDA Đuôi dày & VJOL 2025",
])


# -----------------------------------------------------------------------------
# TAB 1: DASHBOARD TỔNG QUAN & DỰ BÁO 1 TUẦN TỚI (t+1 → t+5)
# -----------------------------------------------------------------------------
with tab_dash:
    tape_syms = ("VNINDEX", "VNM", "HPG", "GAS", "HVN")
    snaps = fetch_ticker_snapshot(tape_syms)
    render_ticker_strip(snaps)

    with st.spinner(f"Đang tổng hợp Dashboard và dự báo 1 tuần tới (5 phiên) cho {active_symbol}..."):
        wk_res = run_live_1week_pipeline(active_symbol, include_exog=include_exog, include_svm=include_svm)

    if wk_res is None:
        st.warning(f"Mã `{active_symbol}` chưa đủ dữ liệu lịch sử tối thiểu (~360 phiên) để tạo dự báo 1 tuần tới.")
    else:
        fdf = wk_res["forecast_df"]
        last_t5 = fdf.iloc[-1]
        p_now = wk_res["latest_close"]
        unit = "điểm" if active_symbol in ("VNINDEX", "HNINDEX", "VN30") else "nghìn VNĐ"
        badge_cls = "badge-live" if wk_res["source"] == "LIVE" else "badge-cache"
        badge_txt = "🟢 LIVE DNSE + Yahoo" if wk_res["source"] == "LIVE" else "🟡 Dữ liệu Cache cục bộ"
        st.markdown(
            f'**Mã trọng tâm:** `{active_symbol}` ({ALL_PRESET.get(active_symbol, "Mã tùy chỉnh")}) · '
            f'Phiên gốc: `{wk_res["latest_date"].strftime("%d/%m/%Y")}` · Cửa sổ học: `{wk_res["train_range"]}` · '
            f'**{wk_res["n_features"]} đặc trưng** · <span class="live-badge {badge_cls}">{badge_txt}</span>',
            unsafe_allow_html=True,
        )

        # Hàng 5 KPI nổi bật trên Dashboard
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
            f'<div class="kpi-card" style="border-top-color:#D97706"><div class="kpi-label">XGBoost dự báo t+5</div>'
            f'<div class="kpi-val">{last_t5["XGBoost"]:,.2f}</div>'
            f'<div class="{"kpi-sub-up" if pct_xgb5 >= 0 else "kpi-sub-dn"}">{pct_xgb5:+.2f}% sau 1 tuần</div></div>',
            unsafe_allow_html=True,
        )
        k3.markdown(
            f'<div class="kpi-card" style="border-top-color:#0E7C66"><div class="kpi-label">LSTM dự báo t+5</div>'
            f'<div class="kpi-val">{last_t5["LSTM"]:,.2f}</div>'
            f'<div class="{"kpi-sub-up" if pct_lstm5 >= 0 else "kpi-sub-dn"}">{pct_lstm5:+.2f}% sau 1 tuần</div></div>',
            unsafe_allow_html=True,
        )
        k4.markdown(
            f'<div class="kpi-card" style="border-top-color:{"#2E7D32" if is_up5 else "#C62828"}"><div class="kpi-label">Xu hướng 1 tuần (Đồng thuận)</div>'
            f'<div class="kpi-val">{"▲ TĂNG" if is_up5 else "▼ KHÔNG TĂNG"}</div>'
            f'<div class="{"kpi-sub-up" if is_up5 else "kpi-sub-dn"}">P(Tăng) = {p_up5:.1f}%</div></div>',
            unsafe_allow_html=True,
        )
        k5.markdown(
            f'<div class="kpi-card" style="border-top-color:#64748B"><div class="kpi-label">Vùng giá kỳ vọng ±1σ (t+5)</div>'
            f'<div class="kpi-val">{last_t5["Lo_68"]:,.1f}–{last_t5["Hi_68"]:,.1f}</div>'
            f'<div class="kpi-sub-fl">Ensemble: {last_t5["Ensemble"]:,.2f} ({pct_ens5:+.2f}%)</div></div>',
            unsafe_allow_html=True,
        )

        st.write("")
        c_chart, c_side = st.columns([1.85, 1.0])
        with c_chart:
            st.plotly_chart(render_1week_cone_chart(wk_res, include_svm=include_svm, show_95=True, height=430), width="stretch")
        with c_side:
            g_fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=p_up5,
                    number={"suffix": "%", "valueformat": ".1f"},
                    title={"text": f"Xác suất Tăng 1 tuần ({active_symbol})<br><sub>XGB: {wk_res['p_up_xgb5']*100:.1f}% · LSTM: {wk_res['p_up_lstm5']*100:.1f}%</sub>", "font": {"size": 13}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#0E7C66" if is_up5 else "#B42318"},
                        "steps": [
                            {"range": [0, 50], "color": "#FEE2E2"},
                            {"range": [50, 100], "color": "#DCFCE7"},
                        ],
                        "threshold": {"line": {"color": "#0F172A", "width": 3}, "value": 50},
                    },
                )
            )
            g_fig.update_layout(height=210, margin=dict(l=18, r=18, t=42, b=5))
            st.plotly_chart(g_fig, width="stretch")

            st.markdown("##### 📅 Chi tiết 5 phiên kế tiếp (t+1 → t+5)")
            short_df = fdf[["Ngày", "XGBoost", "LSTM", "Ensemble", "Thay đổi (%)"]].copy()
            short_df["Vùng ±1σ"] = fdf.apply(lambda r: f"{r['Lo_68']:.2f}–{r['Hi_68']:.2f}", axis=1)
            st.dataframe(
                short_df.style.format({"XGBoost": "{:.2f}", "LSTM": "{:.2f}", "Ensemble": "{:.2f}", "Thay đổi (%)": "{:+.2f}%"}),
                width="stretch", hide_index=True, height=215,
            )

        st.caption(
            "⚠️ Lưu ý khoa học: Dự báo 1 tuần tới sử dụng phương pháp Direct Multi-Step (XGBoost) và Multi-Output (LSTM) không cần biết trước biến ngoại sinh tương lai; "
            "dải ±1σ / ±1.96σ được ước lượng từ độ lệch chuẩn sai số phần dư trên tập Validation. Chỉ phục vụ nghiên cứu, không phải khuyến nghị đầu tư."
        )

    st.divider()
    c_ov1, c_ov2 = st.columns([1.55, 1.0])
    with c_ov1:
        st.markdown("#### 🏢 Tổng quan Dự báo 1 Tuần tới trên 4 Nhóm ngành (XGBoost Direct t+5)")
        with st.spinner("Đang cập nhật bảng 4 nhóm ngành..."):
            ov_df = run_4sector_weekly_overview(include_exog=include_exog)
        if not ov_df.empty:
            st.dataframe(
                ov_df.style.format({
                    "Giá hiện tại": "{:,.2f}",
                    "1D (%)": "{:+.2f}%",
                    "Dự báo 1 tuần (t+5)": "{:,.2f}",
                    "Kỳ vọng 5D (%)": "{:+.2f}%",
                    "Xác suất Tăng": "{:.1f}%",
                }),
                width="stretch", hide_index=True,
            )
    with c_ov2:
        st.markdown("#### 🌍 Nhân tố Ngoại sinh Vĩ mô Mới nhất")
        df_mac_d = fetch_macro_snapshot()
        if not df_mac_d.empty:
            st.dataframe(
                df_mac_d.style.format({"Giá trị": "{:,.2f}", "Thay đổi (%)": "{:+.2f}%"}),
                width="stretch", hide_index=True,
            )

    # Biểu đồ tổng hợp thực nghiệm Walk-Forward 2y -> 1y (28 vs 36)
    abl_p = RESULTS_DIR / "sector_exog_ablation_mean.csv"
    if abl_p.exists():
        st.divider()
        st.markdown("#### 📐 Tóm tắt Hiệu năng Thực nghiệm Walk-Forward `2 năm → 1 năm` (Trung bình 4 Nhóm ngành, 2017–2026)")
        df_ab = pd.read_csv(abl_p)
        b_row = df_ab[df_ab["Model"] == "Baseline"].iloc[0]
        m_df = df_ab[df_ab["Model"] != "Baseline"].copy()
        if not include_svm:
            m_df = m_df[m_df["Model"] != "SVM"]

        c_p1, c_p2 = st.columns(2)
        with c_p1:
            fig_m1 = go.Figure()
            fig_m1.add_trace(go.Bar(name="28 Nội sinh", x=m_df["Model"], y=m_df["MAPE (%)_NoExog28"], marker_color="#93C5FD", text=m_df["MAPE (%)_NoExog28"].round(3), textposition="outside"))
            fig_m1.add_trace(go.Bar(name="36 Ngoại sinh", x=m_df["Model"], y=m_df["MAPE (%)_WithExog36"], marker_color="#1B4D89", text=m_df["MAPE (%)_WithExog36"].round(3), textposition="outside"))
            fig_m1.add_hline(y=float(b_row["MAPE (%)_NoExog28"]), line_dash="dash", line_color="#334155", annotation_text=f"Naive: {b_row['MAPE (%)_NoExog28']:.3f}%")
            fig_m1.update_layout(barmode="group", title="Hồi quy — MAPE (%) [Thấp hơn = Tốt]", yaxis_title="MAPE (%)", height=310, margin=dict(l=40, r=20, t=42, b=30), yaxis_range=[0, max(2.1, m_df["MAPE (%)_WithExog36"].max() * 1.25)])
            st.plotly_chart(fig_m1, width="stretch")
        with c_p2:
            fig_m2 = go.Figure()
            fig_m2.add_trace(go.Bar(name="28 Nội sinh", x=m_df["Model"], y=m_df["F1-score_NoExog28"], marker_color="#FDBA74", text=m_df["F1-score_NoExog28"].round(3), textposition="outside"))
            fig_m2.add_trace(go.Bar(name="36 Ngoại sinh", x=m_df["Model"], y=m_df["F1-score_WithExog36"], marker_color="#D97706", text=m_df["F1-score_WithExog36"].round(3), textposition="outside"))
            fig_m2.add_hline(y=float(b_row["F1-score_NoExog28"]), line_dash="dash", line_color="#334155", annotation_text=f"Majority: {b_row['F1-score_NoExog28']:.3f}")
            fig_m2.update_layout(barmode="group", title="Phân loại — F1-score [Cao hơn = Tốt]", yaxis_title="F1-score", height=310, margin=dict(l=40, r=20, t=42, b=30), yaxis_range=[0, 0.65])
            st.plotly_chart(fig_m2, width="stretch")


# -----------------------------------------------------------------------------
# TAB 2: BIỂU ĐỒ CHỨNG KHOÁN REAL-TIME (AUTO-REFRESH FRAGMENT)
# -----------------------------------------------------------------------------
with tab_rt:
    def render_realtime_board():
        col_btn1, col_btn2 = st.columns([5, 1])
        with col_btn2:
            if st.button("🔄 Làm mới nến", width="stretch"):
                fetch_dnse_ohlcv_live.clear()
                fetch_ticker_snapshot.clear()
                fetch_macro_snapshot.clear()

        tape_syms_rt = ("VNINDEX", "VNM", "HPG", "GAS", "HVN")
        snaps_rt = fetch_ticker_snapshot(tape_syms_rt)
        render_ticker_strip(snaps_rt)

        df_rt, src_status = fetch_dnse_ohlcv_live(active_symbol, resolution=res_code, lookback_days=lookback_days)
        if df_rt.empty:
            st.error(f"Không tìm thấy dữ liệu cho mã `{active_symbol}`. Vui lòng kiểm tra lại mã cổ phiếu HOSE/HNX.")
            return

        df_plot = df_rt.tail(180).copy().reset_index(drop=True)
        last_bar = df_plot.iloc[-1]
        prev_bar = df_plot.iloc[-2] if len(df_plot) >= 2 else last_bar
        diff_val = float(last_bar["Close"] - prev_bar["Close"])
        diff_pct = (diff_val / float(prev_bar["Close"]) * 100.0) if prev_bar["Close"] > 0 else 0.0

        badge_cls = "badge-live" if src_status == "LIVE" else "badge-cache"
        badge_txt = "🟢 LIVE DNSE API" if src_status == "LIVE" else "🟡 DỮ LIỆU DỰ PHÒNG CỤC BỘ"
        now_str, _ = get_vn_market_status()
        with col_btn1:
            st.markdown(
                f'**Mã đang theo dõi:** `{active_symbol}` ({ALL_PRESET.get(active_symbol, "Mã tùy chỉnh")}) · '
                f'Khung: `{res_label}` · <span class="live-badge {badge_cls}">{badge_txt}</span> · Cập nhật: `{now_str}`',
                unsafe_allow_html=True,
            )

        m1, m2, m3, m4, m5 = st.columns(5)
        unit = "điểm" if active_symbol in ("VNINDEX", "HNINDEX", "VN30") else "nghìn VNĐ"
        m1.metric(f"Giá hiện tại ({unit})", f"{last_bar['Close']:,.2f}", f"{diff_val:+.2f} ({diff_pct:+.2f}%)")
        m2.metric("Mở cửa nến gần nhất", f"{last_bar['Open']:,.2f}")
        m3.metric("Cao nhất / Thấp nhất", f"{last_bar['High']:,.2f} / {last_bar['Low']:,.2f}")
        m4.metric("Khối lượng nến cuối", f"{int(last_bar['Volume']):,}")
        m5.metric("Biên độ toàn khung", f"{df_plot['Low'].min():,.2f} – {df_plot['High'].max():,.2f}")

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
        vol_colors = ["#00C853" if c >= o else "#FF1744" for c, o in zip(df_plot["Close"], df_plot["Open"])]

        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.035,
            row_heights=[0.60, 0.18, 0.22],
            subplot_titles=(
                f"Biểu đồ Nến Nhật {active_symbol} ({res_label})",
                "Khối lượng giao dịch (Volume)",
                f"Chỉ báo kỹ thuật {sub_ind}",
            ),
        )
        fig.add_trace(
            go.Candlestick(
                x=x_labels, open=df_plot["Open"], high=df_plot["High"],
                low=df_plot["Low"], close=df_plot["Close"],
                increasing_line_color="#00C853", decreasing_line_color="#FF1744",
                increasing_fillcolor="#00C853", decreasing_fillcolor="#FF1744",
                name="OHLC",
            ),
            row=1, col=1,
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
            fig.add_hline(y=70, line_dash="dash", line_color="#FF5252", line_width=1, row=3, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="#00E676", line_width=1, row=3, col=1)
            fig.update_yaxes(range=[0, 100], row=3, col=1)
        else:
            mh_cols = ["#00C853" if v >= 0 else "#FF1744" for v in macd_h]
            fig.add_trace(go.Bar(x=x_labels, y=macd_h, marker_color=mh_cols, name="Histogram", opacity=0.75), row=3, col=1)
            fig.add_trace(go.Scatter(x=x_labels, y=macd_l, mode="lines", name="MACD", line=dict(color="#38BDF8", width=1.4)), row=3, col=1)
            fig.add_trace(go.Scatter(x=x_labels, y=macd_s, mode="lines", name="Signal", line=dict(color="#F59E0B", width=1.4)), row=3, col=1)

        step = max(1, len(x_labels) // 10)
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1220",
            plot_bgcolor="#0F172A",
            height=630,
            margin=dict(l=45, r=20, t=42, b=30),
            xaxis_rangeslider_visible=False,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.015, xanchor="right", x=1, font=dict(size=11)),
        )
        fig.update_xaxes(type="category", tickmode="array", tickvals=x_labels[::step], showgrid=True, gridcolor="rgba(148,163,184,0.12)")
        fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.12)")
        st.plotly_chart(fig, width="stretch")

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("##### 🏢 Bảng giá 4 Nhóm ngành & VN-Index")
            if snaps_rt:
                df_snap = pd.DataFrame(snaps_rt)[["Symbol", "Close", "Change", "Pct", "Volume", "Date"]]
                df_snap.columns = ["Mã", "Giá đóng cửa", "Thay đổi", "Thay đổi (%)", "Khối lượng", "Phiên"]
                st.dataframe(df_snap.style.format({"Giá đóng cửa": "{:,.2f}", "Thay đổi": "{:+.2f}", "Thay đổi (%)": "{:+.2f}%", "Khối lượng": "{:,.0f}"}), width="stretch", hide_index=True)
        with c_right:
            st.markdown("##### 🌍 Biến ngoại sinh Vĩ mô & Liên thị trường")
            df_mac = fetch_macro_snapshot()
            if not df_mac.empty:
                st.dataframe(df_mac.style.format({"Giá trị": "{:,.2f}", "Thay đổi (%)": "{:+.2f}%"}), width="stretch", hide_index=True)

    if refresh_sec is not None:
        @st.fragment(run_every=refresh_sec)
        def _live_frag():
            render_realtime_board()
        _live_frag()
    else:
        render_realtime_board()


# -----------------------------------------------------------------------------
# TAB 3: BÀI TOÁN 1 — DỰ BÁO GIÁ ĐÓNG CỬA (HỒI QUY: t+1 & 1 TUẦN t+1→t+5)
# -----------------------------------------------------------------------------
with tab_reg:
    st.markdown(
        """
<div class="def-box">
    <b>Định nghĩa Bài toán Hồi quy giá đóng cửa (Price Regression):</b>
    Dự báo mức giá liên tục thông qua miền dừng <b>Log-Return</b>
    <code>r_{t→t+h} = ln(P_{t+h} / P_t)</code> rồi quy đổi ngược
    <code>P̂_{t+h} = P_t × exp(r̂_{t→t+h})</code>.
    Hỗ trợ <b>1 phiên (t+1)</b> và <b>1 tuần tới (5 phiên: t+1 → t+5, Direct Multi-Step &amp; Multi-Output, Purged Gap = 5)</b>.
    Đánh giá bằng <b>MAE, RMSE, MAPE (%)</b> đối chứng trực tiếp với <b>Naive Baseline</b> (<code>P̂_{t+h} = P_t</code>).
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
            st.plotly_chart(render_1week_cone_chart(wk_r, include_svm=include_svm, show_95=True, height=450), width="stretch")

            st.markdown("##### Bảng giá dự báo chi tiết 5 phiên giao dịch tới (kèm khoảng tin cậy ±1σ & ±1.96σ)")
            full_wk = wk_r["forecast_df"].copy()
            cols_show = ["Bước", "Ngày", "Naive", "XGBoost", "LSTM"] + (["SVM"] if include_svm else []) + ["Ensemble", "Thay đổi (%)", "Lo_68", "Hi_68", "Lo_95", "Hi_95"]
            full_wk = full_wk[cols_show].rename(columns={
                "Lo_68": "Cận dưới 68%", "Hi_68": "Cận trên 68%",
                "Lo_95": "Cận dưới 95%", "Hi_95": "Cận trên 95%",
            })
            fmt_dict = {c: "{:,.2f}" for c in full_wk.columns if c not in ("Bước", "Ngày", "Thay đổi (%)")}
            fmt_dict["Thay đổi (%)"] = "{:+.2f}%"
            st.dataframe(full_wk.style.format(fmt_dict), width="stretch", hide_index=True)

            st.markdown("##### Kiểm chứng Backtest 60 phiên gần nhất theo từng bước dự báo (`t+1` → `t+5`)")
            bt_df = wk_r["backtest_df"]
            c_bt1, c_bt2 = st.columns([1.2, 1.0])
            with c_bt1:
                st.dataframe(bt_df.style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "MAPE (%)": "{:.3f}%"}), width="stretch", hide_index=True, height=285)
            with c_bt2:
                fig_bt = go.Figure()
                for mn, col_hex in [("Naive", "#94A3B8"), ("XGBoost", "#D97706"), ("LSTM", "#0E7C66"), ("Ensemble", "#1B4D89"), ("SVM", "#B42318")]:
                    sub = bt_df[bt_df["Mô hình"] == mn]
                    if sub.empty:
                        continue
                    fig_bt.add_trace(go.Scatter(x=sub["Tầm dự báo"], y=sub["MAPE (%)"], mode="lines+markers", name=mn, line=dict(color=col_hex, width=2.2, dash="dot" if mn == "Naive" else "solid")))
                fig_bt.update_layout(title="Sai số MAPE (%) tăng theo tầm dự báo h = 1 → 5", yaxis_title="MAPE (%)", height=285, margin=dict(l=40, r=20, t=42, b=30))
                st.plotly_chart(fig_bt, width="stretch")
    else:
        with st.spinner(f"Đang huấn luyện mô hình Hồi quy t+1 cho {active_symbol}..."):
            reg_res = run_live_regression_pipeline(active_symbol, include_exog=include_exog, include_svm=include_svm)

        if reg_res is None:
            st.warning(f"Mã `{active_symbol}` chưa đủ dữ liệu lịch sử tối thiểu (~350 phiên) để chạy mô hình hồi quy.")
        else:
            st.markdown(f"#### Dự báo phiên kế tiếp (`t+1`) cho `{active_symbol}` ({reg_res['n_features']} đặc trưng · Cửa sổ: `{reg_res['train_range']}`)")
            cols_k = st.columns(4 if include_svm else 3)
            p_now = reg_res["live_close"]
            cols_k[0].metric(f"Giá phiên {reg_res['live_date']} (Naive)", f"{p_now:,.2f}", "0.00% (Mốc chuẩn)")
            p_xgb = reg_res["next_preds"]["XGBoost"]
            cols_k[1].metric("Dự báo XGBoost (P̂ t+1)", f"{p_xgb:,.2f}", f"{p_xgb - p_now:+.2f} ({(p_xgb/p_now - 1)*100:+.2f}%)")
            p_lstm = reg_res["next_preds"]["LSTM"]
            cols_k[2].metric("Dự báo LSTM (P̂ t+1)", f"{p_lstm:,.2f}", f"{p_lstm - p_now:+.2f} ({(p_lstm/p_now - 1)*100:+.2f}%)")
            if include_svm:
                p_svm = reg_res["next_preds"]["SVM"]
                cols_k[3].metric("Dự báo SVM (đối chứng phụ)", f"{p_svm:,.2f}", f"{p_svm - p_now:+.2f} ({(p_svm/p_now - 1)*100:+.2f}%)")

            fig_r = go.Figure()
            dates_str = reg_res["dates"].dt.strftime("%Y-%m-%d").tolist()
            fig_r.add_trace(go.Scatter(x=dates_str, y=reg_res["preds_60"]["Actual"], mode="lines", name="Giá thực tế", line=dict(color="#0F172A", width=2.4)))
            fig_r.add_trace(go.Scatter(x=dates_str, y=reg_res["preds_60"]["Naive"], mode="lines", name="Naive Baseline", line=dict(color="#94A3B8", width=1.4, dash="dot")))
            fig_r.add_trace(go.Scatter(x=dates_str, y=reg_res["preds_60"]["XGBoost"], mode="lines", name="XGBoost", line=dict(color="#D97706", width=1.8)))
            fig_r.add_trace(go.Scatter(x=dates_str, y=reg_res["preds_60"]["LSTM"], mode="lines", name="LSTM (PyTorch)", line=dict(color="#0E7C66", width=1.8)))
            if include_svm:
                fig_r.add_trace(go.Scatter(x=dates_str, y=reg_res["preds_60"]["SVM"], mode="lines", name="SVM", line=dict(color="#1B4D89", width=1.5, dash="dash")))
            fig_r.update_layout(
                title=f"Kiểm chứng Hồi quy 60 phiên gần nhất trên {active_symbol} ({reg_res['n_features']} đặc trưng)",
                xaxis_title="Ngày giao dịch", yaxis_title="Giá đóng cửa",
                hovermode="x unified", height=400, margin=dict(l=40, r=20, t=48, b=35),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_r, width="stretch")

            st.markdown("##### Sai số trên 60 phiên kiểm chứng gần nhất")
            st.dataframe(reg_res["metrics_60"].style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "MAPE (%)": "{:.3f}%"}), width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Kết quả Tổng hợp Thực nghiệm Walk-Forward `2 năm → 1 năm` (`2017–2026`, 4 Nhóm ngành)")
    abl_mean_p = RESULTS_DIR / "sector_exog_ablation_mean.csv"
    opt_comp_p = OPT_RES_DIR / "expA_before_vs_after_nb02.csv"
    c1, c2 = st.columns(2)
    with c1:
        if abl_mean_p.exists():
            df_m = pd.read_csv(abl_mean_p)
            if not include_svm:
                df_m = df_m[df_m["Model"] != "SVM"]
            st.markdown("**So sánh 28 Nội sinh vs 36 Ngoại sinh (Chuẩn Rolling 2y → 1y)**")
            show_cols = ["Model", "MAE_NoExog28", "MAE_WithExog36", "RMSE_NoExog28", "RMSE_WithExog36", "MAPE (%)_NoExog28", "MAPE (%)_WithExog36"]
            st.dataframe(df_m[show_cols].round(4), width="stretch", hide_index=True)
    with c2:
        if opt_comp_p.exists():
            df_o = pd.read_csv(opt_comp_p)
            if not include_svm:
                df_o = df_o[df_o["Model"] != "SVM"]
            st.markdown("**Hiệu quả Tối ưu Hồi quy (Tinh gọn đặc trưng + Huber + Pooled LSTM + Ensemble)**")
            show_o = ["Model", "NB02_WithExog_MAPE%", "OPT_WithExog_MAPE%", "Delta_MAPE_WithExog%", "NB02_WithExog_RMSE", "OPT_WithExog_RMSE"]
            st.dataframe(df_o[show_o].round(4), width="stretch", hide_index=True)


# -----------------------------------------------------------------------------
# TAB 4: BÀI TOÁN 2 — DỰ BÁO XU HƯỚNG (PHÂN LOẠI: NGÀY 1D & TUẦN 5D)
# -----------------------------------------------------------------------------
with tab_cls:
    st.markdown(
        """
<div class="def-box">
    <b>Định nghĩa Bài toán Phân loại Xu hướng (Trend Classification):</b>
    Dự báo nhãn nhị phân cho tầm dự báo <b>h phiên</b> (<code>h = 1</code> theo ngày hoặc <code>h = 5</code> theo tuần):<br>
    • <b>Nhãn 1 (Xu hướng Tăng):</b> khi <code>P_{t+h} &gt; P_t</code> (tương đương <code>log-return r_{t→t+h} &gt; 0</code>).<br>
    • <b>Nhãn 0 (Không tăng / Giảm):</b> khi <code>P_{t+h} &le; P_t</code> (tương đương <code>r_{t→t+h} &le; 0</code>).<br>
    Đánh giá bằng <b>Accuracy, F1-score (weighted), F1-Up (lớp Tăng)</b> và đối chứng với <b>Majority Baseline</b> (áp dụng <i>Purged Gap = 5</i> cho khung tuần để chống rò rỉ nhãn chồng lấn).
</div>
""",
        unsafe_allow_html=True,
    )

    horizon_choice = st.radio(
        "Chọn tầm dự báo xu hướng",
        ["Theo Tuần (5 phiên — t+5, lọc nhiễu vi mô ngày)", "Theo Ngày (1 phiên — t+1, bám sát bài báo VJOL 2025)"],
        horizontal=True,
    )
    horizon = 5 if horizon_choice.startswith("Theo Tuần") else 1
    h_text = "tuần tới (5 phiên — t+5)" if horizon == 5 else "phiên kế tiếp (t+1)"

    with st.spinner(f"Đang huấn luyện mô hình Phân loại ({h_text}) cho {active_symbol}..."):
        cls_res = run_live_classification_pipeline(active_symbol, include_exog=include_exog, horizon=horizon, include_svm=include_svm)

    if cls_res is None:
        st.warning(f"Mã `{active_symbol}` chưa đủ lịch sử phiên để chạy mô hình phân loại.")
    else:
        st.markdown(f"#### 1. Tín hiệu Xu hướng dự báo cho {h_text} — `{active_symbol}` ({cls_res['n_features']} biến · Phiên gốc `{cls_res['live_date']}`)")
        sig_models = ["XGBoost", "LSTM"] + (["SVM"] if include_svm else [])
        s_cols = st.columns(len(sig_models))
        for idx, m_name in enumerate(sig_models):
            info = cls_res["next_signals"][m_name]
            prob = info["prob_up"] * 100.0
            is_up = info["pred"] == 1
            with s_cols[idx]:
                cls_css = "signal-up" if is_up else "signal-dn"
                lbl = "▲ XU HƯỚNG TĂNG (Nhãn 1)" if is_up else "▼ KHÔNG TĂNG / GIẢM (Nhãn 0)"
                st.markdown(f'<div class="{cls_css}">{m_name}<br>{lbl}</div>', unsafe_allow_html=True)
                g_fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=prob,
                        number={"suffix": "%", "valueformat": ".1f"},
                        title={"text": f"Xác suất Tăng P(Up) · Ngưỡng {info['thr']:.2f}", "font": {"size": 12}},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#0E7C66" if is_up else "#B42318"},
                            "steps": [
                                {"range": [0, info["thr"] * 100], "color": "#FEE2E2"},
                                {"range": [info["thr"] * 100, 100], "color": "#DCFCE7"},
                            ],
                            "threshold": {"line": {"color": "#0F172A", "width": 3}, "value": info["thr"] * 100},
                        },
                    )
                )
                g_fig.update_layout(height=215, margin=dict(l=18, r=18, t=38, b=10))
                st.plotly_chart(g_fig, width="stretch")

        c_m, c_fi = st.columns([1.05, 1.35])
        with c_m:
            st.markdown(f"##### Hiệu năng kiểm chứng 60 phiên gần nhất ({h_text})")
            st.dataframe(cls_res["metrics_60"].style.format({"Accuracy": "{:.4f}", "F1-score": "{:.4f}", "F1-Up": "{:.4f}"}), width="stretch", hide_index=True)
        with c_fi:
            st.markdown(f"##### Top 12 Đặc trưng đóng góp mạnh nhất (XGBoost Classifier — `{active_symbol}`)")
            fi_plot = cls_res["fi_df"].iloc[::-1]
            fi_colors = ["#B42318" if t == "Ngoại sinh" else "#1B4D89" for t in fi_plot["Loại"]]
            fig_fi = go.Figure(go.Bar(x=fi_plot["Importance"], y=fi_plot["Feature"], orientation="h", marker_color=fi_colors, text=fi_plot["Loại"], textposition="outside"))
            fig_fi.update_layout(height=310, margin=dict(l=10, r=60, t=10, b=25), xaxis_title="Mức đóng góp (Gain)")
            st.plotly_chart(fig_fi, width="stretch")

    st.divider()
    st.markdown("#### 2. Đối chứng Toàn diện Walk-Forward `2 năm → 1 năm`: 28 vs 36 Ngoại sinh & Ngày (`1D`) vs Tuần (`5D`)")
    c_a, c_b = st.columns(2)
    with c_a:
        sec_p = RESULTS_DIR / "sector_exog_ablation_by_sector.csv"
        if sec_p.exists():
            st.markdown("**Phân loại theo từng nhóm ngành (28 Nội sinh vs 36 Ngoại sinh)**")
            df_s = pd.read_csv(sec_p)
            if not include_svm:
                df_s = df_s[df_s["Model"] != "SVM"]
            st.dataframe(
                df_s[["Sector", "Model", "Accuracy_NoExog28", "Accuracy_WithExog36", "F1-score_NoExog28", "F1-score_WithExog36", "Delta_F1-score"]].round(4),
                width="stretch", hide_index=True, height=300,
            )
    with c_b:
        b_p = OPT_RES_DIR / "expB_tech4_classification_summary.csv"
        if b_p.exists():
            st.markdown("**So sánh Theo Ngày (`1D`), Theo Tuần (`5D`) & Lọc Tin cậy (Purged Walk-Forward)**")
            df_b = pd.read_csv(b_p)
            if not include_svm:
                df_b = df_b[df_b["Model"] != "SVM"]
            st.dataframe(df_b.round(4), width="stretch", hide_index=True, height=300)


# -----------------------------------------------------------------------------
# TAB 5: EDA ĐUÔI DÀY (FAT TAILS), BẢNG 28+8=36 BIẾN & ĐỐI CHIẾU VJOL 2025
# -----------------------------------------------------------------------------
with tab_eda:
    st.markdown("#### 1. Phân tích Tính dừng (ADF) & Hiện tượng Đuôi dày / Đuôi dài (*Fat Tails / Heavy Tails*)")
    eda_sym = st.selectbox("Chọn cổ phiếu ngành để phân tích phân phối Log-Return", list(SECTOR_STOCKS.keys()), format_func=lambda k: SECTOR_STOCKS[k])
    df_e = pd.read_csv(DATA_CLEAN_DIR / f"{eda_sym}.csv", parse_dates=["Date"]).sort_values("Date")
    ret_pct = np.log(df_e["Close"] / df_e["Close"].shift(1)).dropna() * 100.0
    mu, sd, kurt = float(ret_pct.mean()), float(ret_pct.std()), float(ret_pct.kurtosis())
    adf_c_p = float(adfuller(df_e["Close"], autolag="AIC")[1])
    adf_r_p = float(adfuller(ret_pct, autolag="AIC")[1])
    extreme_pct = float((ret_pct.abs() > 2.5 * sd).mean() * 100.0)

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("ADF p-value (Giá gốc)", f"{adf_c_p:.4f}", "Không dừng (>0.05)", delta_color="inverse")
    e2.metric("ADF p-value (Log-Return)", f"{adf_r_p:.2e}", "Dừng chặt (<0.05)")
    e3.metric("Hệ số nhọn (Excess Kurtosis)", f"{kurt:.3f}", "Đuôi dày (> 0)")
    e4.metric("Tỷ lệ phiên cực đoan |r| > 2.5σ", f"{extreme_pct:.2f}%", "Chuẩn lý thuyết: 1.24%", delta_color="off")

    x_grid = np.linspace(ret_pct.min(), ret_pct.max(), 300)
    norm_pdf = (1.0 / (sd * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_grid - mu) / sd) ** 2)

    fig_ft = go.Figure()
    fig_ft.add_trace(go.Histogram(x=ret_pct, nbinsx=70, histnorm="probability density", name=f"Phân phối thực tế {eda_sym}", marker_color="#1B4D89", opacity=0.65))
    fig_ft.add_trace(go.Scatter(x=x_grid, y=norm_pdf, mode="lines", name="Phân phối Chuẩn lý thuyết (Kurtosis = 0)", line=dict(color="#D97706", width=2.5, dash="dash")))
    fig_ft.add_vrect(x0=ret_pct.min(), x1=-2.5 * sd, fillcolor="#FF1744", opacity=0.12, line_width=0, annotation_text="Vùng đuôi giảm mạnh", annotation_position="top left")
    fig_ft.add_vrect(x0=2.5 * sd, x1=ret_pct.max(), fillcolor="#00C853", opacity=0.12, line_width=0, annotation_text="Vùng đuôi tăng mạnh", annotation_position="top right")
    fig_ft.update_layout(
        title=f"So sánh Phân phối Log-Return thực tế của {eda_sym} với Phân phối Chuẩn (Kurtosis = {kurt:.2f})",
        xaxis_title="Log-Return hàng ngày (%)", yaxis_title="Mật độ xác suất",
        height=390, margin=dict(l=40, r=20, t=45, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_ft, width="stretch")

    st.info(
        f"**Ý nghĩa của hiện tượng Đuôi dày / Đuôi dài (*Fat Tails*):** Phân phối chuẩn có `Excess Kurtosis = 0` và chỉ có `1.24%` quan sát vượt ngoài `±2.5σ`. "
        f"Trên `{eda_sym}`, `Kurtosis = {kurt:.2f}` và có tới **`{extreme_pct:.2f}%`** phiên vượt `±2.5σ`. Điều này chứng tỏ các phiên biến động sốc (tăng trần/giảm sàn, tin vĩ mô, COVID-19) xảy ra thường xuyên hơn nhiều so với giả định phân phối chuẩn, đòi hỏi mô hình phi tuyến (`XGBoost`, `LSTM`) và hàm mất mát bền vững ngoại lai (`SmoothL1` / `Huber`)."
    )

    st.divider()
    st.markdown("#### 2. Bảng Liệt kê Minh bạch Toàn bộ Đầu vào: `28` Biến Nội sinh + `8` Biến Ngoại sinh = `36` Biến")
    feat_table = pd.DataFrame([
        ("Nội sinh (OHLCV)", "Động lượng & Hội tụ (6 biến)", "MACD_norm, MACD_sig_norm, MACD_hist_norm, RSI_14, stoch_k, stoch_d", "Chuẩn hóa chia Close; bắt quá mua/quá bán & đảo chiều"),
        ("Nội sinh (OHLCV)", "Trung bình trượt đa khung (12 biến)", "(Close/SMA_w)-1 và (Close/EMA_w)-1 với w ∈ {7, 9, 10, 15, 30, 90}", "Tỷ lệ không thứ nguyên bất biến theo thang giá qua 10 năm"),
        ("Nội sinh (OHLCV)", "Tự hồi quy Log-Return (6 biến)", "ret_lag_0, ret_lag_1, ret_lag_2, ret_lag_3, ret_lag_4, ret_lag_5", "Chuỗi lợi suất dừng r_t = ln(P_t / P_{t-1})"),
        ("Nội sinh (OHLCV)", "Biên độ nến & Thanh khoản (4 biến)", "hl_range, oc_change, vol_ratio, obv_ratio", "Đo biên độ trong phiên và áp lực dòng tiền khối lượng"),
        ("Ngoại sinh (Thị trường VN)", "Chỉ số VN-Index (4 biến)", "vni_ret_0, vni_ret_5, vni_rsi_14, vni_sma15_ratio", "Ghép lùi theo ngày ≤ t (cùng múi giờ HOSE UTC+7)"),
        ("Ngoại sinh (Ngoại hối)", "Tỷ giá USD/VND (1 biến)", "usdvnd_ret", "Ghép lùi theo ngày ≤ t từ chuỗi VND=X"),
        ("Ngoại sinh (Quốc tế Mỹ)", "Vàng, Dầu Brent, S&P 500 (3 biến)", "gold_ret (GC=F), oil_ret (BZ=F), sp500_ret (^GSPC)", "Dịch +1 ngày lịch trước merge_asof backward (us_date < vn_date)"),
    ], columns=["Nguồn", "Nhóm đặc trưng", "Danh sách biến cụ thể", "Cơ chế xử lý & chống rò rỉ"])
    st.dataframe(feat_table, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### 3. Đối chiếu Trực tiếp với Bài báo Tham chiếu (*Truong Dinh Tu & Bhagawan Nath, VJOL 2025*)")
    paper_p = RESULTS_DIR / "paper_benchmark_comparison.csv"
    if paper_p.exists():
        df_p = pd.read_csv(paper_p)
        st.dataframe(df_p.round(4), width="stretch", hide_index=True)
        st.caption("Nhờ dự báo qua miền dừng Log-Return, sai số MAPE giảm hơn 10 lần (từ 16.4–17.0% xuống 1.31–1.80%). Việc chuẩn hóa StandardScaler riêng trong từng cửa sổ Train loại bỏ rò rỉ phân phối tương lai, cho F1-score trung thực quanh 0.50–0.53 (vượt xa Majority Baseline ~0.37).")
