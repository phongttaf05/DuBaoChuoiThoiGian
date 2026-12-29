"""Lõi dự báo dùng chung cho app.py và cap_nhat_hang_ngay.py (không phụ thuộc Streamlit).

Quy trình:
- Mỗi ngày: lấy nến ngày ĐÃ ĐÓNG CỬA, dự báo bằng mô hình đã lưu trong models/.
- Mỗi RETRAIN_EVERY phiên giao dịch: huấn luyện lại rồi lưu mô hình mới.
- Mỗi dự báo được ghi một lần vào live/forecast_log.sqlite và tự chấm khi đến hạn.
- Rủi ro 5 phiên (get_risk) là mô hình riêng, rất nhẹ, tính lại mỗi lần gọi nên không cần lưu.
"""
import copy
import datetime
import json
import os
import sqlite3
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
torch.set_num_threads(2)

PROJ_DIR = Path(__file__).resolve().parent
DATA_CLEAN_DIR = PROJ_DIR / "data" / "clean"
DATA_MACRO_DIR = PROJ_DIR / "data" / "macro"
MODEL_DIR = PROJ_DIR / "models"
LOG_DB = PROJ_DIR / "live" / "forecast_log.sqlite"

SECTOR_STOCKS = {
    "VNM": "Sữa – Tiêu dùng (VNM)",
    "HPG": "Sắt thép (HPG)",
    "GAS": "Dầu khí (GAS)",
    "HVN": "Hàng không (HVN)",
}
INDEX_SYMBOLS = ("VNINDEX", "HNX", "HNINDEX", "VN30", "UPCOM")
MACRO_INFO = {
    "GOLD": ("GC=F", "Giá Vàng (USD/oz)"),
    "BRENT_OIL": ("BZ=F", "Dầu thô Brent (USD/thùng)"),
    "SP500": ("%5EGSPC", "Chỉ số S&P 500 (Mỹ)"),
    "USDVND": ("VND=X", "Tỷ giá USD/VND"),
}
MACRO_RET_COLS = {"USDVND": "usdvnd_ret", "GOLD": "gold_ret", "BRENT_OIL": "oil_ret", "SP500": "sp500_ret"}
MA_WINDOWS = [7, 9, 10, 15, 30, 90]
EXOG_COLS = ["vni_ret_0", "vni_ret_5", "vni_rsi_14", "vni_sma15_ratio", "usdvnd_ret", "gold_ret", "oil_ret", "sp500_ret"]

HORIZONS = [1, 2, 3, 4, 5]
CLS_HORIZONS = [1, 5]
MAX_H = 5
LOOKBACK = 15
TRAIN_SESSIONS = 500      # ~2 năm, giống cửa sổ huấn luyện của notebook
TEST_SESSIONS = 60
MIN_SESSIONS = 360
RETRAIN_EVERY = 5         # số phiên giao dịch giữa hai lần huấn luyện
HISTORY_DAYS = 1200       # đủ cho Train + Test + khởi tạo SMA_90
MARKET_CLOSE = datetime.time(15, 0)
RISK_EVAL = 250           # số phiên kiểm chứng mô hình rủi ro (~1 năm)
RISK_MIN_TRAIN = 250
RISK_DROP = 0.05          # ngưỡng "giảm mạnh" sau 5 phiên
BUNDLE_VERSION = 1        # tăng khi đổi đặc trưng / cách huấn luyện để buộc train lại

_train_locks: dict = {}
_locks_guard = threading.Lock()


class ForecastError(RuntimeError):
    """Không thể dự báo; nội dung lỗi hiển thị được cho người dùng."""


# =============================================================================
# 1. DỮ LIỆU
# =============================================================================
def vn_now() -> datetime.datetime:
    return (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=7)).replace(tzinfo=None)


def _http_json(url: str, timeout: float):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_dnse(symbol: str, resolution: str, lookback_days: int) -> pd.DataFrame:
    sym = symbol.strip().upper()
    kind = "index" if sym in INDEX_SYMBOLS else "stock"
    api_sym = "HNX" if sym == "HNINDEX" else sym
    now_ts = int(time.time())
    p = _http_json(
        f"https://services.entrade.com.vn/chart-api/v2/ohlcs/{kind}"
        f"?from={now_ts - int(lookback_days) * 86400}&to={now_ts + 86400}&symbol={api_sym}&resolution={resolution}",
        timeout=8,
    )
    if not p.get("t"):
        raise ValueError(f"DNSE không có dữ liệu cho {sym}")
    dt = pd.to_datetime(p["t"], unit="s", utc=True).tz_convert("Asia/Ho_Chi_Minh").tz_localize(None)
    df = pd.DataFrame({"Datetime": dt})
    for col, key in [("Open", "o"), ("High", "h"), ("Low", "l"), ("Close", "c"), ("Volume", "v")]:
        df[col] = pd.to_numeric(pd.Series(p[key]), errors="coerce")
    df["Volume"] = df["Volume"].fillna(0.0)
    return df.dropna(subset=["Close"]).sort_values("Datetime").reset_index(drop=True)


def fetch_yahoo(ysym: str, lookback_days: int) -> pd.DataFrame:
    now_ts = int(time.time())
    res = _http_json(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ysym}"
        f"?period1={now_ts - lookback_days * 86400}&period2={now_ts + 86400}&interval=1d",
        timeout=6,
    )["chart"]["result"][0]
    # Ngày phải lấy theo múi giờ của sàn: nến VND=X mở lúc 0h London, tức 23h UTC hôm trước vào mùa hè.
    tz = res["meta"].get("exchangeTimezoneName") or "UTC"
    dates = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(tz).normalize().tz_localize(None)
    df = pd.DataFrame({"Date": dates, "Close": pd.to_numeric(pd.Series(res["indicators"]["quote"][0]["close"]), errors="coerce")})
    df = df.dropna(subset=["Close"]).drop_duplicates("Date", keep="last").sort_values("Date")
    return df.reset_index(drop=True)


def _local_macro(key: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_MACRO_DIR / f"{key}.csv", parse_dates=["Date"])
    if key == "USDVND":  # file cục bộ cắt ngày theo UTC: các dòng mùa hè bị lùi một ngày
        london = (df["Date"] + pd.Timedelta(hours=23)).dt.tz_localize("UTC").dt.tz_convert("Europe/London")
        df["Date"] = df["Date"].where(london.dt.hour != 0, df["Date"] + pd.Timedelta(days=1))
    return df[["Date", "Close"]].drop_duplicates("Date", keep="last").sort_values("Date").reset_index(drop=True)


_shared_cache: dict = {}


def _shared(key: str, loader, ttl: float = 300):
    """Cache ngắn trong tiến trình cho chuỗi dùng chung (VN-Index, vĩ mô) giữa các mã."""
    hit = _shared_cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    val = loader()
    _shared_cache[key] = (time.time(), val)
    return val


def clear_price_cache():
    _shared_cache.clear()


def load_macro(key: str):
    def _load():
        try:
            return fetch_yahoo(MACRO_INFO[key][0], HISTORY_DAYS), True
        except Exception:
            return _local_macro(key), False
    df, live = _shared(f"macro:{key}", _load)
    return df.copy(), live


def _load_daily_ohlcv(sym: str):
    """Nến ngày từ MỘT nguồn duy nhất.

    Giá điều chỉnh thay đổi hồi tố sau mỗi lần chia cổ tức, nên không ghép file cục bộ với dữ liệu live.
    """
    try:
        return fetch_dnse(sym, "1D", HISTORY_DAYS).rename(columns={"Datetime": "Date"}), True
    except Exception:
        path = DATA_CLEAN_DIR / f"{sym}.csv"
        if not path.exists():
            raise ForecastError(f"Không lấy được dữ liệu cho mã {sym}. Kiểm tra lại mã hoặc kết nối mạng.")
        return pd.read_csv(path, parse_dates=["Date"]), False


def load_closed_daily(symbol: str, now: datetime.datetime = None):
    """Nến ngày đã đóng cửa. Nến hôm nay chỉ được dùng từ 15:00 giờ Việt Nam."""
    now = now or vn_now()
    df, live = _load_daily_ohlcv(symbol)
    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
    df = df.drop_duplicates("Date", keep="last").sort_values("Date").reset_index(drop=True)
    last_closed = pd.Timestamp(now.date()) - pd.Timedelta(days=0 if now.time() >= MARKET_CLOSE else 1)
    df = df[df["Date"] <= last_closed].reset_index(drop=True)
    for col in ["Open", "High", "Low"]:
        df[col] = df[col].where(df[col] > 0, df["Close"])
    df["Volume"] = df["Volume"].fillna(0.0).clip(lower=0.0)
    df["High"] = df[["Open", "High", "Low", "Close"]].max(axis=1)
    df["Low"] = df[["Open", "High", "Low", "Close"]].min(axis=1)
    return df, live


def next_vn_trading_dates(start_date, n_days: int = 5):
    """Ngày giao dịch dự kiến (bỏ cuối tuần và lễ dương lịch; chưa gồm Tết và ngày nghỉ bù)."""
    out, cur = [], pd.Timestamp(start_date).normalize()
    while len(out) < n_days:
        cur += pd.Timedelta(days=1)
        if cur.day_of_week < 5 and (cur.month, cur.day) not in {(1, 1), (4, 30), (5, 1), (9, 2)}:
            out.append(cur)
    return out


# =============================================================================
# 2. ĐẶC TRƯNG
# =============================================================================
def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    macd = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    sig = macd.ewm(span=signal, adjust=False).mean()
    return macd, sig, macd - sig


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(window, min_periods=window).mean()
    loss = (-delta).clip(lower=0.0).rolling(window, min_periods=window).mean()
    rsi = 100.0 - 100.0 / (1.0 + gain / loss.replace(0.0, np.nan))
    return rsi.where(loss > 0, np.where(gain > 0, 100.0, 50.0)).where(loss.notna())


def compute_stochastic(high, low, close, k_w: int = 14, d_w: int = 3):
    lmin = low.rolling(k_w, min_periods=k_w).min()
    hmax = high.rolling(k_w, min_periods=k_w).max()
    sk = (100.0 * (close - lmin) / (hmax - lmin).replace(0.0, np.nan)).fillna(50.0).clip(0.0, 100.0)
    return sk, sk.rolling(d_w, min_periods=d_w).mean()


def build_feature_frame(symbol: str, include_exog: bool, now: datetime.datetime = None):
    """Trả về (bảng đặc trưng, tên cột, danh sách nguồn đang phải dùng bản dự phòng)."""
    sym = symbol.strip().upper()
    feat, live = load_closed_daily(sym, now)
    fallback = [] if live else [sym]
    c, h, l, o, v = feat["Close"], feat["High"], feat["Low"], feat["Open"], feat["Volume"]

    macd, macd_sig, macd_hist = compute_macd(c)
    feat["MACD_norm"], feat["MACD_sig_norm"], feat["MACD_hist_norm"] = macd / c, macd_sig / c, macd_hist / c
    feat["RSI_14"] = compute_rsi(c)
    feat["stoch_k"], feat["stoch_d"] = compute_stochastic(h, l, c)
    cols = ["MACD_norm", "MACD_sig_norm", "MACD_hist_norm", "RSI_14", "stoch_k", "stoch_d"]
    for w in MA_WINDOWS:
        feat[f"SMA_{w}_ratio"] = c / c.rolling(w, min_periods=w).mean() - 1.0
        feat[f"EMA_{w}_ratio"] = c / c.ewm(span=w, adjust=False).mean() - 1.0
        cols += [f"SMA_{w}_ratio", f"EMA_{w}_ratio"]
    log_ret = np.log(c / c.shift(1))
    for lag in range(6):
        feat[f"ret_lag_{lag}"] = log_ret.shift(lag)
        cols.append(f"ret_lag_{lag}")
    feat["hl_range"] = (h - l) / c
    feat["oc_change"] = (c - o) / o
    vol_ma20 = v.rolling(20, min_periods=20).mean()
    feat["vol_ratio"] = v / (vol_ma20 + 1e-8)
    obv = (np.sign(c.diff().fillna(0.0)) * v).cumsum()
    feat["obv_ratio"] = obv.diff(5) / (vol_ma20 * 5.0 + 1e-8)
    cols += ["hl_range", "oc_change", "vol_ratio", "obv_ratio"]

    if include_exog:
        with ThreadPoolExecutor(max_workers=5) as ex:
            f_vni = ex.submit(_shared, "vnindex", lambda: _load_daily_ohlcv("VNINDEX"))
            f_mac = {k: ex.submit(load_macro, k) for k in MACRO_RET_COLS}
            vni, vni_live = f_vni.result()
            macros = {k: f.result() for k, f in f_mac.items()}
        if not vni_live:
            fallback.append("VNINDEX")
        vni = vni[["Date", "Close"]].copy()
        vni["Date"] = pd.to_datetime(vni["Date"]).dt.normalize()
        vni = vni.drop_duplicates("Date", keep="last").sort_values("Date")
        vc = vni["Close"]
        vni["vni_ret_0"] = np.log(vc / vc.shift(1))
        vni["vni_ret_5"] = np.log(vc / vc.shift(5))
        vni["vni_rsi_14"] = compute_rsi(vc)
        vni["vni_sma15_ratio"] = vc / vc.rolling(15, min_periods=15).mean() - 1.0
        feat = pd.merge_asof(feat, vni.drop(columns="Close"), on="Date", direction="backward")
        for key, col in MACRO_RET_COLS.items():
            mdf, m_live = macros[key]
            if not m_live:
                fallback.append(key)
            mdf[col] = np.log(mdf["Close"] / mdf["Close"].shift(1))
            # Cả 4 chuỗi (kể cả USD/VND) chốt sau 15:00 Việt Nam nên chỉ dùng được từ ngày hôm sau.
            mdf["Date"] = mdf["Date"] + pd.Timedelta(days=1)
            feat = pd.merge_asof(feat, mdf[["Date", col]], on="Date", direction="backward")
        cols += EXOG_COLS

    feat = feat.replace([np.inf, -np.inf], np.nan).dropna(subset=cols).reset_index(drop=True)
    for k in HORIZONS:
        feat[f"tgt_close_{k}"] = feat["Close"].shift(-k)
        feat[f"tgt_ret_{k}"] = np.log(feat[f"tgt_close_{k}"] / feat["Close"])
    return feat, cols, fallback


# =============================================================================
# 3. HUẤN LUYỆN
# =============================================================================
class FastStockLSTM(nn.Module):
    def __init__(self, input_size: int, out_dim: int = 1, hidden_size: int = 24, dropout: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(input_size)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, out_dim)

    def forward(self, x):
        out, _ = self.lstm(self.norm(x))
        return self.fc(self.drop(out[:, -1, :]))


def _seqs(X_all: np.ndarray, rows: np.ndarray) -> torch.Tensor:
    """Chuỗi LOOKBACK phiên liền kề kết thúc tại từng dòng (rows >= LOOKBACK - 1)."""
    return torch.from_numpy(np.stack([X_all[i - LOOKBACK + 1: i + 1] for i in rows]).astype(np.float32))


def _fit_lstm(S_tr, Y_tr, S_va, Y_va, classification: bool, epochs: int = 18):
    torch.manual_seed(SEED)
    Y_tr, Y_va = (torch.from_numpy(np.asarray(y, dtype=np.float32)) for y in (Y_tr, Y_va))
    model = FastStockLSTM(S_tr.shape[2], out_dim=Y_tr.shape[1])
    if classification:
        pos = Y_tr.sum(0)
        criterion = nn.BCEWithLogitsLoss(pos_weight=(len(Y_tr) - pos) / pos.clamp(min=1.0))
    else:
        criterion = nn.HuberLoss(delta=0.02)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-3)
    loader = DataLoader(TensorDataset(S_tr, Y_tr), batch_size=64, shuffle=False)
    best, best_state, no_imp = float("inf"), copy.deepcopy(model.state_dict()), 0
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            criterion(model(xb), yb).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(criterion(model(S_va), Y_va))
        if vl < best - 1e-6:
            best, best_state, no_imp = vl, copy.deepcopy(model.state_dict()), 0
        else:
            no_imp += 1
            if no_imp >= 4:
                break
    model.load_state_dict(best_state)
    return model.eval()


def _lstm_out(model, S) -> np.ndarray:
    with torch.no_grad():
        return model(S).numpy()


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def _clip_ret(r, h: int):
    return np.clip(r, -0.068 * h, 0.068 * h)


def _best_threshold(y, p) -> float:
    best_t, best_f1 = 0.50, -1.0
    for t in np.round(np.arange(0.42, 0.59, 0.02), 2):
        pred = (p >= t).astype(int)
        if 0.15 <= pred.mean() <= 0.85:
            s = f1_score(y, pred, average="weighted", zero_division=0)
            if s > best_f1:
                best_f1, best_t = s, float(t)
    return best_t


def _fit_models(df: pd.DataFrame, cols: list, end: int) -> dict:
    """Huấn luyện trên tối đa TRAIN_SESSIONS dòng [start, end); 15% cuối là Validation, cách Train MAX_H phiên."""
    start = max(LOOKBACK - 1, end - TRAIN_SESSIONS)
    cut = start + int((end - start) * 0.85)
    tr, va = np.arange(start, cut - MAX_H), np.arange(cut, end)
    sc = StandardScaler().fit(df[cols].values[tr])
    X = sc.transform(df[cols].values)
    R = df[[f"tgt_ret_{h}" for h in HORIZONS]].values
    m = {"scaler": sc, "reg": {}, "cls": {}, "importance": {},
         "train_from": df["Date"].iloc[tr[0]], "train_to": df["Date"].iloc[va[-1]]}
    S_tr, S_va = _seqs(X, tr), _seqs(X, va)

    # --- Hồi quy log-return t+1..t+5 ---
    m["lstm_reg"] = _fit_lstm(S_tr, R[tr], S_va, R[va], classification=False)
    raw_va = _lstm_out(m["lstm_reg"], S_va)
    for i, h in enumerate(HORIZONS):
        x = xgb.XGBRegressor(
            objective="reg:pseudohubererror", n_estimators=180, max_depth=2, learning_rate=0.03,
            min_child_weight=8, subsample=0.75, colsample_bytree=0.75, reg_alpha=0.1, reg_lambda=4.0,
            early_stopping_rounds=18, random_state=SEED, n_jobs=1,
        ).fit(X[tr], R[tr, i], eval_set=[(X[va], R[va, i])], verbose=False)
        svr = SVR(kernel="rbf", C=0.04, epsilon=0.004 * np.sqrt(h), gamma="scale").fit(X[tr], R[tr, i])
        shrink = min((0.15, 0.25, 0.40, 0.60, 0.80, 1.0),
                     key=lambda a: mean_absolute_error(R[va, i], _clip_ret(a * raw_va[:, i], h)))
        m["reg"][h] = {"xgb": x, "svr": svr, "shrink": shrink}

    # --- Phân loại Tăng / Không tăng cho t+1 và t+5 ---
    Yc = (R[:, [h - 1 for h in CLS_HORIZONS]] > 0).astype(int)
    if min(Yc[tr].sum(0).min(), (1 - Yc[tr]).sum(0).min()) < 20:
        raise ForecastError("Mã này gần như không biến động trong giai đoạn huấn luyện nên không thể dự báo xu hướng.")
    m["lstm_cls"] = _fit_lstm(S_tr, Yc[tr], S_va, Yc[va], classification=True, epochs=15)
    p_lstm_va = _sigmoid(_lstm_out(m["lstm_cls"], S_va))
    for j, h in enumerate(CLS_HORIZONS):
        y_tr, y_va = Yc[tr, j], Yc[va, j]
        x = xgb.XGBClassifier(
            n_estimators=180, max_depth=2, learning_rate=0.03, min_child_weight=8, subsample=0.75,
            colsample_bytree=0.75, reg_alpha=0.2, reg_lambda=4.0, eval_metric="logloss",
            scale_pos_weight=float((y_tr == 0).sum() / (y_tr == 1).sum()),
            early_stopping_rounds=18, random_state=SEED, n_jobs=1,
        ).fit(X[tr], y_tr, eval_set=[(X[va], y_va)], verbose=False)
        svc = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=SEED).fit(X[tr], y_tr)
        m["cls"][h] = {
            "xgb": x, "svc": svc, "majority": int(y_tr.mean() > 0.5),
            "thr": {"XGBoost": _best_threshold(y_va, x.predict_proba(X[va])[:, 1]),
                    "LSTM": _best_threshold(y_va, p_lstm_va[:, j]), "SVM": 0.50, "Ensemble": 0.50},
        }
        m["importance"][h] = dict(zip(cols, map(float, x.feature_importances_)))
    return m


def _predict(m: dict, df: pd.DataFrame, cols: list, rows: np.ndarray):
    """Trả về (log-return[mô hình][h], xác suất tăng[mô hình][h]) cho các dòng rows."""
    first = rows[0] - LOOKBACK + 1
    X = m["scaler"].transform(df[cols].values[first: rows[-1] + 1])
    idx = rows - first
    S = _seqs(X, idx)
    raw_r, raw_c = _lstm_out(m["lstm_reg"], S), _lstm_out(m["lstm_cls"], S)
    ret = {k: {} for k in ("XGBoost", "LSTM", "SVM")}
    prob = {k: {} for k in ("XGBoost", "LSTM", "SVM", "Ensemble")}
    for i, h in enumerate(HORIZONS):
        r = m["reg"][h]
        ret["XGBoost"][h] = _clip_ret(r["xgb"].predict(X[idx]), h)
        ret["LSTM"][h] = _clip_ret(r["shrink"] * raw_r[:, i], h)
        ret["SVM"][h] = _clip_ret(r["svr"].predict(X[idx]), h)
    for j, h in enumerate(CLS_HORIZONS):
        prob["XGBoost"][h] = m["cls"][h]["xgb"].predict_proba(X[idx])[:, 1]
        prob["LSTM"][h] = _sigmoid(raw_c[:, j])
        prob["SVM"][h] = _sigmoid(m["cls"][h]["svc"].decision_function(X[idx]))  # điểm số, không phải xác suất
        prob["Ensemble"][h] = 0.5 * (prob["XGBoost"][h] + prob["LSTM"][h])
    return ret, prob


def ensemble_ret(ret: dict, h: int, include_svm: bool):
    keys = ("XGBoost", "LSTM", "SVM") if include_svm else ("XGBoost", "LSTM")
    return sum(ret[k][h] for k in keys) / len(keys)


def _evaluate(df: pd.DataFrame, cols: list, n_labeled: int) -> dict:
    """Kiểm chứng trên TEST_SESSIONS phiên cuối bằng mô hình CHỈ học dữ liệu trước đó (cách MAX_H phiên)."""
    rows = np.arange(n_labeled - TEST_SESSIONS, n_labeled)
    m = _fit_models(df, cols, rows[0] - MAX_H)
    ret, prob = _predict(m, df, cols, rows)
    cur = df["Close"].values[rows]
    reg_rows = []
    for h in HORIZONS:
        true = df[f"tgt_close_{h}"].values[rows]
        preds = {"Naive": np.zeros(len(rows)), "XGBoost": ret["XGBoost"][h], "LSTM": ret["LSTM"][h],
                 "Ensemble": ensemble_ret(ret, h, False), "SVM": ret["SVM"][h], "Ensemble+SVM": ensemble_ret(ret, h, True)}
        for name, r in preds.items():
            p = cur * np.exp(r)
            reg_rows.append({
                "Tầm dự báo": f"t+{h}", "Mô hình": name, "MAE": float(mean_absolute_error(true, p)),
                "RMSE": float(np.sqrt(mean_squared_error(true, p))), "MAPE (%)": float(np.mean(np.abs(true - p) / true) * 100),
            })
    cls_rows = []
    for h in CLS_HORIZONS:
        y = (df[f"tgt_ret_{h}"].values[rows] > 0).astype(int)
        c = m["cls"][h]
        preds = {"Baseline": np.full(len(y), c["majority"])}
        preds.update({k: (prob[k][h] >= c["thr"][k]).astype(int) for k in prob})
        for name, p in preds.items():
            cls_rows.append({
                "h": h, "Mô hình": name, "Accuracy": float(accuracy_score(y, p)),
                "F1-score": float(f1_score(y, p, average="weighted", zero_division=0)),
                "F1-Up": float(f1_score(y, p, zero_division=0)),
            })
    t1 = {"Actual": df["tgt_close_1"].values[rows], "Naive": cur}
    t1.update({k: cur * np.exp(ret[k][1]) for k in ret})
    return {"reg": pd.DataFrame(reg_rows), "cls": pd.DataFrame(cls_rows), "dates": df["Date"].iloc[rows].reset_index(drop=True), "t1": t1}


def reliability(acc: float, base: float, h: int, n: int = TEST_SESSIONS):
    """Xếp mức tin cậy. Nhãn h phiên chồng lấn nên chỉ có khoảng n/h quan sát độc lập."""
    if acc <= base:
        return "bad", "Chưa đáng tin: thua hoặc chỉ bằng cách đoán theo số đông"
    margin = 1.64 * np.sqrt(max(base * (1 - base), 0.01) / (n / h))
    if acc - base < margin:
        return "weak", "Chưa đủ bằng chứng: chênh lệch có thể do may rủi"
    return "ok", "Tốt hơn đoán theo số đông trong 60 phiên kiểm chứng"


# =============================================================================
# 4. LƯU MÔ HÌNH & LỊCH HUẤN LUYỆN LẠI
# =============================================================================
def config_name(include_exog: bool) -> str:
    return "36" if include_exog else "28"


def _bundle_path(sym: str, include_exog: bool) -> Path:
    return MODEL_DIR / f"{sym}_{config_name(include_exog)}.joblib"


def load_bundle(sym: str, include_exog: bool, cols: list = None):
    """Mô hình đã lưu, hoặc None nếu chưa có / không còn tương thích. (joblib = pickle: chỉ nạp file do app tạo.)"""
    path = _bundle_path(sym, include_exog)
    if not path.exists():
        return None
    try:
        b = joblib.load(path)
        ok = b["version"] == BUNDLE_VERSION and (cols is None or b["cols"] == cols)
        return b if ok else None
    except Exception:  # khác phiên bản thư viện hoặc file hỏng: train lại
        return None


def train_bundle(sym: str, include_exog: bool, df: pd.DataFrame, cols: list) -> dict:
    n_labeled = len(df) - MAX_H
    bundle = {
        "version": BUNDLE_VERSION, "cols": cols, "trained_at": vn_now(), "data_to": df["Date"].iloc[-1],
        "evaluation": _evaluate(df, cols, n_labeled), "models": _fit_models(df, cols, n_labeled),
    }
    MODEL_DIR.mkdir(exist_ok=True)
    path = _bundle_path(sym, include_exog)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    joblib.dump(bundle, tmp)
    os.replace(tmp, path)
    return bundle


def sessions_since(bundle: dict, df: pd.DataFrame) -> int:
    return int((df["Date"] > bundle["data_to"]).sum())


def get_forecast(symbol: str, include_exog: bool = True, allow_train: bool = True, force_train: bool = False,
                 now: datetime.datetime = None):
    """Dự báo từ phiên đã đóng gần nhất. Trả về None khi chưa có mô hình mà allow_train=False."""
    sym = symbol.strip().upper()
    if not sym.isalnum():
        raise ForecastError("Mã không hợp lệ.")
    if not allow_train and load_bundle(sym, include_exog) is None:
        return None
    df, cols, fallback = build_feature_frame(sym, include_exog, now)
    if len(df) < MIN_SESSIONS:
        raise ForecastError(f"Mã {sym} mới có {len(df)} phiên đủ chỉ báo, cần ít nhất {MIN_SESSIONS} phiên để dự báo.")

    with _locks_guard:
        lock = _train_locks.setdefault((sym, include_exog), threading.Lock())
    with lock:  # hai phiên trình duyệt cùng mở một mã thì chỉ huấn luyện một lần
        bundle = load_bundle(sym, include_exog, cols)
        # Không train lại bằng dữ liệu dự phòng (có thể đã cũ) khi đang có mô hình dùng được.
        due = bundle is None or (not fallback and sessions_since(bundle, df) >= RETRAIN_EVERY)
        trained_now = False
        if force_train or (due and allow_train):
            bundle, trained_now = train_bundle(sym, include_exog, df, cols), True
    if bundle is None:
        return None

    m = bundle["models"]
    ret, prob = _predict(m, df, cols, np.array([len(df) - 1]))
    age = sessions_since(bundle, df)
    res = {
        "symbol": sym, "config": config_name(include_exog), "n_features": len(cols), "fallback": fallback,
        "latest_date": df["Date"].iloc[-1], "latest_close": float(df["Close"].iloc[-1]),
        "hist_40": df[["Date", "Close"]].tail(40).reset_index(drop=True),
        "future_dates": next_vn_trading_dates(df["Date"].iloc[-1]),
        "ret": {k: {h: float(v[0]) for h, v in d.items()} for k, d in ret.items()},
        "prob": {k: {h: float(v[0]) for h, v in d.items()} for k, d in prob.items()},
        "thr": {h: m["cls"][h]["thr"] for h in CLS_HORIZONS}, "majority": {h: m["cls"][h]["majority"] for h in CLS_HORIZONS},
        "importance": m["importance"], "evaluation": bundle["evaluation"],
        "trained_at": bundle["trained_at"], "train_from": m["train_from"], "train_to": m["train_to"], "data_to": bundle["data_to"],
        "sessions_since_train": age, "sessions_to_retrain": max(0, RETRAIN_EVERY - age), "trained_now": trained_now,
    }
    # Chỉ ghi nhật ký khi mọi nguồn đều live, để điểm số phản ánh đúng dự báo thực tế.
    resolve_log(sym, df)
    if not fallback:
        write_log(res)
    return res


# =============================================================================
# 5. RỦI RO 5 PHIÊN (mức biến động, không phải chiều tăng giảm)
# =============================================================================
RISK_Q = {"80": (0.10, 0.90), "95": (0.025, 0.975)}
_VOL_EPS = 0.002


def risk_frame(df: pd.DataFrame):
    """Biến đầu vào kiểu HAR: biến động 1, 5, 22 phiên (từ biên độ cao–thấp và từ log-return), tất cả tính đến hết phiên t."""
    r = np.log(df["Close"] / df["Close"].shift(1))
    hl2 = np.log(df["High"] / df["Low"]) ** 2 / (4 * np.log(2))
    f = pd.DataFrame({"Date": df["Date"], "x0": 1.0})
    for name, v in (("x1", np.sqrt(hl2)), ("x2", np.sqrt(hl2.rolling(5).mean())), ("x3", np.sqrt(hl2.rolling(22).mean())),
                    ("x4", r.abs().rolling(5).mean()), ("x5", r.abs().rolling(22).mean())):
        f[name] = np.log(v + _VOL_EPS)
    xcols = [c for c in f if c != "Date"]
    fut = pd.concat([r.shift(-k) for k in HORIZONS], axis=1)
    f["rv"] = np.sqrt((fut ** 2).mean(axis=1, skipna=False))  # biến động thực tế mỗi phiên trong 5 phiên tới
    for k in HORIZONS:
        f[f"r{k}"] = np.log(df["Close"].shift(-k) / df["Close"])
    f = f.replace([np.inf, -np.inf], np.nan).dropna(subset=xcols).reset_index(drop=True)
    return f, xcols


def risk_fit(tr: pd.DataFrame, xcols: list) -> dict:
    """Hồi quy log biến động; khoảng giá lấy từ phân vị của (log-return / biến động dự báo) trên chính tập học."""
    b = np.linalg.lstsq(tr[xcols].values, np.log(tr["rv"].values + _VOL_EPS), rcond=None)[0]
    m = {"b": b, "xcols": xcols}
    p = risk_vol(m, tr)
    m["z"] = {h: np.sort(tr[f"r{h}"].values / p) for h in HORIZONS}
    m["train_vol"], m["mean_rv"] = np.sort(p), float(tr["rv"].mean())
    return m


def risk_vol(m: dict, rows: pd.DataFrame) -> np.ndarray:
    return np.maximum(np.exp(rows[m["xcols"]].values @ m["b"]) - _VOL_EPS, 1e-4)


def risk_band(m: dict, vol, h: int, name: str):
    lo, hi = np.quantile(m["z"][h], RISK_Q[name])
    return vol * lo, vol * hi


def risk_drop_prob(m: dict, vol):
    """Khả năng giá sau 5 phiên thấp hơn hiện tại trên RISK_DROP."""
    return np.searchsorted(m["z"][MAX_H], np.log(1 - RISK_DROP) / np.asarray(vol), side="right") / len(m["z"][MAX_H])


def risk_pct(m: dict, vol):
    """Tỷ lệ số phiên trong tập học có mức biến động dự báo thấp hơn hiện tại."""
    return np.searchsorted(m["train_vol"], vol, side="right") / len(m["train_vol"])


def risk_level(pct: float) -> str:
    return "Cao" if pct >= 0.8 else ("Trung bình" if pct >= 0.4 else "Thấp")


def _risk_evaluate(f: pd.DataFrame, xcols: list, n_lab: int, step: int = 20):
    """Kiểm chứng cuốn chiếu: mỗi khối 20 phiên dùng mô hình chỉ học các phiên đã biết đủ kết quả trước khối đó."""
    out = []
    for s in range(max(RISK_MIN_TRAIN + MAX_H, n_lab - RISK_EVAL), n_lab, step):
        tr, te = f.iloc[max(0, s - MAX_H - TRAIN_SESSIONS): s - MAX_H], f.iloc[s: min(s + step, n_lab)]
        m = risk_fit(tr, xcols)
        v = risk_vol(m, te)
        lo, hi = risk_band(m, v, MAX_H, "80")
        out.append(pd.DataFrame({"Date": te["Date"], "vol": v, "rv": te["rv"], "const": m["mean_rv"], "ret": te[f"r{MAX_H}"],
                                 "lo": lo, "hi": hi, "pct": risk_pct(m, v), "p_drop": risk_drop_prob(m, v)}))
    return pd.concat(out, ignore_index=True) if out else None


def get_risk(symbol: str, now: datetime.datetime = None) -> dict:
    sym = symbol.strip().upper()
    if not sym.isalnum():
        raise ForecastError("Mã không hợp lệ.")
    df, live = load_closed_daily(sym, now)
    f, xcols = risk_frame(df)
    n_lab = len(f) - MAX_H
    if n_lab < RISK_MIN_TRAIN:
        raise ForecastError(f"Mã {sym} mới có {max(len(f), 0)} phiên đủ dữ liệu, cần ít nhất {RISK_MIN_TRAIN + MAX_H} phiên để ước lượng rủi ro.")
    tr = f.iloc[max(0, n_lab - TRAIN_SESSIONS): n_lab]
    if (tr["rv"] == 0).mean() > 0.2:
        raise ForecastError(f"Mã {sym} gần như không giao dịch nên không ước lượng được rủi ro.")
    m = risk_fit(tr, xcols)
    vol = float(risk_vol(m, f.iloc[[-1]])[0])
    pct = float(risk_pct(m, vol))
    res = {
        "symbol": sym, "live": live, "latest_date": df["Date"].iloc[-1], "latest_close": float(df["Close"].iloc[-1]),
        "vol": vol, "usual_vol": float(np.median(m["train_vol"])), "pct": pct, "level": risk_level(pct), "p_drop": float(risk_drop_prob(m, vol)),
        "bands": {n: {h: tuple(map(float, risk_band(m, vol, h, n))) for h in HORIZONS} for n in RISK_Q},
        "hist_40": df[["Date", "Close"]].tail(40).reset_index(drop=True),
        "future_dates": next_vn_trading_dates(df["Date"].iloc[-1]), "history": _risk_evaluate(f, xcols, n_lab),
    }
    resolve_risk_log(sym, df)
    if live:
        write_risk_log(res)
    return res


def risk_check(res: dict):
    """Kết quả kiểm chứng của riêng mã này: (đạt hay không, sai số mô hình, sai số mốc trung bình, tỷ lệ nằm trong khoảng 80%, số phiên)."""
    e = res["history"]
    if e is None or len(e) < 60:
        return None
    err, base = float((e["vol"] - e["rv"]).abs().mean()), float((e["const"] - e["rv"]).abs().mean())
    cover = float(e["ret"].between(e["lo"], e["hi"]).mean())
    return {"ok": err < base and 0.70 <= cover <= 0.90, "err": err, "base": base, "cover": cover, "n": len(e)}


# =============================================================================
# 6. NHẬT KÝ DỰ BÁO THẬT
# =============================================================================
def _db():
    LOG_DB.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(LOG_DB, timeout=15)
    con.execute(
        """CREATE TABLE IF NOT EXISTS forecasts(
            symbol TEXT, config TEXT, origin_date TEXT, horizon INTEGER, model TEXT,
            prob_up REAL, threshold REAL, pred_up INTEGER, pred_ret REAL,
            model_data_to TEXT, made_at TEXT, target_date TEXT, actual_ret REAL,
            PRIMARY KEY(symbol, config, origin_date, horizon, model))"""
    )
    con.execute(
        """CREATE TABLE IF NOT EXISTS risk_forecasts(
            symbol TEXT, origin_date TEXT, vol REAL, level TEXT, lo80 REAL, hi80 REAL, p_drop REAL,
            made_at TEXT, target_date TEXT, actual_ret REAL, actual_vol REAL,
            PRIMARY KEY(symbol, origin_date))"""
    )
    return con


def write_log(res: dict):
    """Ghi dự báo; dự báo đầu tiên của mỗi phiên gốc được giữ nguyên, không ghi đè."""
    rows, base = [], (res["symbol"], res["config"], res["latest_date"].strftime("%Y-%m-%d"))
    tail = (res["data_to"].strftime("%Y-%m-%d"), vn_now().strftime("%Y-%m-%d %H:%M"))
    for h in CLS_HORIZONS:
        rows.append(base + (h, "Baseline", None, None, res["majority"][h], 0.0) + tail)
        for name in ("XGBoost", "LSTM", "Ensemble", "SVM"):
            p, t = res["prob"][name][h], res["thr"][h][name]
            r = ensemble_ret(res["ret"], h, False) if name == "Ensemble" else res["ret"][name][h]
            rows.append(base + (h, name, p, t, int(p >= t), r) + tail)
    con = _db()
    try:
        with con:
            con.executemany(
                "INSERT OR IGNORE INTO forecasts(symbol,config,origin_date,horizon,model,prob_up,threshold,pred_up,pred_ret,"
                "model_data_to,made_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)", rows)
    finally:
        con.close()


def resolve_log(sym: str, df: pd.DataFrame):
    """Chấm các dự báo đã đến hạn theo phiên giao dịch thực tế (nên đúng cả khi nghỉ Tết).

    Lợi suất tính lại từ chuỗi giá hiện tại nên không sai lệch khi giá được điều chỉnh cổ tức.
    """
    pos = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(df["Date"])}
    close = df["Close"].values
    con = _db()
    try:
        with con:
            due = con.execute("SELECT DISTINCT origin_date, horizon FROM forecasts WHERE symbol=? AND actual_ret IS NULL", (sym,)).fetchall()
            for origin, h in due:
                i = pos.get(origin)
                if i is not None and i + h < len(df):
                    con.execute(
                        "UPDATE forecasts SET actual_ret=?, target_date=? WHERE symbol=? AND origin_date=? AND horizon=? AND actual_ret IS NULL",
                        (float(np.log(close[i + h] / close[i])), df["Date"].iloc[i + h].strftime("%Y-%m-%d"), sym, origin, h))
    finally:
        con.close()


def read_log() -> pd.DataFrame:
    con = _db()
    try:
        return pd.read_sql_query("SELECT * FROM forecasts ORDER BY origin_date DESC, symbol, horizon, model", con)
    finally:
        con.close()


def log_summary(log: pd.DataFrame) -> pd.DataFrame:
    """Số lần đúng của từng mô hình trên các dự báo đã đến hạn."""
    done = log.dropna(subset=["actual_ret"]).copy()
    if done.empty:
        return pd.DataFrame(columns=["horizon", "model", "n", "correct"])
    done["correct"] = (done["pred_up"] == (done["actual_ret"] > 0).astype(int)).astype(int)
    return done.groupby(["horizon", "model"])["correct"].agg(n="size", correct="sum").reset_index()


def write_risk_log(res: dict):
    """Ghi dự báo rủi ro; giống nhật ký xu hướng, dự báo đầu tiên của mỗi phiên gốc được giữ nguyên."""
    lo, hi = res["bands"]["80"][MAX_H]
    con = _db()
    try:
        with con:
            con.execute(
                "INSERT OR IGNORE INTO risk_forecasts(symbol,origin_date,vol,level,lo80,hi80,p_drop,made_at) VALUES(?,?,?,?,?,?,?,?)",
                (res["symbol"], res["latest_date"].strftime("%Y-%m-%d"), res["vol"], res["level"], lo, hi, res["p_drop"],
                 vn_now().strftime("%Y-%m-%d %H:%M")))
    finally:
        con.close()


def resolve_risk_log(sym: str, df: pd.DataFrame):
    pos = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(df["Date"])}
    logc = np.log(df["Close"].values)
    con = _db()
    try:
        with con:
            for (origin,) in con.execute("SELECT origin_date FROM risk_forecasts WHERE symbol=? AND actual_ret IS NULL", (sym,)).fetchall():
                i = pos.get(origin)
                if i is not None and i + MAX_H < len(df):
                    path = np.diff(logc[i: i + MAX_H + 1])
                    con.execute("UPDATE risk_forecasts SET actual_ret=?, actual_vol=?, target_date=? WHERE symbol=? AND origin_date=?",
                                (float(path.sum()), float(np.sqrt((path ** 2).mean())), df["Date"].iloc[i + MAX_H].strftime("%Y-%m-%d"), sym, origin))
    finally:
        con.close()


def read_risk_log() -> pd.DataFrame:
    con = _db()
    try:
        return pd.read_sql_query("SELECT * FROM risk_forecasts ORDER BY origin_date DESC, symbol", con)
    finally:
        con.close()
