"""Kiểm chứng mô hình rủi ro 5 phiên trên 7 cổ phiếu, 2017–2026 (học 2 năm, thử 1 năm). Ghi results/risk_5d_walkforward.csv.

    python kiem_chung_rui_ro.py
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import forecast_engine as fe

SYMBOLS = ["VNM", "HPG", "GAS", "HVN", "SSI", "VCB", "STB"]


def main():
    rows, days = [], []
    for sym in SYMBOLS:
        f, xcols = fe.risk_frame(pd.read_csv(fe.DATA_CLEAN_DIR / f"{sym}.csv", parse_dates=["Date"]))
        f = f.dropna().reset_index(drop=True)
        yr = f["Date"].dt.year
        for y in range(2017, 2027):
            tr, te = f[yr.isin([y - 2, y - 1])].iloc[:-fe.MAX_H], f[yr == y]
            if len(tr) < 300:
                continue
            m = fe.risk_fit(tr, xcols)
            v, ret = fe.risk_vol(m, te), te["r5"].values
            lo, hi = fe.risk_band(m, v, 5, "80")
            clo, chi = np.quantile(tr["r5"], fe.RISK_Q["80"])  # khoảng cố định, không theo biến động
            hot = te["rv"].values > tr["rv"].quantile(0.75)
            d = pd.DataFrame({"Mã": sym, "Năm": y, "level": [fe.risk_level(p) for p in fe.risk_pct(m, v)], "abs_ret": np.abs(ret),
                              "in": (ret >= lo) & (ret <= hi), "in_fixed": (ret >= clo) & (ret <= chi),
                              "p_drop": fe.risk_drop_prob(m, v), "drop": ret < np.log(1 - fe.RISK_DROP)})
            days.append(d)
            rows.append({"Mã": sym, "Năm": y, "Sai số mô hình (%)": np.abs(v - te["rv"]).mean() * 100,
                         "Sai số mốc trung bình (%)": np.abs(m["mean_rv"] - te["rv"]).mean() * 100,
                         "AUC phiên biến động mạnh": roc_auc_score(hot, v) if 0 < hot.sum() < len(hot) else np.nan,
                         "Độ phủ khoảng 80% (%)": d["in"].mean() * 100, "Độ phủ khoảng cố định (%)": d["in_fixed"].mean() * 100})
    r, d = pd.DataFrame(rows), pd.concat(days)
    r.to_csv(fe.PROJ_DIR / "results" / "risk_5d_walkforward.csv", index=False)
    auc = r["AUC phiên biến động mạnh"]
    print(r.drop(columns="Năm").groupby("Mã").mean().round(3).to_string())
    print(f"\n{len(r)} cửa sổ | sai số thấp hơn mốc trung bình: {(r.iloc[:, 2] < r.iloc[:, 3]).sum()}/{len(r)} | "
          f"AUC trung bình {auc.mean():.3f}, trên 0,5 ở {(auc > 0.5).sum()}/{auc.notna().sum()}")
    g = d.groupby("level").agg(so_phien=("in", "size"), bien_do_tb=("abs_ret", "mean"), phu_80=("in", "mean"), phu_co_dinh=("in_fixed", "mean"),
                               du_bao_giam_5pct=("p_drop", "mean"), thuc_te_giam_5pct=("drop", "mean"))
    print("\nTheo mức rủi ro dự báo:\n" + g.reindex(["Thấp", "Trung bình", "Cao"]).round(3).to_string())


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
