"""Chạy mỗi ngày sau 15:00: dự báo, ghi nhật ký, chấm dự báo cũ và train lại khi đủ 5 phiên.

    python cap_nhat_hang_ngay.py                  # 4 mã ngành
    python cap_nhat_hang_ngay.py --ma FPT MWG     # mã khác
    python cap_nhat_hang_ngay.py --train-lai      # buộc train lại ngay
"""
import argparse
import sys

import numpy as np

import forecast_engine as fe


def main() -> int:
    ap = argparse.ArgumentParser(description="Cập nhật dự báo hằng ngày")
    ap.add_argument("--ma", nargs="+", default=list(fe.SECTOR_STOCKS), help="Danh sách mã")
    ap.add_argument("--28-bien", dest="no_exog", action="store_true", help="Dùng 28 biến nội sinh thay vì 36 biến")
    ap.add_argument("--train-lai", action="store_true", help="Train lại ngay, không chờ đủ 5 phiên")
    args = ap.parse_args()

    failed = 0
    for sym in args.ma:
        try:
            r = fe.get_forecast(sym, include_exog=not args.no_exog, force_train=args.train_lai)
        except Exception as e:  # một mã lỗi không được làm dừng các mã còn lại
            failed += 1
            print(f"{sym}: LỖI - {e}", flush=True)
            continue
        try:
            k = fe.get_risk(sym)
            risk = f", rủi ro {k['level'].lower()} (khoảng 80%: {np.exp(k['bands']['80'][5][0]) - 1:+.1%} đến {np.exp(k['bands']['80'][5][1]) - 1:+.1%})"
        except Exception as e:
            failed += 1
            risk = f", rủi ro: LỖI - {e}"
        state = "vừa train lại" if r["trained_now"] else f"còn {r['sessions_to_retrain']} phiên nữa train lại"
        note = f" | KHÔNG ghi nhật ký, đang dùng dữ liệu dự phòng: {', '.join(r['fallback'])}" if r["fallback"] else ""
        print(f"{r['symbol']}: phiên gốc {r['latest_date']:%d/%m/%Y}, khả năng tăng sau 5 phiên "
              f"{r['prob']['Ensemble'][5]:.1%}{risk} ({state}){note}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
