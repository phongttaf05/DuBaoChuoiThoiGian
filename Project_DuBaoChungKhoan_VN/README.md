# Dự báo và So sánh Mô hình Học máy – Học sâu (SVM, XGBoost, LSTM) trên Chuỗi thời gian Chứng khoán Việt Nam theo Nhóm ngành

Dự án nghiên cứu thực nghiệm bài toán dự báo chuỗi thời gian tài chính trên thị trường chứng khoán Việt Nam theo hai nhiệm vụ song song (**Hồi quy giá đóng cửa** và **Phân loại xu hướng tăng/giảm**), sử dụng cơ chế phân chia dữ liệu theo bước nhảy (**Rolling Window Walk-Forward: `2 năm huấn luyện → 1 năm dự báo`**, giai đoạn kiểm thử `2017–2026`).

Trọng tâm thực nghiệm của dự án là đánh giá đối chứng (**Ablation Study**) trên **Tập dữ liệu mới gồm 4 nhóm ngành kinh tế đặc trưng (`VNM` – Sữa/Tiêu dùng, `HPG` – Sắt thép, `GAS` – Dầu khí, `HVN` – Hàng không)** giữa hai cấu hình:
1. **Không bao gồm biến ngoại sinh (`28` đặc trưng nội sinh):** chỉ khai thác các chỉ báo kỹ thuật, độ trễ lợi suất và chỉ số khối lượng suy ra từ dữ liệu `OHLCV` nội tại.
2. **Có bao gồm biến ngoại sinh (`36` đặc trưng đa biến):** bổ sung `8` đặc trưng vĩ mô – liên thị trường (`VN-Index`, `Tỷ giá USD/VND`, `Giá Vàng thế giới`, `Giá Dầu thô Brent`, `Chỉ số S&P 500`) với cơ chế căn chỉnh lệch múi giờ nghiêm ngặt nhằm loại bỏ hoàn toàn hiện tượng rò rỉ thông tin tương lai (*look-ahead bias*).

Kết quả đồng thời được đặt trong phép đối chiếu với tập dữ liệu tham chiếu gồm 7 chuỗi từ nghiên cứu của *Truong Dinh Tu & Bhagawan Nath (2025)*.

---

## Cấu trúc Thư mục Dự án

```text
Project_DuBaoChungKhoan_VN/
├── README.md                                  # Tổng quan dự án và hướng dẫn tái lập thực nghiệm
├── requirements.txt                           # Danh sách các gói thư viện Python cần thiết
├── BAO_CAO_NGHIEN_CUU.md                      # Báo cáo khoa học tổng hợp toàn bộ phương pháp và kết quả
├── app.py                                     # Ứng dụng web (Streamlit + Plotly)
├── forecast_engine.py                         # Lõi dự báo: dữ liệu, huấn luyện, lưu mô hình, nhật ký
├── cap_nhat_hang_ngay.py                      # Cập nhật dự báo hằng ngày, train lại mỗi 5 phiên
├── kiem_chung_rui_ro.py                       # Kiểm chứng mô hình rủi ro 5 phiên trên 7 cổ phiếu (2017–2026)
├── 01_thu_thap_va_eda_nhom_nganh.ipynb        # Notebook 01: Thu thập, làm sạch dữ liệu và Phân tích khám phá (EDA)
├── 02_mo_hinh_va_so_sanh_thuc_nghiem.ipynb    # Notebook 02: Tiền xử lý, Rolling Window 2->1, Huấn luyện & So sánh
├── 03_toi_uu_hoi_quy_va_phan_loai_nang_cao.ipynb # Notebook 03: Tối ưu Hồi quy (KT 1-3) & Phân loại Nâng cao (KT 4)
├── data/
│   ├── raw/                                   # Dữ liệu OHLCV gốc (2014-06 -> 2026-12)
│   ├── clean/                                 # Dữ liệu OHLCV sau làm sạch (0% giá trị khuyết)
│   ├── macro/                                 # Dữ liệu vĩ mô quốc tế & tỷ giá (GOLD, BRENT_OIL, SP500, USDVND)
│   ├── processed/                             # Bộ dữ liệu đặc trưng xuất sẵn cho 4 nhóm ngành (28 biến & 36 biến)
│   └── eda_summary.csv                        # Bảng thống kê mô tả và kiểm định tính dừng ADF
└── results/
    ├── sector_no_exog_per_window.csv          # Kết quả từng năm (2017-2026) - Cấu hình Không ngoại sinh (28 biến)
    ├── sector_with_exog_per_window.csv        # Kết quả từng năm (2017-2026) - Cấu hình Có ngoại sinh (36 biến)
    ├── sector_exog_ablation_by_sector.csv     # Đối chứng Không ngoại sinh vs Có ngoại sinh theo từng nhóm ngành
    ├── sector_exog_ablation_mean.csv          # Đối chứng Không ngoại sinh vs Có ngoại sinh trung bình 4 nhóm ngành
    ├── paper_benchmark_comparison.csv         # Đối chiếu với tập dữ liệu và kết quả công bố của nghiên cứu tham chiếu
    ├── significance_tests.csv                 # Kiểm định Wilcoxon: 36 vs 28 biến và mô hình vs Baseline
    ├── risk_5d_walkforward.csv                # Kiểm chứng dự báo rủi ro 5 phiên (từ kiem_chung_rui_ro.py)
    └── figures/                               # Bộ 8 biểu đồ phân tích trực quan (PNG độ phân giải cao)
└── results_optimized/
    ├── expA_before_vs_after_nb02.csv          # Đối chiếu Trước (NB02) vs Sau tối ưu (NB03 - Kỹ thuật 1+2+3)
    ├── expA_by_sector_comparison.csv          # Chi tiết Không ngoại sinh vs Có ngoại sinh tinh gọn theo ngành
    ├── expA_t1_no_exog_per_window.csv         # Kết quả từng năm (t+1) - Không ngoại sinh tinh gọn (15 biến)
    ├── expA_t1_with_exog_per_window.csv       # Kết quả từng năm (t+1) - Có ngoại sinh tinh gọn (23 biến)
    ├── expB_tech4_classification_summary.csv  # Tổng hợp 5 kịch bản Phân loại Kỹ thuật 4 (Purged Walk-Forward)
    ├── expB_tech4_per_window.csv              # Kết quả từng cửa sổ cho 4 kịch bản mở rộng Kỹ thuật 4
    ├── significance_tests.csv                 # Kiểm định Wilcoxon cho Phần A và Phần B
    └── figures/                               # Bộ 3 biểu đồ đánh giá tối ưu (fig09 - fig11)
```

---

## Hướng dẫn Chạy Tái lập Thực nghiệm

### 1. Chạy trên VS Code (Môi trường cục bộ)
1. Mở thư mục `Project_DuBaoChungKhoan_VN` trong VS Code.
2. Cài đặt môi trường ảo (hoặc chọn kernel `Python (ChuoiThoiGian .venv)` đã cài sẵn):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\pip install -r requirements.txt
   ```
3. Mở và chạy lần lượt từng ô (*Run All*) trong:
   - `01_thu_thap_va_eda_nhom_nganh.ipynb`
   - `02_mo_hinh_va_so_sanh_thuc_nghiem.ipynb`
   - `03_toi_uu_hoi_quy_va_phan_loai_nang_cao.ipynb` *(tùy chọn mở rộng: tối ưu hồi quy bằng Kỹ thuật 1–3 & phân loại đa phiên / lọc nhiễu bằng Kỹ thuật 4)*

*(Notebook 01 hiện đặt `FORCE_DOWNLOAD = True`, tức là chạy lại sẽ tải dữ liệu mới và ghi đè `data/`. Muốn tái lập đúng số liệu trong báo cáo, hãy đổi thành `False` hoặc chỉ chạy Notebook 02 và 03).*

### 2. Chạy Ứng dụng Trực quan Real-time & Dự báo (`app.py`)
```powershell
cd Project_DuBaoChungKhoan_VN
..\.venv\Scripts\streamlit.exe run app.py
```
Giao diện theo kiểu bảng giá chứng khoán, gồm 6 trang: **Cổ phiếu** (biểu đồ nến từ DNSE, danh mục theo dõi, tóm tắt dự báo), **Bảng giá** (trần, sàn, tham chiếu của danh mục), **Dự báo giá** (`t+1 → t+5`), **Xu hướng** (1 và 5 phiên, kèm nhật ký dự báo thật), **Rủi ro** (mức dao động 5 phiên tới) và **Nghiên cứu**. Trong giờ giao dịch, giá tự cập nhật mỗi 30 giây. Giá trần/sàn chỉ tính cho các mã HOSE có trong danh sách của app (biên độ 7%). Danh mục theo dõi lưu ở `live/watchlist.json`.

Cách mô hình trong app hoạt động:
- **Dữ liệu:** dự báo chỉ dùng nến ngày đã đóng cửa (sau 15:00). Giá real-time chỉ để hiển thị (dải chỉ số, bảng giá, biểu đồ), không đưa vào mô hình.
- **Huấn luyện:** mỗi mã được train ở lần dự báo đầu tiên (khoảng 30–60 giây; ở trang Cổ phiếu phải bấm nút “Dự báo giá”), lưu vào `models/`, rồi train lại sau mỗi 5 phiên giao dịch.
- **Nhật ký:** mỗi dự báo được ghi vào `live/forecast_log.sqlite` trước khi biết kết quả và tự chấm khi đến hạn.
- **Rủi ro:** ước lượng giá dao động mạnh đến đâu trong 5 phiên tới, không đoán chiều. Mô hình nhẹ, tính trong vài giây cho mọi mã có khoảng 280 phiên trở lên, không cần train trước. Các khoảng giá 80%/95% ở mọi trang đều lấy từ đây. Kiểm chứng lại bằng `kiem_chung_rui_ro.py`.
- `models/` và `live/` là dữ liệu của từng máy nên không đưa lên Git. Hãy sao lưu `live/` nếu muốn giữ nhật ký.
- Tỷ giá, vàng, dầu và S&P 500 đều lùi 1 ngày vì chốt sau giờ đóng cửa Việt Nam. Notebook 02 và 03 áp dụng cùng quy tắc.

#### Cập nhật tự động mỗi ngày
```powershell
..\.venv\Scripts\python.exe cap_nhat_hang_ngay.py                # 4 mã ngành
..\.venv\Scripts\python.exe cap_nhat_hang_ngay.py --ma FPT MWG   # mã khác
..\.venv\Scripts\python.exe cap_nhat_hang_ngay.py --train-lai    # train lại ngay
```
Để chạy lúc 15:30 các ngày trong tuần, mở PowerShell tại thư mục dự án và tạo tác vụ Windows (máy phải đang bật):
```powershell
$py = (Resolve-Path ..\.venv\Scripts\python.exe).Path
$action = New-ScheduledTaskAction -Execute $py -Argument "cap_nhat_hang_ngay.py" -WorkingDirectory (Get-Location).Path
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At 15:30
Register-ScheduledTask -TaskName "DuBaoChungKhoan" -Action $action -Trigger $trigger
```

### 3. Chạy trên Google Colab
Upload 2 file `.ipynb` cùng thư mục `data/` lên Google Colab và chạy trực tiếp theo thứ tự `01` → `02`.

---

## Tài liệu Tham chiếu
- Truong Dinh Tu & Bhagawan Nath (2025), *"Predicting Stock Market Trends in Vietnam Using SVM, XGBoost, and LSTM Architectures"*, Journal of Research and Development on Information and Communication Technology, Vol. 2025, No. 1, DOI: `10.32913/mic-ict-research.v2025.n1.1356`.
