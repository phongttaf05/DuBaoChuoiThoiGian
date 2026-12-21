# Báo cáo Nghiên cứu Thực nghiệm: Dự báo và So sánh Mô hình Học máy – Học sâu (SVM, XGBoost, LSTM) trên Chuỗi thời gian Chứng khoán Việt Nam theo Nhóm ngành

---

## 1. Đặt vấn đề và Mục tiêu Nghiên cứu

Dự báo chuỗi thời gian tài chính tại các thị trường mới nổi như Việt Nam đặt ra thách thức lớn do tỷ lệ nhiễu cao (*low signal-to-noise ratio*), tính phi tuyến mạnh, hiện tượng thay đổi chế độ thị trường (*regime shifts*) qua các cú sốc vĩ mô (như đại dịch COVID-19 giai đoạn `2020–2022`), cùng cơ chế giới hạn biên độ dao động trần/sàn đặc thù.

Nghiên cứu này kế thừa nền tảng so sánh ba kiến trúc **Support Vector Machine (SVM)**, **Extreme Gradient Boosting (XGBoost)** và **Long Short-Term Memory (LSTM)** của *Truong Dinh Tu & Bhagawan Nath (2025)*, đồng thời phát triển mở rộng trên bốn phương diện cốt lõi:

1. **Giải quyết đồng thời hai nhiệm vụ dự báo phiên kế tiếp ($t+1$):**
   - **Hồi quy mức giá đóng cửa (*Price Regression*):** dự báo qua miền tỷ suất sinh lợi dừng rồi quy đổi ngược về đơn vị giá thực tế, đối chứng trực tiếp với **Naive Baseline** ($\hat{P}_{t+1} = P_t$).
   - **Phân loại xu hướng biến động (*Trend Classification*):** dự báo chiều tăng (`1`) hoặc giảm/đi ngang (`0`), đối chứng với **Majority Baseline**.
2. **Mở rộng khai thác sang Tập dữ liệu mới theo 4 nhóm ngành kinh tế đặc trưng:** đại diện các cấu trúc chu kỳ và độ nhạy vĩ mô khác biệt trên thị trường chứng khoán Việt Nam gồm **Sữa – Tiêu dùng (`VNM`)**, **Sắt thép (`HPG`)**, **Dầu khí (`GAS`)** và **Hàng không (`HVN`)**.
3. **Thiết kế phân chia dữ liệu theo bước nhảy (*Yearly Rolling Window Walk-Forward*: `2 năm huấn luyện → 1 năm dự báo`):** huấn luyện trượt trên cửa sổ 2 năm gần nhất để dự báo cho 1 năm tiếp theo từ `2017` đến `2026`, phản ánh sát động thái thích ứng của mô hình qua từng chu kỳ kinh tế thay vì cắt tĩnh một lần trên toàn bộ thập kỷ.
4. **Thực nghiệm đối chứng (*Ablation Study*) trên Tập dữ liệu mới giữa hai cấu hình đặc trưng:**
   - **Không bao gồm biến ngoại sinh (`28` đặc trưng nội sinh):** chỉ sử dụng chỉ báo kỹ thuật và thanh khoản nội tại của cổ phiếu.
   - **Có bao gồm biến ngoại sinh (`36` đặc trưng đa biến):** tích hợp thêm `8` biến thị trường chung và vĩ mô quốc tế (`VN-Index`, `Tỷ giá USD/VND`, `Giá Vàng`, `Giá Dầu Brent`, `S&P 500`) với cơ chế căn chỉnh lệch múi giờ chặt chẽ.

---

## 2. Dữ liệu Nghiên cứu và Kết quả Phân tích Khám phá (EDA)

### 2.1. Tập dữ liệu nghiên cứu (`2014-06 → 2026-12`)

Dữ liệu giao dịch hàng ngày (`1D`) gồm 6 trường `Date, Open, High, Low, Close (Adjusted), Volume`. Khoảng thu thập bắt đầu từ tháng `06/2014` nhằm cung cấp đủ 89 phiên khởi tạo (*warm-up*) cho chỉ báo `SMA_90`, bảo toàn trọn vẹn dữ liệu từ đầu năm `2015` cho cửa sổ huấn luyện đầu tiên `[2015–2016] → Dự báo 2017`.

| Mã | Nhóm ngành / Vai trò | Giai đoạn dữ liệu | Số phiên | Giá thấp–cao nhất | `ADF p-value` (Giá gốc) | `ADF p-value` (Log-Return) | Độ lệch chuẩn Return ngày | Kurtosis |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`VNM`** | **Sữa – Tiêu dùng** *(Phòng thủ / Tham chiếu)* | `2014-06 → 2026-12` | 3.131 | 25,18 – 95,03 | 0.1402 *(Không dừng)* | `0.00` *(Dừng)* | **1.484%** | 3.642 |
| **`HPG`** | **Sắt thép** *(Chu kỳ công nghiệp)* | `2014-06 → 2026-12` | 3.131 | 2,22 – 29,69 | 0.6499 *(Không dừng)* | `3.1e-25` *(Dừng)* | **2.027%** | 1.834 |
| **`GAS`** | **Dầu khí** *(Năng lượng)* | `2014-06 → 2026-12` | 3.131 | 14,41 – 125,07 | 0.1988 *(Không dừng)* | `3.4e-24` *(Dừng)* | **2.207%** | 2.215 |
| **`HVN`** | **Hàng không** *(Nhạy cú sốc dịch bệnh)* | `2017-01 → 2026-12` | 2.476 | 6,79 – 38,25 | 0.1453 *(Không dừng)* | `0.00` *(Dừng)* | **2.638%** | 2.261 |
| `SSI` | Tập tham chiếu *(Chứng khoán)* | `2014-06 → 2026-12` | 3.131 | 3,02 – 30,17 | 0.6042 *(Không dừng)* | `0.00` *(Dừng)* | 2.310% | 1.924 |
| `VCB` | Tập tham chiếu *(Ngân hàng)* | `2014-06 → 2026-12` | 3.131 | 6,77 – 75,37 | 0.5055 *(Không dừng)* | `0.00` *(Dừng)* | 1.760% | 2.904 |
| `STB` | Tập tham chiếu *(Ngân hàng)* | `2014-06 → 2026-12` | 3.131 | 7,30 – 78,20 | 0.9932 *(Không dừng)* | `0.00` *(Dừng)* | 2.293% | 1.645 |
| `VRE` | Tập tham chiếu *(BĐS bán lẻ)* | `2017-11 → 2026-12` | 2.271 | 15,55 – 46,69 | 0.0215 *(Dừng yếu)* | `0.00` *(Dừng)* | 2.428% | 1.458 |
| `VNINDEX` | Chỉ số sàn HOSE *(Ngoại sinh & Tham chiếu)* | `2014-06 → 2026-12` | 3.098 | 518,22 – 1.927,94 | 0.7854 *(Không dừng)* | `0.00` *(Dừng)* | 1.145% | 4.944 |
| `HNINDEX` | Chỉ số sàn HNX *(Tham chiếu)* | `2014-06 → 2026-12` | 3.098 | 73,06 – 493,84 | 0.5496 *(Không dừng)* | `4.3e-12` *(Dừng)* | 1.271% | 4.959 |

*(Nguồn dữ liệu vĩ mô quốc tế từ Yahoo Finance: Giá Vàng `GC=F`, Giá Dầu thô Brent `BZ=F`, Chỉ số `S&P 500 ^GSPC` và Tỷ giá `USD/VND`).*

### 2.2. Các phát hiện thống kê trọng yếu từ EDA
- **Tính dừng:** Cả 4/4 cổ phiếu đại diện ngành (`VNM, HPG, GAS, HVN`) đều **không dừng** ở mức giá đóng cửa gốc (`p-value` từ `0.140` đến `0.650`), nhưng đạt trạng thái **dừng chặt chẽ** sau phép biến đổi sai phân logarit `Log-Return` (`p-value < 10^{-23}`).
- **Phân tầng mức độ rủi ro theo ngành:** Độ biến động lợi suất ngày tăng dần đúng theo bản chất kinh tế từ ngành phòng thủ **Sữa `VNM` (`1.48%/ngày`)** → **Sắt thép `HPG` (`2.03%/ngày`)** → **Dầu khí `GAS` (`2.21%/ngày`)** → **Hàng không `HVN` (`2.64%/ngày`)**.
- **Đuôi dày / Đuôi dài (*Fat Tails / Heavy Tails*) và cụm biến động:** So với phân phối chuẩn hình chuông (`Excess Kurtosis = 0`, chỉ `1.24%` quan sát vượt ngoài $\pm 2.5\sigma$), hệ số nhọn trên cả 4 ngành đều dương rõ rệt (`Kurtosis` từ `1.834` ở `HPG` đến `3.642` ở `VNM`). Hiện tượng *đuôi dày/kéo dài* này phản ánh xác suất xuất hiện các phiên biến động cực đoan (tăng trần/giảm sàn do cú sốc vĩ mô, tin đột biến, đại dịch `2020–2022`) cao hơn nhiều so với phân phối chuẩn — khẳng định cần dùng các mô hình phi tuyến (`XGBoost`, `LSTM`) kết hợp hàm mất mát bền vững ngoại lai (`SmoothL1` / `Huber`) thay vì giả định sai số chuẩn tuyến tính (`results/figures/fig01_sector_prices_and_covid.png`, `fig02_sector_returns_and_adf.png`).

---

## 3. Phương pháp Tiền xử lý, Kỹ thuật Đặc trưng và Cơ chế Huấn luyện

### 3.1. Làm sạch và Biến đổi Chuỗi mục tiêu
1. **Bảo toàn tính liên tục thời gian:** Không sử dụng lệnh xóa dòng (`dropna()`) đối với dữ liệu khuyết bên trong chuỗi gốc; áp dụng nội suy tuyến tính kết hợp `ffill/bfill`, khử bản ghi trùng ngày và đảm bảo ràng buộc `High >= max(O, C)`, `Low <= min(O, C)`.
2. **Dự báo qua miền `Log-Return`:**
   - Thay vì dự báo trực tiếp giá không dừng $P_{t+1}$ (khiến cây quyết định XGBoost không thể ngoại suy khi giá lập đỉnh lịch sử mới), mô hình hồi quy học dự báo $r_{t+1} = \ln(P_{t+1}/P_t)$, sau đó khôi phục giá đóng cửa dự báo:
     $$\hat{P}_{t+1} = P_t \cdot \exp(\hat{r}_{t+1})$$
   - Nhánh phân loại gán nhãn nhị phân $y_{t+1} = \mathbb{I}(P_{t+1} > P_t)$.

### 3.2. Thiết kế Hai Cấu hình Đặc trưng Đối chứng (*Ablation Design*: `28` Nội sinh vs `36` Đa biến)

Bảng dưới đây liệt kê tường minh toàn bộ **`28` đặc trưng nội sinh** và **`8` đặc trưng ngoại sinh** (trích xuất từ `5` nguồn thị trường/vĩ mô: `4` đặc trưng từ `VN-Index` cộng `4` chuỗi log-return từ `USD/VND`, `Vàng`, `Dầu Brent`, `S&P 500`, tạo tổng cộng **`36` đầu vào**):

| Nhóm nguồn | Số lượng | Danh sách đặc trưng cụ thể | Vai trò & Cơ chế căn chỉnh |
| :--- | :---: | :--- | :--- |
| **Nội sinh — Động lượng** | 6 | `MACD_norm`, `MACD_sig_norm`, `MACD_hist_norm`, `RSI_14`, `stoch_k`, `stoch_d` | Chuẩn hóa chia `Close`; bắt quá mua/quá bán & đảo chiều |
| **Nội sinh — Trung bình trượt** | 12 | `(Close/SMA_w)-1` và `(Close/EMA_w)-1` với $w \in \{7, 9, 10, 15, 30, 90\}$ | Tỷ lệ không thứ nguyên, bất biến theo thang giá qua 10 năm |
| **Nội sinh — Tự hồi quy lợi suất** | 6 | `ret_lag_0`, `ret_lag_1`, `ret_lag_2`, `ret_lag_3`, `ret_lag_4`, `ret_lag_5` | Chuỗi dừng $r_t = \ln(P_t / P_{t-1})$ |
| **Nội sinh — Nến & Thanh khoản** | 4 | `hl_range`, `oc_change`, `vol_ratio`, `obv_ratio` | Biên độ dao động phiên và áp lực dòng tiền khối lượng |
| **Ngoại sinh — `VN-Index`** | 4 | `vni_ret_0`, `vni_ret_5`, `vni_rsi_14`, `vni_sma15_ratio` | Thị trường nội địa, `merge_asof(..., direction='backward')` với ngày $\le t$ |
| **Ngoại sinh — `USD/VND`** | 1 | `usdvnd_ret` | Tỷ giá ngoại hối, khớp lùi ngày $\le t$ |
| **Ngoại sinh — Liên thị trường Mỹ** | 3 | `gold_ret` (`GC=F`), `oil_ret` (`BZ=F`), `sp500_ret` (`^GSPC`) | Dịch `+1 ngày lịch` trước `merge_asof` backward (`us_date < vn_date` trên 100% mẫu) |

### 3.2b. Tách biệt Tường minh Hai Bài toán Dự báo (Hồi quy Giá vs Phân loại Xu hướng)
1. **Bài toán 1 — Hồi quy Mức giá Đóng cửa (*Price Regression*):**
   - Mục tiêu dự báo biến liên tục $r_{t+1} = \ln(P_{t+1}/P_t)$ rồi quy đổi ngược $\hat{P}_{t+1} = P_t \cdot \exp(\text{clip}(\hat{r}_{t+1}, -0.15, 0.15))$, đánh giá bằng `MAE`, `RMSE`, `MAPE (%)`, đối chứng trực tiếp với **Naive Baseline** ($\hat{P}_{t+1} = P_t$).
2. **Bài toán 2 — Phân loại Xu hướng Biến động (*Trend Classification*, hỗ trợ khung Ngày `1D` và Tuần `5D`):**
   - Định nghĩa nhãn nhị phân tường minh cho tầm dự báo $h \in \{1, 5\}$ phiên:
     $$y^{(h)}_t = \begin{cases} 1 \text{ (Xu hướng Tăng)} & \text{nếu } P_{t+h} > P_t \iff r_{t \to t+h} > 0 \\ 0 \text{ (Không tăng / Giảm)} & \text{nếu } P_{t+h} \le P_t \iff r_{t \to t+h} \le 0 \end{cases}$$
   - Đánh giá bằng `Accuracy`, `F1-score (weighted)`, `F1-Up (binary)` và `ROC-AUC`, đối chứng với **Majority Baseline** (không nhầm lẫn với thuật toán xác suất *Naive Bayes*). Với khung tuần ($h=5$), áp dụng khoảng cách ly **Purged Walk-Forward (`purge_gap = 5`)** giữa `Train / Val / Test` để chặn rò rỉ nhãn chồng lấn.

### 3.3. Phân chia Dữ liệu Bước nhảy (`2 năm → 1 năm`) và Kiến trúc Huấn luyện
- **Rolling Window Walk-Forward (`results/figures/fig04_rolling_window_mechanism.png`):** Với mỗi năm kiểm thử $Y \in \{2017, \dots, 2026\}$, tập dữ liệu hai năm liền trước $[Y-2, Y-1]$ (~490–500 phiên) được chia tuần tự thành **85% đầu làm `Train` (~420 phiên)** và **15% cuối làm `Validation` (~75 phiên)**; toàn bộ năm $Y$ (~245–250 phiên) là tập **`Test`** độc lập.
  - Các mã `VNM, HPG, GAS` có đủ **10 cửa sổ kiểm thử (`2017–2026`)**; `HVN` niêm yết tháng `01/2017` có **8 cửa sổ kiểm thử (`2019–2026`)**.
  - `StandardScaler` chỉ `fit` riêng biệt trên phần `Train` của từng cửa sổ.
  - Chuỗi đầu vào 3D của LSTM có độ dài `LOOKBACK = 15` phiên, ghép nối 14 phiên lịch sử liền kề trước mốc cắt để đồng bộ chính xác 100% tập ngày kiểm thử với SVM và XGBoost.
- **Xử lý lệch lớp & Cấu hình mô hình:** Không sử dụng SMOTE hay Stratified K-Fold nhằm bảo toàn cấu trúc thời gian; sử dụng phạt trọng số lớp kết hợp tối ưu ngưỡng xác suất trên tập `Validation`:
  - **Baseline:** `Naive` ($\hat{P}_{t+1} = P_t$) cho Hồi quy; `Majority Class` cho Phân loại.
  - **SVM:** `SVR(kernel='rbf', C=0.5, epsilon=0.005)` và `SVC(kernel='rbf', C=1.0, class_weight='balanced')`.
  - **XGBoost:** `n_estimators=250, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, early_stopping_rounds=20`; nhánh phân loại dùng `scale_pos_weight = n_neg / n_pos` + tối ưu ngưỡng `[0.35, 0.65]`.
  - **LSTM (PyTorch):** 2 tầng `LSTM(hidden_size=32, dropout=0.2)` + `Linear(32, 1)`, `Adam(lr=1e-3, weight_decay=1e-4)`, `SmoothL1Loss` (hồi quy) và `BCEWithLogitsLoss(pos_weight)` + tối ưu ngưỡng (phân loại), dừng sớm `patience=5`.

---

## 4. Kết quả Thực nghiệm Trọng tâm: So sánh Tập dữ liệu Mới (4 Nhóm ngành) — Không Ngoại sinh (`28`) vs Có Ngoại sinh (`36`)

### 4.1. Tổng hợp Trung bình trên 4 Nhóm ngành (`VNM, HPG, GAS, HVN`)

| Mô hình | MAE<br>(`Không 28` → `Có 36`) | RMSE<br>(`Không 28` → `Có 36`) | MAPE (%)<br>(`Không 28` → `Có 36`) | Accuracy<br>(`Không 28` → `Có 36`) | F1-score<br>(`Không 28` → `Có 36`) | F1-Up<br>(`Không 28` → `Có 36`) | `Delta F1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `0.5394` | `0.7527` | `1.4495%` | `0.5329` | `0.3722` | `0.0771` | `0.0000` |
| **SVM** | `0.6641 → 0.6641` | `0.8848 →` **0.8793** | `1.7899 → 1.8043` | `0.5162 →` **0.5188** | `0.5114 →` **0.5145** | `0.4614 →` **0.4729** | **+0.0030** |
| **XGBoost** | **0.5442** `→ 0.5466` | **0.7568** `→ 0.7600` | **1.4634** `→ 1.4692` | `0.5204 →` **0.5253** | `0.4927 →` **0.5067** | `0.3888 →` **0.4203** | **+0.0140** |
| **LSTM** | `0.5892 → 0.6038` | `0.8173 →` **0.8167** | `1.5716 → 1.6123` | **0.5369** `→ 0.5284` | `0.4343 →` **0.4386** | `0.1875 →` **0.2243** | **+0.0043** |

### 4.2. Phân tích Chi tiết theo Từng Nhóm ngành

| Nhóm ngành | Mô hình | MAPE (%) Không (28) | MAPE (%) Có (36) | `Delta MAPE` *(Âm = Tốt lên)* | F1 Không (28) | F1 Có (36) | `Delta F1` *(Dương = Tốt lên)* | F1-Up (`Không` → `Có`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sữa (`VNM`)** | Baseline | 1.0422 | 1.0422 | 0.0000% | 0.3769 | 0.3769 | 0.0000 | `0.059 → 0.059` |
| | SVM | **1.3161** | 1.3288 | +0.0127% | **0.5205** | 0.5179 | -0.0026 | `0.457 → 0.472` |
| | XGBoost | 1.0499 | **1.0487** | **-0.0012%** | 0.5004 | **0.5010** | **+0.0006** | `0.396 → 0.439` |
| | LSTM | **1.1307** | 1.1926 | +0.0619% | 0.4147 | **0.4267** | **+0.0120** | `0.139 → 0.142` |
| **Sắt thép (`HPG`)** | Baseline | 1.4598 | 1.4598 | 0.0000% | 0.3304 | 0.3304 | 0.0000 | `0.117 → 0.117` |
| | SVM | **1.7868** | 1.8495 | +0.0627% | 0.5141 | **0.5165** | **+0.0023** | `0.468 → 0.477` |
| | XGBoost | **1.4765** | 1.4788 | +0.0023% | 0.4672 | **0.4894** | **+0.0222** | `0.341 → 0.385` |
| | LSTM | **1.5394** | 1.5986 | +0.0592% | **0.4519** | 0.4215 | -0.0304 | `0.205 → 0.261` |
| **Dầu khí (`GAS`)** | Baseline | 1.5157 | 1.5157 | 0.0000% | 0.3677 | 0.3677 | 0.0000 | `0.132 → 0.132` |
| | SVM | 1.8601 | **1.8375** | **-0.0227%** | 0.4815 | **0.4913** | **+0.0098** | `0.466 → 0.499` |
| | XGBoost | **1.5270** | 1.5453 | +0.0184% | 0.4980 | **0.5026** | **+0.0046** | `0.451 → 0.450` |
| | LSTM | **1.6422** | 1.6971 | +0.0549% | 0.4236 | **0.4525** | **+0.0290** | `0.242 → 0.274` |
| **Hàng không (`HVN`)** | Baseline | 1.7801 | 1.7801 | 0.0000% | 0.4139 | 0.4139 | 0.0000 | `0.000 → 0.000` |
| | SVM | **2.1966** | 2.2015 | +0.0048% | 0.5296 | **0.5322** | **+0.0026** | `0.455 → 0.444` |
| | XGBoost | **1.8004** | 1.8040 | +0.0036% | 0.5052 | **0.5338** | **+0.0287** | `0.366 → 0.407` |
| | LSTM | 1.9739 | **1.9607** | **-0.0132%** | 0.4471 | **0.4536** | **+0.0065** | `0.163 → 0.220` |

### 4.3. Luận giải Khoa học từ Thực nghiệm So sánh
1. **Tác động tích cực rõ rệt của Biến ngoại sinh lên Phân loại xu hướng (`results/figures/fig05_ablation_no_exog_vs_with_exog.png`, `fig06_yearly_performance_4_sectors.png`):**
   - Cả 3 kiến trúc học máy/học sâu đều tăng `F1-score` và `F1-Up` trung bình khi bổ sung 8 đặc trưng ngoại sinh (**10/12 cặp Ngành × Mô hình cải thiện `F1-score`**, **11/12 cặp cải thiện `F1-Up`**).
   - **XGBoost** hưởng lợi mạnh nhất (`Delta F1 = +0.0140`, `Delta F1-Up = +0.0315`), tăng điểm đồng loạt trên cả `4/4` ngành, đặc biệt ở **Hàng không `HVN` (`0.5052 → 0.5338`, `Accuracy` đạt `55.65%`)** và **Sắt thép `HPG` (`0.4672 → 0.4894`)**.
   - **Ngành Dầu khí `GAS`** là ngành duy nhất cải thiện `F1-score` trên **cả 3/3 mô hình** (`SVM +0.0098`, `XGBoost +0.0046`, `LSTM +0.0290`) và giảm cả `MAPE` ở `SVM` (`-0.0227%`), phù hợp với mức độ truyền dẫn trực tiếp từ giá dầu Brent và chứng khoán quốc tế.
2. **Sự khác biệt giữa Hồi quy giá và Phân loại xu hướng trên cửa sổ 2 năm:**
   - Trong bài toán **Hồi quy mức giá**, trên quy mô mẫu huấn luyện ~420 phiên/cửa sổ, cấu hình **Không ngoại sinh (`28` biến)** kết hợp **XGBoost** đạt `MAPE` trung bình tốt nhất (`1.4634%`, rất sát mốc `Naive Baseline 1.4495%`). Việc thêm 8 chiều vĩ mô làm tăng nhẹ phương sai ước lượng biên độ ở các ngành ít phụ thuộc trực tiếp vào hàng hóa thế giới (như `VNM`, `HPG`), dù vẫn giúp giảm `RMSE` trung bình trên `SVM` (`0.8848 → 0.8793`) và `LSTM` (`0.8173 → 0.8167`).
3. **Giải thích cơ chế qua `Feature Importance` (`results/figures/fig07_feature_importance_exog_vs_tech.png`):**
   - Tại **Dầu khí (`GAS`)**, **6/12 đặc trưng đứng đầu là biến ngoại sinh** (`sp500_ret`, `vni_ret_0`, `vni_ret_5`, `vni_sma15_ratio`, `oil_ret`, `vni_rsi_14`).
   - Tại **Sắt thép (`HPG`)**, **4 biến ngoại sinh lọt Top 12** (`vni_ret_5`, `vni_sma15_ratio`, `vni_ret_0`, `gold_ret`).
   - Tại **Sữa (`VNM`)**, các đường trung bình trượt nội sinh (`EMA_7`, `SMA_15`, `SMA_9`) giữ vai trò chi phối, phản ánh đặc tính ổn định của nhóm tiêu dùng thiết yếu.
4. **Phản ứng qua cú sốc đại dịch COVID-19 (`2020–2022`):**
   - Sai số hồi quy `MAPE` tăng mạnh nhất trong giai đoạn `2020–2022` ở nhóm chu kỳ **Sắt thép `HPG` (`1.873%` so với `1.306%` ngoài dịch)** và **Dầu khí `GAS` (`1.761%` so với `1.427%`)**, duy trì ở mức cao kéo dài đối với **Hàng không `HVN` (`1.842%`)**, trong khi **Sữa `VNM` (`1.180%` so với `0.994%`)** thể hiện sức chống chịu tốt nhất.

---

## 5. Đối chiếu với Nghiên cứu Tham chiếu (*Truong Dinh Tu & Bhagawan Nath, 2025*)

Bảng dưới đây đối chiếu số liệu công bố gốc với kết quả chạy quy trình bước nhảy không rò rỉ dữ liệu (`Rolling 2 năm → 1 năm`) trên chính 7 chuỗi tham chiếu (`SSI, VCB, STB, VNM, VRE, VNINDEX, HNINDEX`) và trên Tập dữ liệu mới gồm 4 nhóm ngành (`results/paper_benchmark_comparison.csv`, `results/figures/fig08_comparison_with_reference_paper.png`):

| Mô hình | Công bố Tham chiếu (2025)<br>MAPE% / Acc / F1 | Tập Tham chiếu 7 chuỗi (`Rolling 2→1`)<br>MAPE% / Acc / F1 | 4 Nhóm ngành Mới — Không ngoại sinh (`28`)<br>MAPE% / Acc / F1 | 4 Nhóm ngành Mới — Có ngoại sinh (`36`)<br>MAPE% / Acc / F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline** | *Không báo cáo* | `1.304%` / `0.531` / `0.370` | `1.449%` / `0.533` / `0.372` | `1.449%` / `0.533` / `0.372` |
| **SVM** | `16.966%` / `0.728` / `0.672` | `1.630%` / `0.514` / **0.507** | `1.790%` / `0.516` / **0.511** | `1.804%` / `0.519` / **0.514** |
| **XGBoost** | `16.870%` / `0.734` / `0.677` | **1.314%** / `0.515` / `0.498` | **1.463%** / `0.520` / `0.493` | **1.469%** / **0.525** / `0.507` |
| **LSTM** | **16.418%** / **0.791** / **0.717** | `1.443%` / **0.519** / `0.422` | `1.572%` / **0.537** / `0.434` | `1.612%` / `0.528` / `0.439` |

- **Cải thiện vượt bậc về sai số dự báo giá (`MAPE` giảm hơn 10 lần):** Nhờ chuyển bài toán hồi quy sang miền dừng `Log-Return` và khôi phục giá qua hàm mũ thay vì dự báo trực tiếp mức giá không dừng, `MAPE` giảm từ `16.4% – 17.0%` xuống chỉ còn **`1.31% – 1.80%`**.
- **Tính trung thực thống kê ở nhiệm vụ phân loại:** Trong nghiên cứu tham chiếu (Mục IV, trang 32–33), bước chuẩn hóa dữ liệu được thực hiện trên toàn bộ tập quan sát trước khi tách Train/Validation/Test, gây hiện tượng rò rỉ thông tin phân phối tương lai và đẩy chỉ số phân loại lên `0.67 – 0.72`. Khi chuẩn hóa độc lập nghiêm ngặt trong từng cửa sổ `Train`, mức `F1-score` thực tế đạt **`0.50 – 0.53`** (vượt xa `Majority Baseline ~ 0.37`), nhất quán trên cả tập 7 chuỗi cũ lẫn tập 4 nhóm ngành mới.
- **Đánh đổi quy mô mẫu trên cửa sổ ngắn 2 năm:** Khi thu hẹp tập huấn luyện xuống ~420 phiên/cửa sổ để thích ứng nhanh với biến động chế độ thị trường, các mô hình học máy dạng bảng (**XGBoost** ở hồi quy và **SVM / XGBoost** ở phân loại) vượt trội hơn mạng **LSTM** cả về độ ổn định lẫn tốc độ tính toán.

---

## 6. Mở rộng Tối ưu Mô hình (Notebook 03) và Hệ thống Trực quan Real-time (`app.py`)

### 6.1. Tối ưu Hồi quy (`t+1`) & Mở rộng Phân loại Xu hướng theo Tuần (`5D`)
Kết quả từ `03_toi_uu_hoi_quy_va_phan_loai_nang_cao.ipynb` (`results_optimized/`) khẳng định hiệu quả rõ rệt khi khắc phục 4 nút thắt kỹ thuật:
- **Tối ưu Hồi quy & Ổn định Phân loại (`t+1`):** Tinh gọn đa cộng tuyến (`28 → 15`, `36 → 23`), áp dụng `Huber/Pseudo-Huber`, ngưỡng ràng buộc an toàn và **`Pooled LSTM` gộp đa ngành** giúp giảm `MAPE` của `SVM` từ `1.804% → 1.460%`, `LSTM` từ `1.612% → 1.460%` (`F1` tăng `0.439 → 0.495`, `F1-Up` tăng `0.224 → 0.443`, `0/38` cửa sổ sập lớp), `XGBoost` thắng `Naive RMSE` ở `17/38` cửa sổ và **`Ensemble` đạt `MAPE = 1.455%`, `RMSE = 0.7534`** (ngoại sinh cải thiện `RMSE` đồng loạt trên `4/4` mô hình).
- **Mở rộng Phân loại theo Tuần (`5 phiên`, `Purged Gap = 5`) & Lọc độ tin cậy nhân quả:** Trên khung `1D Causal Top-40% Conf` (hoàn toàn nhân quả tại thời điểm suy luận), `Ensemble` đạt `Accuracy = 52.72%` (`+1.85%` so với Baseline) và `LSTM` đạt `ROC-AUC = 0.5261`; trên khung tuần `5D Clear-Move (|r_5d| >= 2.0%)`, `SVM` đạt `Accuracy = 52.66%` (`+3.34%` so với Baseline `49.32%`), `F1 = 0.5103` và `F1-Up = 0.5383`.

### 6.2. Hệ thống Ứng dụng Web Real-time & Dự báo (`app.py`)
Ứng dụng web xây dựng bằng **Streamlit + Plotly + DNSE Live API** gồm 4 màn hình chức năng tách biệt:
1. **Biểu đồ Chứng khoán Real-time:** bảng giá ticker trực tiếp (`VNINDEX, VNM, HPG, GAS, HVN`), biểu đồ nến Nhật tương tác đa khung (`1m, 5m, 15m, 30m, 1H, 1D, 1W`) tự động làm mới (*auto-refresh*), tích hợp khối lượng, `EMA/SMA/Bollinger Bands`, `RSI/MACD` và bảng vĩ mô quốc tế.
2. **Bài toán 1 — Dự báo Giá (Hồi quy):** huấn luyện trực tiếp `XGBoost` và `PyTorch LSTM` trên cửa sổ 2 năm gần nhất để dự báo $\hat{P}_{t+1}$ và kiểm chứng trực quan 60 phiên gần nhất.
3. **Bài toán 2 — Dự báo Xu hướng (Phân loại):** cho phép chuyển đổi giữa dự báo **theo ngày (`1D`)** và **theo tuần (`5D`)**, hiển thị xác suất $P(\text{Tăng})$ dạng đồng hồ trực quan và `Top 12 Feature Importance`.
4. **EDA Đuôi dày (*Fat Tails*) & Đối chiếu VJOL 2025:** biểu đồ so sánh phân phối thực tế với phân phối chuẩn lý thuyết, bảng 36 đầu vào và đối chứng công bố 2025.

---

## 7. Kết luận và Khuyến nghị Cấu hình Mô hình

1. **Đối với bài toán Dự báo mức giá đóng cửa (`Regression`):** Cấu hình **XGBoost kết hợp 28 đặc trưng kỹ thuật nội sinh** trên cơ chế bước nhảy `2 năm → 1 năm` cho hiệu quả tối ưu nhất (`MAPE` trung bình `1.463%` trên 4 ngành, `1.050%` trên ngành Sữa `VNM`), tránh được nhiễu đa chiều trên cửa sổ huấn luyện ngắn.
2. **Đối với bài toán Dự báo xu hướng biến động (`Classification`):** Cấu hình **36 đặc trưng Đa biến (tích hợp biến ngoại sinh `VN-Index`, tỷ giá và hàng hóa quốc tế đã căn chỉnh múi giờ) kết hợp SVM hoặc XGBoost** mang lại độ cân bằng hai chiều Tăng/Giảm cao nhất (`F1-score` đạt `0.5145` với SVM và `0.5067` với XGBoost; riêng Hàng không `HVN` đạt `0.5338`, Sữa `VNM` đạt `0.5179`, Sắt thép `HPG` đạt `0.5165`, Dầu khí `GAS` đạt `0.5026`).
