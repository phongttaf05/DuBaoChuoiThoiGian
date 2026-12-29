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
| **`VNM`** | **Sữa – Tiêu dùng** *(Phòng thủ / Tham chiếu)* | `2014-06 → 2026-12` | 3.136 | 24,48 – 92,38 | 0.1390 *(Không dừng)* | `0.00` *(Dừng)* | **1.485%** | 3.633 |
| **`HPG`** | **Sắt thép** *(Chu kỳ công nghiệp)* | `2014-06 → 2026-12` | 3.136 | 2,22 – 29,69 | 0.6388 *(Không dừng)* | `3.0e-25` *(Dừng)* | **2.026%** | 1.837 |
| **`GAS`** | **Dầu khí** *(Năng lượng)* | `2014-06 → 2026-12` | 3.136 | 14,41 – 125,07 | 0.1941 *(Không dừng)* | `3.3e-24` *(Dừng)* | **2.206%** | 2.221 |
| **`HVN`** | **Hàng không** *(Nhạy cú sốc dịch bệnh)* | `2017-01 → 2026-12` | 2.481 | 6,79 – 38,25 | 0.1409 *(Không dừng)* | `0.00` *(Dừng)* | **2.636%** | 2.264 |
| `SSI` | Tập tham chiếu *(Chứng khoán)* | `2014-06 → 2026-12` | 3.136 | 3,02 – 30,17 | 0.5927 *(Không dừng)* | `0.00` *(Dừng)* | 2.309% | 1.929 |
| `VCB` | Tập tham chiếu *(Ngân hàng)* | `2014-06 → 2026-12` | 3.136 | 6,77 – 75,37 | 0.4850 *(Không dừng)* | `0.00` *(Dừng)* | 1.760% | 2.903 |
| `STB` | Tập tham chiếu *(Ngân hàng)* | `2014-06 → 2026-12` | 3.136 | 7,30 – 78,20 | 0.9896 *(Không dừng)* | `0.00` *(Dừng)* | 2.291% | 1.649 |
| `VRE` | Tập tham chiếu *(BĐS bán lẻ)* | `2017-11 → 2026-12` | 2.276 | 15,55 – 46,69 | 0.0243 *(Dừng yếu)* | `0.00` *(Dừng)* | 2.427% | 1.457 |
| `VNINDEX` | Chỉ số sàn HOSE *(Ngoại sinh & Tham chiếu)* | `2014-06 → 2026-12` | 3.103 | 518,22 – 1.927,94 | 0.7503 *(Không dừng)* | `0.00` *(Dừng)* | 1.144% | 4.944 |
| `HNINDEX` | Chỉ số sàn HNX *(Tham chiếu)* | `2014-06 → 2026-12` | 3.103 | 73,06 – 493,84 | 0.5660 *(Không dừng)* | `3.0e-12` *(Dừng)* | 1.271% | 4.943 |

*(Nguồn dữ liệu vĩ mô quốc tế từ Yahoo Finance: Giá Vàng `GC=F`, Giá Dầu thô Brent `BZ=F`, Chỉ số `S&P 500 ^GSPC` và Tỷ giá `USD/VND`).*

### 2.2. Các phát hiện thống kê trọng yếu từ EDA
- **Tính dừng:** Cả 4/4 cổ phiếu đại diện ngành (`VNM, HPG, GAS, HVN`) đều **không dừng** ở mức giá đóng cửa gốc (`p-value` từ `0.139` đến `0.639`), nhưng đạt trạng thái **dừng chặt chẽ** sau phép biến đổi sai phân logarit `Log-Return` (`p-value < 10^{-23}`).
- **Phân tầng mức độ rủi ro theo ngành:** Độ biến động lợi suất ngày tăng dần đúng theo bản chất kinh tế từ ngành phòng thủ **Sữa `VNM` (`1.49%/ngày`)** → **Sắt thép `HPG` (`2.03%/ngày`)** → **Dầu khí `GAS` (`2.21%/ngày`)** → **Hàng không `HVN` (`2.64%/ngày`)**.
- **Đuôi dày / Đuôi dài (*Fat Tails / Heavy Tails*) và cụm biến động:** So với phân phối chuẩn hình chuông (`Excess Kurtosis = 0`, chỉ `1.24%` quan sát vượt ngoài $\pm 2.5\sigma$), hệ số nhọn trên cả 4 ngành đều dương rõ rệt (`Kurtosis` từ `1.837` ở `HPG` đến `3.633` ở `VNM`). Hiện tượng *đuôi dày/kéo dài* này phản ánh xác suất xuất hiện các phiên biến động cực đoan (tăng trần/giảm sàn do cú sốc vĩ mô, tin đột biến, đại dịch `2020–2022`) cao hơn nhiều so với phân phối chuẩn — khẳng định cần dùng các mô hình phi tuyến (`XGBoost`, `LSTM`) kết hợp hàm mất mát bền vững ngoại lai (`SmoothL1` / `Huber`) thay vì giả định sai số chuẩn tuyến tính (`results/figures/fig01_sector_prices_and_covid.png`, `fig02_sector_returns_and_adf.png`).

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
| **Ngoại sinh — `USD/VND`** | 1 | `usdvnd_ret` | Hiệu chỉnh ngày theo giờ London, rồi dịch `+1 ngày lịch`: nến ngày $t$ chỉ chốt sau giờ đóng cửa Việt Nam nên chỉ dùng được từ $t+1$ |
| **Ngoại sinh — Liên thị trường Mỹ** | 3 | `gold_ret` (`GC=F`), `oil_ret` (`BZ=F`), `sp500_ret` (`^GSPC`) | Dịch `+1 ngày lịch` trước `merge_asof` backward (`src_date < vn_date` trên 100% mẫu) |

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

Mỗi ô ghi kết quả theo thứ tự `Không ngoại sinh (28) → Có ngoại sinh (36)`.

| Mô hình | MAE | RMSE | MAPE (%) | Accuracy | F1-score | F1-Up | `Delta F1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `0.5339` | `0.7453` | `1.4484` | `0.5328` | `0.3722` | `0.0771` | – |
| **SVM** | `0.6576 → 0.6569` | `0.8762 → 0.8717` | `1.7889 → 1.7982` | `0.5161 → 0.5154` | `0.5114 → 0.5113` | `0.4611 → 0.4612` | `-0.0002` |
| **XGBoost** | `0.5387 → 0.5427` | `0.7491 → 0.7538` | `1.4624 → 1.4715` | `0.5207 → 0.5312` | `0.4963 → 0.5026` | `0.4027 → 0.3822` | `+0.0063` |
| **LSTM** | `0.5830 → 0.5892` | `0.8091 → 0.8010` | `1.5695 → 1.5949` | `0.5370 → 0.5307` | `0.4343 → 0.4371` | `0.1875 → 0.2278` | `+0.0028` |

Để có mốc so sánh cho `F1-score`: đoán ngẫu nhiên 50/50 trên đúng 38 cửa sổ kiểm thử này đạt **`0.501`**. `Majority Baseline` có `F1-score` thấp (`0.372`) chỉ vì nó luôn đoán một lớp, nên vượt qua mốc đó chưa nói lên khả năng dự báo.

### 4.2. Phân tích Chi tiết theo Từng Nhóm ngành

| Nhóm ngành | Mô hình | MAPE (%) Không (28) | MAPE (%) Có (36) | `Delta MAPE` *(Âm = Tốt lên)* | F1 Không (28) | F1 Có (36) | `Delta F1` *(Dương = Tốt lên)* | F1-Up (`Không` → `Có`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sữa (`VNM`)** | Baseline | 1.0424 | 1.0424 | +0.0000% | 0.3765 | 0.3765 | +0.0000 | `0.059 → 0.059` |
|  | SVM | 1.3160 | 1.3134 | -0.0026% | 0.5186 | 0.5076 | -0.0109 | `0.454 → 0.455` |
|  | XGBoost | 1.0499 | 1.0480 | -0.0020% | 0.5148 | 0.4934 | -0.0214 | `0.452 → 0.381` |
|  | LSTM | 1.1307 | 1.1694 | +0.0387% | 0.4142 | 0.4209 | +0.0067 | `0.139 → 0.120` |
| **Sắt thép (`HPG`)** | Baseline | 1.4593 | 1.4593 | +0.0000% | 0.3309 | 0.3309 | +0.0000 | `0.117 → 0.117` |
|  | SVM | 1.7861 | 1.8281 | +0.0419% | 0.5149 | 0.5134 | -0.0015 | `0.468 → 0.472` |
|  | XGBoost | 1.4761 | 1.4771 | +0.0010% | 0.4674 | 0.4966 | +0.0292 | `0.341 → 0.393` |
|  | LSTM | 1.5388 | 1.5947 | +0.0560% | 0.4523 | 0.4432 | -0.0091 | `0.205 → 0.297` |
| **Dầu khí (`GAS`)** | Baseline | 1.5122 | 1.5122 | +0.0000% | 0.3673 | 0.3673 | +0.0000 | `0.132 → 0.132` |
|  | SVM | 1.8585 | 1.8514 | -0.0071% | 0.4824 | 0.4930 | +0.0106 | `0.468 → 0.468` |
|  | XGBoost | 1.5234 | 1.5509 | +0.0275% | 0.4978 | 0.4954 | -0.0024 | `0.452 → 0.371` |
|  | LSTM | 1.6383 | 1.6673 | +0.0290% | 0.4237 | 0.4360 | +0.0123 | `0.243 → 0.288` |
| **Hàng không (`HVN`)** | Baseline | 1.7797 | 1.7797 | +0.0000% | 0.4139 | 0.4139 | +0.0000 | `0.000 → 0.000` |
|  | SVM | 2.1950 | 2.1997 | +0.0048% | 0.5298 | 0.5310 | +0.0011 | `0.455 → 0.449` |
|  | XGBoost | 1.8000 | 1.8100 | +0.0100% | 0.5052 | 0.5250 | +0.0199 | `0.366 → 0.384` |
|  | LSTM | 1.9702 | 1.9482 | -0.0220% | 0.4471 | 0.4485 | +0.0014 | `0.163 → 0.206` |

### 4.3. Kiểm định Ý nghĩa Thống kê

So sánh ghép cặp giữa hai cấu hình trên 38 cửa sổ Ngành × Năm (`results/significance_tests.csv`). Các ngành trong cùng một năm có tương quan với nhau, nên `p` thực tế còn lớn hơn giá trị trong bảng. Chênh lệch ở đây tính trung bình trên 38 cửa sổ, còn mục 4.1 tính trung bình đều theo 4 ngành, nên hai con số lệch nhau chút ít.

| Mô hình | Metric | Chênh lệch TB | Số ngành tốt lên | Số cửa sổ tốt hơn | `p` (Wilcoxon) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| SVM | MAPE (%) | +0.0095 | 2/4 | 14/38 | 0.455 |
| SVM | Accuracy | -0.0007 | 3/4 | 20/38 | 0.803 |
| SVM | F1-score | -0.0002 | 2/4 | 21/38 | 0.763 |
| SVM | F1-Up | +0.0004 | 3/4 | 20/38 | 0.830 |
| XGBoost | MAPE (%) | +0.0091 | 1/4 | 14/38 | 0.071 |
| XGBoost | Accuracy | +0.0108 | 3/4 | 24/38 | 0.065 |
| XGBoost | F1-score | +0.0056 | 2/4 | 19/38 | 0.922 |
| XGBoost | F1-Up | -0.0225 | 2/4 | 15/38 | 0.141 |
| LSTM | MAPE (%) | +0.0279 | 1/4 | 12/38 | 0.018 |
| LSTM | Accuracy | -0.0062 | 2/4 | 8/38 | 0.266 |
| LSTM | F1-score | +0.0029 | 3/4 | 13/38 | 0.587 |
| LSTM | F1-Up | +0.0401 | 3/4 | 14/38 | 0.110 |

### 4.4. Luận giải Kết quả
1. **Chưa có bằng chứng biến ngoại sinh cải thiện phân loại xu hướng (`results/figures/fig05_ablation_no_exog_vs_with_exog.png`, `fig06_yearly_performance_4_sectors.png`):**
   - `F1-score` tăng ở 7/12 cặp Ngành × Mô hình và `F1-Up` tăng ở 8/12 cặp, nhưng mức tăng trung bình chỉ từ `-0.0002` đến `+0.0063` và không có trường hợp nào đạt ý nghĩa thống kê (`p` từ `0.59` đến `0.92`).
   - Mức tăng này còn nhỏ hơn sai khác do môi trường chạy. Chỉ đổi số luồng tính toán của XGBoost từ mặc định sang 1 luồng, `F1-score` của cấu hình 28 biến đã đổi từ `0.496` thành `0.503`.
   - `F1-score` cao nhất là `0.511`, chỉ nhỉnh hơn mức đoán ngẫu nhiên khoảng 0,01.
2. **Hồi quy giá: không mô hình nào thắng mốc "giá không đổi":**
   - `MAPE` tốt nhất thuộc về **XGBoost với 28 biến** (`1.462%`), vẫn cao hơn `Naive Baseline` (`1.448%`). Cả ba mô hình đều kém `Naive` có ý nghĩa thống kê (`p < 0.001`).
   - Thêm biến ngoại sinh làm `MAPE` trung bình tăng ở cả ba mô hình và chỉ giảm ở 4/12 cặp. Riêng với LSTM, mức xấu đi có `p = 0.018`.
3. **Mức độ sử dụng biến ngoại sinh khác nhau theo ngành (`results/figures/fig07_feature_importance_exog_vs_tech.png`):** trong 12 biến XGBoost dùng nhiều nhất, `GAS` có 5 biến ngoại sinh (`vni_ret_0`, `vni_ret_5`, `sp500_ret`, `vni_sma15_ratio`, `vni_rsi_14`), `HPG` có 4, `HVN` có 3 và `VNM` có 1. Phần lớn là biến của `VN-Index`; giá dầu không nằm trong 12 biến đứng đầu của `GAS`. Độ quan trọng cao chỉ cho biết mô hình dùng biến đó, không chứng minh biến đó giúp dự báo tốt hơn.
4. **Phản ứng qua cú sốc COVID-19 (`2020–2022`):** `MAPE` của XGBoost (36 biến) tăng mạnh nhất ở **Sắt thép `HPG`** (`1.876%` so với `1.306%` ngoài giai đoạn này) và **Dầu khí `GAS`** (`1.774%` so với `1.455%`); **Sữa `VNM`** tăng ít hơn (`1.177%` so với `0.993%`) và **Hàng không `HVN`** luôn ở mức cao (`1.861%` so với `1.779%`).

---

## 5. Đối chiếu với Nghiên cứu Tham chiếu (*Truong Dinh Tu & Bhagawan Nath, 2025*)

Bảng dưới đây đối chiếu số liệu công bố gốc với kết quả chạy quy trình bước nhảy không rò rỉ dữ liệu (`Rolling 2 năm → 1 năm`) trên chính 7 chuỗi tham chiếu (`SSI, VCB, STB, VNM, VRE, VNINDEX, HNINDEX`) và trên Tập dữ liệu mới gồm 4 nhóm ngành (`results/paper_benchmark_comparison.csv`, `results/figures/fig08_comparison_with_reference_paper.png`):

| Mô hình | Công bố Tham chiếu (2025)<br>MAPE% / Acc / F1 | Tập Tham chiếu 7 chuỗi (`Rolling 2→1`)<br>MAPE% / Acc / F1 | 4 Nhóm ngành Mới — Không ngoại sinh (`28`)<br>MAPE% / Acc / F1 | 4 Nhóm ngành Mới — Có ngoại sinh (`36`)<br>MAPE% / Acc / F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline** | *Không báo cáo* | `1.303%` / `0.531` / `0.370` | `1.448%` / `0.533` / `0.372` | `1.448%` / `0.533` / `0.372` |
| **SVM** | `16.966%` / `0.728` / `0.672` | `1.630%` / `0.514` / `0.507` | `1.789%` / `0.516` / `0.511` | `1.798%` / `0.515` / `0.511` |
| **XGBoost** | `16.870%` / `0.734` / `0.677` | `1.314%` / `0.515` / `0.500` | `1.462%` / `0.521` / `0.496` | `1.472%` / `0.531` / `0.503` |
| **LSTM** | `16.418%` / `0.791` / `0.717` | `1.442%` / `0.519` / `0.422` | `1.569%` / `0.537` / `0.434` | `1.595%` / `0.531` / `0.437` |

- **Không nên đọc chênh lệch `MAPE` như một cải thiện về năng lực dự báo.** `MAPE` ở đây chỉ `1.31% – 1.80%` so với `16.4% – 17.0%` của bài báo, nhưng riêng cách đoán "giá không đổi" cho phiên kế tiếp đã đạt `1.303%` trên 7 chuỗi tham chiếu. Mức thấp này chủ yếu đến từ việc dự báo một phiên qua miền `Log-Return`, vốn bám sát giá hiện tại.
- **Chỉ số phân loại thấp hơn bài báo khi chuẩn hóa riêng trong từng cửa sổ `Train`:** `F1-score` đạt `0.42 – 0.51`, xấp xỉ hoặc thấp hơn mức đoán ngẫu nhiên (`0.501`), so với `0.67 – 0.72` của bài báo. Bài báo (Mục IV, trang 32–33) mô tả bước chuẩn hóa trên toàn bộ tập quan sát trước khi tách Train/Validation/Test. Đây là một nguồn rò rỉ thông tin có thể góp phần tạo ra chênh lệch, nhưng nghiên cứu này chưa tái lập quy trình đó để khẳng định.
- **So sánh giữa các mô hình trên cửa sổ 2 năm:** XGBoost có `MAPE` thấp nhất trong ba mô hình, SVM có `F1-score` cao nhất. LSTM kém ổn định hơn trên quy mô khoảng 420 phiên huấn luyện và thường nghiêng về một lớp (`F1-Up` thấp).

---

## 6. Mở rộng Tối ưu Mô hình (Notebook 03), Ứng dụng (`app.py`) và Dự báo Rủi ro

### 6.1. Tối ưu Hồi quy (`t+1`) & Mở rộng Phân loại Xu hướng theo Tuần (`5D`)
Kết quả từ `03_toi_uu_hoi_quy_va_phan_loai_nang_cao.ipynb` (`results_optimized/`):

**Phần A: tối ưu dự báo 1 phiên** (tinh gọn `36 → 23` biến, `Huber/Pseudo-Huber`, ngưỡng có ràng buộc, `Pooled LSTM` gộp đa ngành):
- **Sai số giảm rõ so với trước tối ưu:** `MAPE` của SVM giảm `1.798% → 1.457%`, LSTM giảm `1.595% → 1.459%`. `Ensemble` đạt `MAPE = 1.454%` và `RMSE = 0.7460`.
- **Nhưng vẫn chưa thắng `Naive`** (`MAPE = 1.448%`, `RMSE = 0.7453`). Cải thiện đến từ việc kéo dự báo về gần 0. XGBoost và `Ensemble` thắng `Naive` về `RMSE` ở 16/38 cửa sổ.
- **Hết hiện tượng chỉ đoán một lớp:** 0/38 cửa sổ có `F1-Up = 0`. LSTM hưởng lợi nhiều nhất (`F1-score` `0.437 → 0.493`, `F1-Up` `0.228 → 0.452`).
- **`Accuracy` của cả 4 mô hình (`51.3% – 52.3%`) vẫn thấp hơn `Majority Baseline` (`53.3%`).**
- **Biến ngoại sinh:** `RMSE` trung bình giảm ở 4/4 mô hình, nhưng rất nhỏ và không có khác biệt nào đạt ý nghĩa thống kê (`p` từ `0.12` đến `0.92` trên `RMSE`, `F1-score` và `ROC-AUC`).

**Phần B: các kịch bản phân loại khác** (`Purged Walk-Forward`). `Accuracy` được so với `Majority Baseline` trên **đúng những phiên mô hình có phát tín hiệu**:

| Kịch bản | Mô hình | Độ phủ | Accuracy | Baseline cùng phiên | Chênh lệch | `p` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 phiên, chỉ phiên có biên độ từ 0.5% | SVM | 70% | 51.51% | 49.86% | +1.66 điểm % | 0.064 |
| 1 phiên, chỉ phiên có biên độ từ 0.5% | Ensemble | 70% | 51.70% | 49.86% | +1.84 điểm % | 0.090 |
| 1 phiên, lọc tin cậy | SVM | 46% | 51.78% | 49.44% | +2.34 điểm % | 0.078 |
| 1 phiên, lọc tin cậy | Ensemble | 46% | 53.69% | 49.87% | +3.82 điểm % | 0.022 |
| 5 phiên, mọi phiên | SVM | 100% | 51.25% | 51.04% | +0.21 điểm % | 0.981 |
| 5 phiên, mọi phiên | Ensemble | 100% | 50.80% | 51.04% | -0.24 điểm % | 0.712 |
| 5 phiên, chỉ phiên có biên độ từ 2.0% | SVM | 55% | 52.63% | 49.36% | +3.27 điểm % | 0.036 |
| 5 phiên, chỉ phiên có biên độ từ 2.0% | Ensemble | 55% | 51.99% | 49.36% | +2.63 điểm % | 0.026 |

- Kịch bản lọc tin cậy lấy mức cắt từ tập `Validation`, nên dùng được trong thực tế. Đổi lại, độ phủ không cố định ở 40% mà dao động từ 9% đến 79% tùy cửa sổ và mô hình.
- `Ensemble` với bộ lọc tin cậy cho kết quả tốt nhất (`53.7%` so với `49.9%`). Tuy nhiên đây là kết quả cao nhất trong 16 phép so sánh; nếu hiệu chỉnh cho số phép thử (Bonferroni), `p = 0.022` thành khoảng `0.35`, không còn ý nghĩa thống kê. Vì vậy chỉ nên coi là gợi ý cần kiểm chứng thêm.
- Hai kịch bản lọc theo biên độ chọn phiên dựa trên **biến động đã xảy ra sau đó**, nên chỉ dùng để phân tích, không thể áp dụng khi giao dịch.
- Khi dự báo xu hướng 5 phiên trên mọi phiên, không mô hình nào khác biệt rõ với `Baseline`.

### 6.2. Hệ thống Ứng dụng Web và Dự báo Hằng ngày (`app.py`)
Ứng dụng xây dựng bằng **Streamlit + Plotly**, dữ liệu từ DNSE và Yahoo Finance, giao diện theo kiểu bảng giá chứng khoán với 6 trang: Cổ phiếu, Bảng giá, Dự báo giá, Xu hướng, Rủi ro và Nghiên cứu. Phần tính toán nằm trong `forecast_engine.py` và hoạt động như sau:
1. **Chỉ dự báo từ phiên đã đóng cửa** (sau 15:00). Giá real-time chỉ dùng để hiển thị.
2. **Huấn luyện lại sau mỗi 5 phiên giao dịch** trên 500 phiên gần nhất. Giữa hai lần huấn luyện, ứng dụng dùng mô hình đã lưu, nên mọi trang cho cùng một kết quả.
3. **Kiểm chứng trên 60 phiên gần nhất** bằng một mô hình riêng chỉ học dữ liệu trước đó. Tín hiệu chuyển xám kèm lý do khi mô hình không hơn cách đoán theo số đông.
4. **Nhật ký dự báo thật:** mỗi dự báo được ghi trước khi biết kết quả và tự chấm khi đến hạn, làm cơ sở đánh giá ngoài mẫu về sau.

### 6.3. Dự báo Rủi ro 5 Phiên (`kiem_chung_rui_ro.py`)
Vì chiều tăng/giảm gần như không dự báo được (mục 4 và 6.1), phần này chuyển sang câu hỏi khác: **giá có thể dao động mạnh đến đâu trong 5 phiên tới?** Mô hình là hồi quy tuyến tính kiểu HAR trên logarit của biến động 1, 5 và 22 phiên gần nhất, tính từ biên độ cao–thấp và từ log-return. Khoảng giá lấy từ phân vị thực nghiệm của log-return chia cho biến động dự báo. Cách kiểm chứng giữ nguyên khung `2 năm → 1 năm`, bỏ 5 phiên cuối của tập học để nhãn không chồng lấn, trên 7 cổ phiếu (`results/risk_5d_walkforward.csv`):

| Mã | Sai số mô hình (%) | Sai số mốc trung bình (%) | AUC phiên biến động mạnh | Độ phủ khoảng 80% (%) | Độ phủ khoảng cố định (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `VNM` | 0.518 | 0.595 | 0.643 | 79.4 | 79.3 |
| `HPG` | 0.673 | 0.803 | 0.632 | 77.3 | 79.1 |
| `GAS` | 0.721 | 1.019 | 0.674 | 79.7 | 78.3 |
| `HVN` | 0.891 | 1.039 | 0.636 | 78.5 | 80.1 |
| `SSI` | 0.757 | 1.031 | 0.720 | 78.0 | 75.6 |
| `VCB` | 0.590 | 0.714 | 0.669 | 79.5 | 79.4 |
| `STB` | 0.784 | 0.980 | 0.673 | 78.5 | 77.5 |
| **Trung bình** | **0.705** | **0.883** | **0.664** | **78.7** | **78.5** |

| Mức rủi ro dự báo | Số phiên | Biên độ TB sau 5 phiên | Độ phủ khoảng 80% | Độ phủ khoảng cố định | Khả năng giảm >5%: dự báo | Thực tế |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Thấp** | 6.982 | 2.6% | 79.7% | 89.3% | 6.1% | 6.2% |
| **Trung bình** | 5.555 | 3.5% | 78.9% | 77.2% | 10.1% | 9.7% |
| **Cao** | 4.325 | 4.6% | 77.0% | 62.7% | 14.0% | 14.3% |

- Mô hình có sai số thấp hơn mốc "luôn đoán bằng mức trung bình" ở **63/68** cửa sổ. `AUC` nhận diện các phiên biến động mạnh đạt trung bình **0.664**, trong khi `ROC-AUC` của bài toán tăng/giảm chỉ quanh `0.50 – 0.53`.
- Khả năng giảm hơn 5% mà mô hình đưa ra khớp với tần suất thực tế ở cả ba mức rủi ro.
- Lợi ích rõ nhất là khi thị trường biến động: ở mức rủi ro Cao, khoảng giá theo biến động phủ `77.0%` số lần, còn khoảng cố định chỉ phủ `62.7%`.
- **Giới hạn:** mô hình không cho biết chiều giá. Khoảng 80% trên thực tế phủ hơi thấp hơn 80%, và lợi thế so với mốc trung bình khác nhau giữa các mã.

---

## 7. Kết luận

1. **Dự báo giá đóng cửa phiên kế tiếp:** chưa mô hình nào tốt hơn cách đoán "giá không đổi". Trong các mô hình cơ sở, **XGBoost với 28 biến nội sinh** gần mốc này nhất (`1.462%` so với `1.448%`); sau tối ưu, `Ensemble` thu hẹp khoảng cách còn khoảng `0.005` điểm %.
2. **Dự báo xu hướng tăng/giảm:** `F1-score` tốt nhất khoảng `0.51 – 0.52`, sát mức đoán ngẫu nhiên. Kết quả này phù hợp với giả thuyết rằng giá quá khứ và biến vĩ mô công khai chứa rất ít thông tin về chiều giá ngắn hạn.
3. **Biến ngoại sinh:** sau khi căn chỉnh đúng thời điểm có dữ liệu, chưa có bằng chứng thống kê cho thấy 8 biến ngoại sinh giúp dự báo tốt hơn.
4. **Mức độ rủi ro dự báo được:** mô hình biến động 5 phiên tốt hơn mốc trung bình ở phần lớn cửa sổ và cho xác suất giảm mạnh sát thực tế (mục 6.3). Đây là phần có giá trị ứng dụng rõ nhất của nghiên cứu.

**Hạn chế:** chỉ nghiên cứu 4 cổ phiếu đại diện ngành (7 cổ phiếu ở phần rủi ro), chưa tính phí giao dịch, và số cửa sổ kiểm thử còn ít nên khó phát hiện những khác biệt nhỏ. Kết quả XGBoost ở Notebook 02 có thể thay đổi nhẹ giữa các máy do số luồng tính toán. Nội dung báo cáo chỉ phục vụ nghiên cứu, không phải khuyến nghị đầu tư.

**Ghi chú phiên bản (29/12/2026):** bản này sửa hai lỗi nhìn trước tương lai: (1) tỷ giá `USD/VND` trước đây ghép cùng ngày dù chỉ chốt sau giờ đóng cửa Việt Nam; (2) ngưỡng lọc tin cậy trước đây tính trên cả năm kiểm thử. Cấu hình 28 biến không bị ảnh hưởng. Sau khi sửa, mức tăng `F1-score` nhờ biến ngoại sinh giảm từ `+0.011` xuống `+0.006` với XGBoost và từ `+0.003` về khoảng `0` với SVM.
