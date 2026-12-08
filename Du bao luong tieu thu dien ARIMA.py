import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from pmdarima import auto_arima
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# --- BƯỚC 1: Chuẩn bị và trực quan hóa dữ liệu ---
# Đọc dữ liệu
df = pd.read_csv('datasets\Electric_Production.csv', parse_dates=['DATE'], index_col='DATE')
df.index.freq = 'MS' # Thiết lập tần suất Tháng (Month Start)
series = df['IPG2211A2N']

# Chia tập Train/Test (Lấy 24 tháng cuối làm tập Test)
TEST_SIZE = 24
train = series.iloc[:-TEST_SIZE]
test = series.iloc[-TEST_SIZE:]

plt.figure(figsize=(12, 5))
plt.plot(train, label='Train', color='blue')
plt.plot(test, label='Test', color='red')
plt.title("Electric Production - Train/Test Split")
plt.xlabel("Date")
plt.ylabel("Production Index")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()


# --- BƯỚC 2: Kiểm tra tính dừng (ADF Test) ---
print("--- Kiểm định ADF cho chuỗi gốc ---")
adf_raw = adfuller(train)
print(f'ADF Statistic: {adf_raw[0]:.4f}, p-value: {adf_raw[1]:.4f}')

# Sai phân bậc 1 (Regular Differencing) để xóa Trend
diff_train = train.diff().dropna()
print("\n--- Kiểm định ADF sau khi sai phân bậc 1 ---")
adf_diff = adfuller(diff_train)
print(f'ADF Statistic: {adf_diff[0]:.4f}, p-value: {adf_diff[1]:.4e}')
# Nhận xét: Chuỗi gốc có Trend và Mùa vụ. p-value chuỗi gốc > 0.05 (không dừng).


# --- BƯỚC 3: Quan sát ACF/PACF để gợi ý tham số ---
# Vì dữ liệu có mùa vụ 12 tháng, ta vẽ ACF/PACF của chuỗi sau khi đã lấy sai phân
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

plot_acf(diff_train, ax=axes[0], lags=40, alpha=0.05)
axes[0].set_title("ACF của chuỗi sau sai phân bậc 1")

plot_pacf(diff_train, ax=axes[1], lags=40, alpha=0.05)
axes[1].set_title("PACF của chuỗi sau sai phân bậc 1")

plt.tight_layout()
plt.show()
# Nhận xét: ACF/PACF sẽ xuất hiện các đỉnh nhọn ở lag 12, 24, 36... 
# -> Khẳng định cần mô hình SARIMA với m=12.

# --- BƯỚC 4: Tìm mô hình tối ưu bằng AIC (auto_arima) ---
# Sử dụng auto_arima để tìm kiếm không gian (p,d,q) và (P,D,Q,m)
print("\n--- Đang tìm kiếm mô hình tối ưu bằng AIC (có thể mất vài giây) ---")
auto_model = auto_arima(
    train,
    start_p=0, start_q=0, max_p=5, max_q=5,
    start_P=0, start_Q=0, max_P=2, max_Q=2,
    d=None, D=1,       # D=1: Sai phân mùa vụ bậc 1
    m=12,              # m=12: Chu kỳ mùa vụ 12 tháng
    seasonal=True,
    information_criterion="aic",
    stepwise=True,
    trace=False,
    suppress_warnings=True
)

print("Tham số tốt nhất tìm được:", auto_model.order)
print("Tham số mùa vụ tốt nhất:", auto_model.seasonal_order)
print(f"AIC: {auto_model.aic():.2f}")


# --- BƯỚC 5: Huấn luyện mô hình SARIMA cuối cùng ---
order = auto_model.order
seasonal_order = auto_model.seasonal_order

final_model = sm.tsa.SARIMAX(
    train, 
    order=order, 
    seasonal_order=seasonal_order, 
    trend='c',
    enforce_stationarity=False,
    enforce_invertibility=False
)
final_result = final_model.fit(disp=False)
print("\n--- Tóm tắt mô hình ---")
print(final_result.summary().tables[1])

# --- BƯỚC 6: Chẩn đoán phần dư (Residual Diagnostics) ---
residuals = final_result.resid

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# Vẽ phần dư
axes[0].plot(residuals)
axes[0].set_title("Residuals (Sai số)")
axes[0].axhline(0, color='red', linestyle='--')

# Vẽ ACF của phần dư
plot_acf(residuals, ax=axes[1], lags=20, alpha=0.05)
axes[1].set_title("ACF của phần dư")
plt.tight_layout()
plt.show()

# Kiểm định Ljung-Box
lb_test = acorr_ljungbox(residuals, lags=[12, 24, 36], return_df=True)
print("\n--- Kiểm định Ljung-Box cho phần dư ---")
print(lb_test)
# Nhận xét: Nếu p-value > 0.05, phần dư là nhiễu trắng, mô hình đủ tốt để dự báo.

# --- BƯỚC 7: Dự báo và Đánh giá ---
n_steps = len(test)
forecast_result = final_result.get_forecast(steps=n_steps)
forecast = forecast_result.predicted_mean
conf_int = forecast_result.conf_int()

# Gán index cho forecast
forecast.index = test.index
conf_int.index = test.index

# Tính các thước đo sai số
mae = mean_absolute_error(test, forecast)
rmse = np.sqrt(mean_squared_error(test, forecast))
mape = np.mean(np.abs((test - forecast) / test)) * 100

print(f"\n--- Kết quả đánh giá trên tập Test ---")
print(f"MAE : {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAPE: {mape:.2f}%")

# Vẽ kết quả dự báo
plt.figure(figsize=(12, 6))
plt.plot(train, label='Train', color='blue')
plt.plot(test, label='Actual (Test)', color='red')
plt.plot(forecast, label='Forecast', color='green', linestyle='--')
plt.fill_between(conf_int.index, conf_int.iloc[:, 0], conf_int.iloc[:, 1], color='green', alpha=0.2, label='95% Confidence Interval')
plt.title("Electric Production Forecast vs Actual")
plt.xlabel("Date")
plt.ylabel("Production Index")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
