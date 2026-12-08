import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# ============================================================
# BƯỚC 1: Chuẩn bị và trực quan hóa dữ liệu
# ============================================================
df = pd.read_csv('datasets\Electric_Production.csv', parse_dates=['DATE'], index_col='DATE')
df.index.freq = 'MS'
series = df['IPG2211A2N']

plt.figure(figsize=(12, 5))
plt.plot(series, color='blue')
plt.title("Electric Production (1985 - 2018)")
plt.xlabel("Date")
plt.ylabel("Production Index")
plt.grid(True, alpha=0.3)
plt.show()

# Chia tập Train/Test (24 tháng cuối làm Test)
TEST_SIZE = 24
train = series.iloc[:-TEST_SIZE]
test = series.iloc[-TEST_SIZE:]

print(f"Train: {train.index[0].year} - {train.index[-1].year} ({len(train)} obs)")
print(f"Test : {test.index[0].year} - {test.index[-1].year} ({len(test)} obs)")

# ============================================================
# BƯỚC 2: Tạo đặc trưng (Feature Engineering)
# Theo Mục III.8: lag features, rolling features, calendar features
# ============================================================
def create_features(series):
    """
    Tạo các đặc trưng cho mô hình XGBoost:
    - Lag features: giá trị quá khứ tại các độ trễ khác nhau
    - Rolling features: thống kê trượt (mean, std)
    - Calendar features: tháng, quý (bắt seasonality)
    """
    df_feat = pd.DataFrame({'y': series})
    
    # --- Lag features ---
    # Lag 1, 2, 3 (ngắn hạn)
    for lag in [1, 2, 3]:
        df_feat[f'lag_{lag}'] = df_feat['y'].shift(lag)
    
    # Lag 12 (cùng tháng năm trước - bắt seasonality 12 tháng)
    df_feat['lag_12'] = df_feat['y'].shift(12)
    df_feat['lag_24'] = df_feat['y'].shift(24)
    
    # --- Rolling features ---
    # Trung bình trượt 3 tháng và 12 tháng
    df_feat['rolling_mean_3'] = df_feat['y'].shift(1).rolling(window=3).mean()
    df_feat['rolling_mean_12'] = df_feat['y'].shift(1).rolling(window=12).mean()
    df_feat['rolling_std_3'] = df_feat['y'].shift(1).rolling(window=3).std()
    
    # --- Calendar features (bắt seasonality) ---
    df_feat['month'] = df_feat.index.month
    df_feat['quarter'] = df_feat.index.quarter
    
    # Mã hóa month bằng sin/cos để giữ tính tuần hoàn
    df_feat['month_sin'] = np.sin(2 * np.pi * df_feat['month'] / 12)
    df_feat['month_cos'] = np.cos(2 * np.pi * df_feat['month'] / 12)
    
    # Bỏ NaN do shift/rolling
    df_feat = df_feat.dropna()
    
    return df_feat

# Tạo features cho toàn bộ chuỗi (sau đó chia lại train/test theo index)
df_features = create_features(series)

# Tách X và y
feature_cols = [c for c in df_features.columns if c != 'y']
X = df_features[feature_cols]
y = df_features['y']

# Chia lại theo thời gian (KHÔNG shuffle - giữ thứ tự thời gian)
# Lấy index của train và test để khớp với df_features
train_end_idx = series.index[-TEST_SIZE - 1]  # Thời điểm cuối của train
X_train = X[X.index <= train_end_idx]
y_train = y[y.index <= train_end_idx]
X_test = X[X.index > train_end_idx]
y_test = y[y.index > train_end_idx]

print(f"\nX_train shape: {X_train.shape}")
print(f"X_test shape : {X_test.shape}")
print(f"\nCác đặc trưng được tạo:")
for col in feature_cols:
    print(f"  - {col}")

# ============================================================
# BƯỚC 3: Huấn luyện mô hình XGBoost
# ============================================================
xgb_model = xgb.XGBRegressor(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    objective='reg:squarederror'
)

xgb_model.fit(X_train, y_train)
print("\n--- Mô hình XGBoost đã huấn luyện ---")

# ============================================================
# BƯỚC 4: Dự báo và đánh giá
# ============================================================
y_pred = xgb_model.predict(X_test)

# Tính các thước đo sai số (theo Mục III.7)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

print(f"\n--- Kết quả đánh giá trên tập Test ---")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"MAPE : {mape:.2f}%")

# ============================================================
# BƯỚC 5: Trực quan hóa kết quả
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Đồ thị 1: Dự báo vs Thực tế
axes[0].plot(train, label='Train', color='blue')
axes[0].plot(y_test, label='Actual (Test)', color='red')
axes[0].plot(y_test.index, y_pred, label='XGBoost Forecast', color='green', linestyle='--')
axes[0].set_title("XGBoost Forecast vs Actual")
axes[0].set_xlabel("Date")
axes[0].set_ylabel("Production Index")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Đồ thị 2: Feature Importance (tầm quan trọng đặc trưng)
xgb.plot_importance(xgb_model, ax=axes[1], max_num_features=10, importance_type='gain')
axes[1].set_title("Feature Importance (XGBoost)")

plt.tight_layout()
plt.show()

# ============================================================
# BƯỚC 6: So sánh với ARIMA (theo Mục III.8 tài liệu)
# ============================================================
print("\n--- So sánh XGBoost với ARIMA ---")
print("Kết quả ARIMA(2,1,3)x(2,1,1)12 từ bước trước:")
print(f"  ARIMA  - MAE: 2.8360, RMSE: 3.9391, MAPE: 2.66%")
print(f"\nKết quả XGBoost:")
print(f"  XGBoost - MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape:.2f}%")

if mae < 2.8360:
    print("\n=> XGBoost có MAE thấp hơn ARIMA!")
else:
    print("\n=> ARIMA có MAE thấp hơn XGBoost trong trường hợp này.")
