import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle
import os
from config import *


def safe_div(a, b):
    return a / (b + EPS)


def rolling_zscore(series, window):
    mean = series.rolling(window=window, min_periods=window).mean()
    std = series.rolling(window=window, min_periods=window).std()
    return (series - mean) / (std + EPS)


def load_parquet(file_path):
    return pd.read_parquet(file_path)


def add_price_action_features(df):
    # Log return of close
    df["log_ret_close"] = np.log(safe_div(df["close"], df["close"].shift(1)))

    # High-low ratio
    df["hl_ratio"] = safe_div(df["high"] - df["low"], df["close"])

    # Close position in the candle range
    range_ = df["high"] - df["low"]
    df["close_position"] = safe_div(df["close"] - df["low"], range_)
    df["close_position"] = df["close_position"].clip(lower=0.0, upper=1.0)


def add_volume_liquidity_features(df):
    # Volume z-scores
    df["volume_z"] = rolling_zscore(df["volume"], VOL_Z_WINDOW)
    df["quote_volume_z"] = rolling_zscore(df["quote_volume"], VOL_Z_WINDOW)

    # Taker buy ratio
    df["taker_buy_ratio"] = safe_div(df["taker_buy_base"], df["volume"])
    df["taker_buy_ratio"] = df["taker_buy_ratio"].clip(lower=0.0, upper=1.0)

    # Average trade size z-score
    avg_trade_size = safe_div(df["volume"], df["trade_count"].replace(0, np.nan))
    df["avg_trade_size_z"] = rolling_zscore(avg_trade_size, VOL_Z_WINDOW)


def add_order_flow_features(df):
    # Buy-sell imbalance
    df["buy_sell_imbalance"] = (2.0 * df["taker_buy_base"] / (df["volume"] + EPS)) - 1.0
    df["buy_sell_imbalance"] = df["buy_sell_imbalance"].clip(-1.0, 1.0)


def add_volatility_regime_features(df):
    # ATR
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=ATR_WINDOW, min_periods=ATR_WINDOW).mean()
    df["atr_rel"] = safe_div(atr, df["close"])

    # RSI
    delta = df["close"].diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(RSI_WINDOW, min_periods=RSI_WINDOW).mean()
    avg_loss = loss.rolling(RSI_WINDOW, min_periods=RSI_WINDOW).mean()
    rs = avg_gain / (avg_loss + EPS)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    df["rsi_norm"] = rsi / 100.0

    # Bollinger Band position
    mid = df["close"].rolling(BB_WINDOW, min_periods=BB_WINDOW).mean()
    std = df["close"].rolling(BB_WINDOW, min_periods=BB_WINDOW).std()
    upper = mid + 2.0 * std
    lower = mid - 2.0 * std
    df["bb_position"] = safe_div(df["close"] - mid, upper - lower)
    df["bb_position"] = df["bb_position"].clip(-5.0, 5.0)


def add_temporal_features(df):
    # open_time is already datetime
    df["open_time_dt"] = df["open_time"]

    df["hour"] = df["open_time_dt"].dt.hour
    df["day_of_week"] = df["open_time_dt"].dt.dayofweek

    # Cyclical encodings
    df["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["sin_dow"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
    df["cos_dow"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)


def compute_targets(df):
    # Log return future
    df["log_ret_future"] = np.log(safe_div(df["close"].shift(-HORIZON), df["close"]))

    # Direction label
    def direction_label(r):
        if r > UP_TH:
            return 2  # up
        elif r < DOWN_TH:
            return 0  # down
        else:
            return 1  # flat

    df["direction_label"] = df["log_ret_future"].apply(direction_label)

    # Drop last H rows
    max_valid_idx = len(df) - HORIZON
    df = df.iloc[:max_valid_idx].reset_index(drop=True)
    return df


def perform_splits(df):
    N = len(df)
    train_end = int(N * 0.6)
    val_end = int(N * 0.8)

    df_train = df.iloc[:train_end]
    df_val = df.iloc[train_end:val_end]
    df_test = df.iloc[val_end:]

    return df_train, df_val, df_test


def scale_features(df_train, df_val, df_test):
    scaler = StandardScaler()
    scaler.fit(df_train[FEATURE_COLUMNS])

    df_train_scaled = df_train.copy()
    df_val_scaled = df_val.copy()
    df_test_scaled = df_test.copy()

    df_train_scaled[FEATURE_COLUMNS] = scaler.transform(df_train[FEATURE_COLUMNS])
    df_val_scaled[FEATURE_COLUMNS] = scaler.transform(df_val[FEATURE_COLUMNS])
    df_test_scaled[FEATURE_COLUMNS] = scaler.transform(df_test[FEATURE_COLUMNS])

    return df_train_scaled, df_val_scaled, df_test_scaled, scaler


def save_scaler(scaler, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(scaler, f)


def preprocess_data():
    # Load data
    df = load_parquet(DATA_PATH)

    # Feature engineering
    add_price_action_features(df)
    add_volume_liquidity_features(df)
    add_order_flow_features(df)
    add_volatility_regime_features(df)
    add_temporal_features(df)

    # Replace Inf values with NaN, then drop all NaN rows
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)

    # Compute targets
    df = compute_targets(df)

    # Perform splits
    df_train, df_val, df_test = perform_splits(df)

    # Scale features
    df_train_scaled, df_val_scaled, df_test_scaled, scaler = scale_features(df_train, df_val, df_test)

    # Save scaler
    scaler_path = os.path.join(ARTIFACTS_DIR, "scaler_INJUSDT.pkl")
    save_scaler(scaler, scaler_path)

    return df_train_scaled, df_val_scaled, df_test_scaled, scaler


if __name__ == "__main__":
    preprocess_data()