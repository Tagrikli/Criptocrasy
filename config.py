# Hyperparameters and paths for the INJUSDT transformer model

# Sequence and prediction parameters
SEQ_LEN = 256       # context window length
HORIZON = 12        # prediction horizon (12 * 5m = 1 hour)

# Window sizes for indicators
ATR_WINDOW = 14
RSI_WINDOW = 14
BB_WINDOW = 20
VOL_Z_WINDOW = 288  # 288 * 5m ≈ 1 day

# Epsilon for safe division
EPS = 1e-8

# Thresholds for direction classification
UP_TH = 0.001   # +0.1%
DOWN_TH = -0.001

# Feature columns list
FEATURE_COLUMNS = [
    "log_ret_close",
    "hl_ratio",
    "close_position",
    "volume_z",
    "quote_volume_z",
    "taker_buy_ratio",
    "avg_trade_size_z",
    "buy_sell_imbalance",
    "atr_rel",
    "rsi_norm",
    "bb_position",
    "sin_hour",
    "cos_hour",
    "sin_dow",
    "cos_dow",
]

# Paths
DATA_PATH = "data/INJUSDT.parquet"
CHECKPOINTS_DIR = "checkpoints/"
ARTIFACTS_DIR = "artifacts/"