## 1. Project Overview

**Goal:**
Train a small transformer model to predict short-term future returns of the `INJUSDT` perpetual/spot market using 5-minute OHLCV + order-flow data.

**Key points:**

* Single coin: `INJUSDT`
* Timeframe: 5-minute candles
* Dataset: ~50k candles from `data/INJUSDT.parquet`
* Task: predict log-return H steps into the future (e.g., H = 12 → 1-hour ahead) and classify direction (down / flat / up).
* Model: encoder-only transformer (causal self-attention, GPT-style) built on engineered features.

---

## 2. Data Source & Raw Schema

**Input file:**

```text
data/INJUSDT.parquet
```

**Columns (per row, one 5m candle):**

* `open_time` (int or datetime) – candle open timestamp
* `open` (float)
* `high` (float)
* `low` (float)
* `close` (float)
* `volume` (float) – base asset volume
* `close_time` (int or datetime) – candle close timestamp
* `quote_volume` (float) – quote asset volume (USDT)
* `trade_count` (int) – number of trades
* `taker_buy_base` (float) – base asset volume bought by takers
* `taker_buy_quote` (float) – quote asset volume bought by takers

Assume data is sorted by `open_time` ascending.

---

## 3. Feature Engineering Specification

We derive a 15-dimensional feature vector per candle, based on:

* Price action
* Volume & order flow
* Volatility / regime
* Temporal (time-of-day, day-of-week)

All feature engineering is done in pandas, then converted to numpy/tensors.

### 3.1. Constants & window sizes

Define hyperparameters (e.g. in `config.py`):

```python
SEQ_LEN = 256       # context window length
HORIZON = 12        # prediction horizon (12 * 5m = 1 hour)
ATR_WINDOW = 14
RSI_WINDOW = 14
BB_WINDOW = 20
VOL_Z_WINDOW = 288  # 288 * 5m ≈ 1 day
```

### 3.2. Helper: Safe division

To avoid division by zero, use:

```python
EPS = 1e-8
safe_div = lambda a, b: a / (b + EPS)
```

### 3.3. Price Action Features

**Input columns used:** `open`, `high`, `low`, `close`

1. **Log return of close**

```python
df["log_ret_close"] = np.log(safe_div(df["close"], df["close"].shift(1)))
```

2. **High–low ratio (intra-candle range)**

```python
df["hl_ratio"] = safe_div(df["high"] - df["low"], df["close"])
```

3. **Close position in the candle range**

```python
range_ = df["high"] - df["low"]
df["close_position"] = safe_div(df["close"] - df["low"], range_)
df["close_position"] = df["close_position"].clip(lower=0.0, upper=1.0)
# For flat candles (high == low), close_position becomes 0 by safe_div; optionally set 0.5.
```

### 3.4. Volume & Liquidity Features

**Input columns:** `volume`, `quote_volume`, `trade_count`, `taker_buy_base`

First compute rolling mean/std for z-scores:

```python
def rolling_zscore(series, window):
    mean = series.rolling(window=window, min_periods=window).mean()
    std = series.rolling(window=window, min_periods=window).std()
    return (series - mean) / (std + EPS)

df["volume_z"] = rolling_zscore(df["volume"], VOL_Z_WINDOW)
df["quote_volume_z"] = rolling_zscore(df["quote_volume"], VOL_Z_WINDOW)
```

**Taker buy ratio**

```python
df["taker_buy_ratio"] = safe_div(df["taker_buy_base"], df["volume"])
df["taker_buy_ratio"] = df["taker_buy_ratio"].clip(lower=0.0, upper=1.0)
```

**Average trade size (z-score)**

```python
avg_trade_size = safe_div(df["volume"], df["trade_count"].replace(0, np.nan))
df["avg_trade_size_z"] = rolling_zscore(avg_trade_size, VOL_Z_WINDOW)
```

### 3.5. Order Flow Bias

**Buy-sell imbalance** (maps [0,1] → [-1,1]):

* Taker sell volume ≈ `volume - taker_buy_base`
* Imbalance ≈ `(taker_buy_base - taker_sell_base) / volume`

Simplified:

```python
df["buy_sell_imbalance"] = (2.0 * df["taker_buy_base"] / (df["volume"] + EPS)) - 1.0
df["buy_sell_imbalance"] = df["buy_sell_imbalance"].clip(-1.0, 1.0)
```

### 3.6. Volatility & Regime Features

**ATR (Average True Range)**

Use standard definition:

* `tr1 = high - low`
* `tr2 = |high - prev_close|`
* `tr3 = |low - prev_close|`
* `true_range = max(tr1, tr2, tr3)`

```python
prev_close = df["close"].shift(1)
tr1 = df["high"] - df["low"]
tr2 = (df["high"] - prev_close).abs()
tr3 = (df["low"] - prev_close).abs()
true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

atr = true_range.rolling(window=ATR_WINDOW, min_periods=ATR_WINDOW).mean()
df["atr_rel"] = safe_div(atr, df["close"])
```

**RSI (14-period)**

Typical RSI using gains/losses:

```python
delta = df["close"].diff()
gain = delta.clip(lower=0.0)
loss = -delta.clip(upper=0.0)

avg_gain = gain.rolling(RSI_WINDOW, min_periods=RSI_WINDOW).mean()
avg_loss = loss.rolling(RSI_WINDOW, min_periods=RSI_WINDOW).mean()

rs = avg_gain / (avg_loss + EPS)
rsi = 100.0 - (100.0 / (1.0 + rs))

df["rsi_norm"] = rsi / 100.0  # scale to [0,1]
```

**Bollinger Band position (20, 2σ)**

```python
mid = df["close"].rolling(BB_WINDOW, min_periods=BB_WINDOW).mean()
std = df["close"].rolling(BB_WINDOW, min_periods=BB_WINDOW).std()
upper = mid + 2.0 * std
lower = mid - 2.0 * std

df["bb_position"] = safe_div(df["close"] - mid, upper - lower)
# This is unbounded-ish; clip to reduce extreme outliers:
df["bb_position"] = df["bb_position"].clip(-5.0, 5.0)
```

### 3.7. Temporal Features

**Input:** `open_time` (assume ms since epoch or datetime)

Convert to datetime UTC:

```python
df["open_time_dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True) \
    if np.issubdtype(df["open_time"].dtype, np.number) \
    else pd.to_datetime(df["open_time"], utc=True)

df["hour"] = df["open_time_dt"].dt.hour
df["day_of_week"] = df["open_time_dt"].dt.dayofweek
```

Compute cyclical encodings:

```python
df["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24.0)
df["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24.0)

df["sin_dow"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
df["cos_dow"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)
```

### 3.8. Final Feature Vector

Per timestep, features (15 dim):

```python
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
```

Drop rows where any of these are NaN (early history):

```python
df = df.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
```

---

## 4. Targets, Splitting & Dataset Construction

### 4.1. Target Definition

We predict **H-step ahead log return** and a **3-class label**.

For index `t`:

```python
H = HORIZON  # e.g. 12

df["log_ret_future"] = np.log(safe_div(df["close"].shift(-H), df["close"]))
```

Classification thresholds:

```python
UP_TH = 0.001   # +0.1%
DOWN_TH = -0.001

def direction_label(r):
    if r > UP_TH:
        return 2  # up
    elif r < DOWN_TH:
        return 0  # down
    else:
        return 1  # flat

df["direction_label"] = df["log_ret_future"].apply(direction_label)
```

We must drop the last `H` rows (no future data):

```python
max_valid_idx = len(df) - H
df = df.iloc[:max_valid_idx].reset_index(drop=True)
```

### 4.2. Train / Val / Test Split (Chronological, No Leakage)

Use chronological split (no shuffle) to simulate real-time usage.

Example:

* Train: 60%
* Val:   20%
* Test:  20%

```python
N = len(df)
train_end = int(N * 0.6)
val_end = int(N * 0.8)

df_train = df.iloc[:train_end]
df_val = df.iloc[train_end:val_end]
df_test = df.iloc[val_end:]
```

### 4.3. Scaling / Normalization (No Leakage)

Fit scalers **only on training set**, then apply to val/test.

Since most features are already normalized (z-scores, ratios), this can be optional, but we can still standardize:

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaler.fit(df_train[FEATURE_COLUMNS])

df_train_scaled = df_train.copy()
df_val_scaled = df_val.copy()
df_test_scaled = df_test.copy()

df_train_scaled[FEATURE_COLUMNS] = scaler.transform(df_train[FEATURE_COLUMNS])
df_val_scaled[FEATURE_COLUMNS]   = scaler.transform(df_val[FEATURE_COLUMNS])
df_test_scaled[FEATURE_COLUMNS]  = scaler.transform(df_test[FEATURE_COLUMNS])
```

Persist `scaler` to disk (`artifacts/scaler_INJUSDT.pkl`) for inference.

### 4.4. Sequence Dataset

We use sliding windows of length `SEQ_LEN` to form input sequences.

For each valid index `i`:

* Input window: `X = features[i - SEQ_LEN + 1 : i + 1]`
* Target: `y_reg = log_ret_future[i]`, `y_cls = direction_label[i]`

Valid indices start at `i = SEQ_LEN - 1` up to `len(df_subset) - 1`.

**PyTorch Dataset (per split):** (in `data/dataset.py`)

```python
class TimeSeriesWindowDataset(torch.utils.data.Dataset):
    def __init__(self, df, feature_cols, seq_len, target_col_reg, target_col_cls):
        self.df = df
        self.feature_cols = feature_cols
        self.seq_len = seq_len
        self.target_col_reg = target_col_reg
        self.target_col_cls = target_col_cls

        self.max_index = len(df) - 1
        self.start_index = seq_len - 1

        self.indices = np.arange(self.start_index, self.max_index + 1)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i = self.indices[idx]
        start = i - self.seq_len + 1
        end = i + 1

        x = self.df.iloc[start:end][self.feature_cols].values.astype(np.float32)
        y_reg = np.float32(self.df.iloc[i][self.target_col_reg])
        y_cls = int(self.df.iloc[i][self.target_col_cls])

        return x, y_reg, y_cls
```

Use separate instances for train/val/test with the scaled dataframes.

**DataLoaders:** (in `train.py` or `data/dataloader.py`)

```python
train_dataset = TimeSeriesWindowDataset(df_train_scaled, FEATURE_COLUMNS, SEQ_LEN, "log_ret_future", "direction_label")
val_dataset   = TimeSeriesWindowDataset(df_val_scaled, FEATURE_COLUMNS, SEQ_LEN, "log_ret_future", "direction_label")
test_dataset  = TimeSeriesWindowDataset(df_test_scaled, FEATURE_COLUMNS, SEQ_LEN, "log_ret_future", "direction_label")

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, drop_last=True)
val_loader   = DataLoader(val_dataset, batch_size=64, shuffle=False, drop_last=False)
test_loader  = DataLoader(test_dataset, batch_size=64, shuffle=False, drop_last=False)
```

---

## 5. Model Architecture (PyTorch Transformer)

Use an encoder-only transformer with causal masking and a joint regression+classification head.

### 5.1. Positional Encoding

Classic sinusoidal PE (e.g., `models/positional_encoding.py`):

```python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=10000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]
```

### 5.2. Transformer Model

In `models/transformer.py`:

```python
class INJTransformer(nn.Module):
    def __init__(self, feature_dim=15, d_model=64, nhead=4, num_layers=4, dim_feedforward=256, dropout=0.1):
        super().__init__()

        self.input_proj = nn.Linear(feature_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.reg_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1)
        )

        self.cls_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 3)
        )

    def forward(self, x):
        # x: [batch, seq_len, feature_dim]
        x = self.input_proj(x)          # [B, L, d_model]
        x = self.pos_encoder(x)         # add positional enc

        seq_len = x.size(1)
        # Causal mask: [L, L] with True for positions that should be masked (future)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()

        h = self.transformer(x, mask=mask)  # [B, L, d_model]
        last = h[:, -1, :]                  # [B, d_model]

        reg = self.reg_head(last).squeeze(-1)  # [B]
        logits = self.cls_head(last)           # [B, 3]

        return reg, logits
```

---

## 6. Training Procedure & Best Practices

### 6.1. Loss Functions

Joint loss: regression + classification.

In `utils/losses.py`:

```python
class JointLoss(nn.Module):
    def __init__(self, lambda_reg=1.0, lambda_cls=1.0):
        super().__init__()
        self.reg_loss = nn.SmoothL1Loss()  # Huber
        self.cls_loss = nn.CrossEntropyLoss()
        self.lambda_reg = lambda_reg
        self.lambda_cls = lambda_cls

    def forward(self, reg_pred, reg_target, cls_logits, cls_target):
        loss_reg = self.reg_loss(reg_pred, reg_target)
        loss_cls = self.cls_loss(cls_logits, cls_target)
        return self.lambda_reg * loss_reg + self.lambda_cls * loss_cls, loss_reg, loss_cls
```

### 6.2. Optimizer & Scheduler

* Optimizer: `AdamW`
* LR: e.g. `1e-4`
* Weight decay: e.g. `1e-4`
* Scheduler: `ReduceLROnPlateau` or cosine.

### 6.3. Training Loop with Logging

In `train.py`:

* Use `tqdm` to show per-batch progress.
* Every N steps, log:

  * total_loss
  * reg_loss
  * cls_loss
* At the end of each epoch:

  * compute validation loss and metrics
  * log them
  * save best checkpoint based on validation loss.

Also optional: integrate TensorBoard (`SummaryWriter`).

Skeleton:

```python
for epoch in range(num_epochs):
    model.train()
    for batch in tqdm(train_loader, desc=f"Epoch {epoch} [train]"):
        x, y_reg, y_cls = [b.to(device) for b in batch]

        optimizer.zero_grad()
        reg_pred, cls_logits = model(x)
        loss, loss_reg, loss_cls = criterion(reg_pred, y_reg, cls_logits, y_cls)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # log to console or tensorboard
        ...

    # validation phase
    model.eval()
    with torch.no_grad():
        val_loss_total = 0.0
        ...
        for batch in tqdm(val_loader, desc=f"Epoch {epoch} [val]"):
            ...

    # scheduler on val_loss_total
    scheduler.step(val_loss_total)

    # early stopping & checkpointing
    if val_loss_total < best_val_loss:
        best_val_loss = val_loss_total
        torch.save(model.state_dict(), "checkpoints/INJUSDT_transformer_best.pt")
```

### 6.4. Checkpoints & Early Stopping

* Store checkpoints in `checkpoints/` folder:

  * `INJUSDT_transformer_best.pt` – best validation loss
  * `INJUSDT_transformer_last.pt` – last epoch

**Early stopping:** recommended:

* Track `best_val_loss`
* If no improvement for `patience` epochs (e.g. 10), stop training early.

Implementation: `utils/early_stopping.py` class that monitors metric and returns a boolean.

---

## 7. Evaluation

After training, evaluate on **test set**.

### 7.1. Regression Metrics

* Mean Squared Error (MSE)
* Mean Absolute Error (MAE)

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error

mse = mean_squared_error(y_true_reg, y_pred_reg)
mae = mean_absolute_error(y_true_reg, y_pred_reg)
```

### 7.2. Directional Metrics

From predicted regression and/or class logits:

* Direction from regression: `sign(y_pred_reg)` vs `sign(y_true_reg)`
* Direction from classification: `argmax(logits)` vs `direction_label`

Metrics:

* Overall accuracy
* Confusion matrix
* Per-class precision/recall (optional)

```python
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

acc = accuracy_score(y_true_cls, y_pred_cls)
cm = confusion_matrix(y_true_cls, y_pred_cls)
report = classification_report(y_true_cls, y_pred_cls)
```

### 7.3. Simple Strategy Metric (Optional but Useful)

To see if signal is non-random, you can simulate:

* Long-only when predicted class is `up`, flat otherwise.
* Compute cumulative return and Sharpe ratio.

This goes in `eval.py` or `utils/backtest.py`.

---

## 8. Suggested File / Module Layout

A clean layout for the repo:

```text
project_root/
│
├── data/
│   └── INJUSDT.parquet
│
├── checkpoints/
│   ├── INJUSDT_transformer_best.pt
│   └── INJUSDT_transformer_last.pt
│
├── config.py                # global hyperparameters & paths
├── train.py                 # main training entrypoint
├── eval.py                  # evaluation & backtesting
│
├── dataset/
│   ├── preprocess.py        # load parquet, feature engineering, splits, scaler saving
│   └── dataset.py           # TimeSeriesWindowDataset
│
├── models/
│   ├── positional_encoding.py
│   └── transformer.py       # INJTransformer model
│
├── utils/
│   ├── losses.py            # JointLoss
│   ├── metrics.py           # helper metrics functions
│   ├── early_stopping.py
│   └── logging.py           # tensorboard setup, logging helpers
│
└── artifacts/
    └── scaler_INJUSDT.pkl   # sklearn StandardScaler for features
```

---

## 9. Best Practices & No-Leakage Checklist

Engineer should explicitly check:

1. **Chronological splits**: train/val/test split in time order, no shuffling before split.
2. **Indicator computation**:

   * Rolling stats (ATR, RSI, Bollinger, z-scores) use only past values by definition.
   * It’s safe to compute across the entire dataset once, then split.
3. **Scaler fit only on `df_train`**:

   * Apply fitted scaler to val/test.
   * Save the scaler.
4. **Sequence construction**:

   * For each sample, the input window ends at time `t` and target is at `t+H`. No future info in the window.
5. **Causal mask** in transformer ensures each timestep only attends to past and present, not future.
6. **No random shuffle across time before building sequences**:

   * You can shuffle *indices of sequences* in the training dataset, but each sequence itself must preserve chronological order.