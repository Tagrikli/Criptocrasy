import torch.utils.data
import numpy as np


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