import torch
import torch.nn as nn
from .positional_encoding import PositionalEncoding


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