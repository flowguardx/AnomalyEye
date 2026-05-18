"""Transformer Autoencoder（進階對比模型）。

實作策略：
- 將每筆 flow 的特徵向量視為 token 序列（每個特徵 = 1 個 token，d_model=1 後投影）
- 透過 nn.TransformerEncoder 編碼，再經線性 decoder 重建回原始向量
- 與 MLP AE 共用相同的 train/score API（在 train.py 中重用）
"""
from __future__ import annotations

import torch
from torch import nn


class TransformerAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model({d_model}) 必須能被 nhead({nhead}) 整除")

        self.input_dim = input_dim
        self.d_model = d_model

        self.feature_embed = nn.Linear(1, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, input_dim, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, input_dim) -> tokenize 為 (batch, input_dim, 1)
        tokens = x.unsqueeze(-1)
        embedded = self.feature_embed(tokens) + self.pos_embed
        encoded = self.encoder(embedded)
        decoded = self.decoder(encoded).squeeze(-1)  # (batch, input_dim)
        return decoded
