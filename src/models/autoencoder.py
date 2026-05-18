"""MLP Autoencoder（主模型）。

- 對稱式 Encoder / Decoder，可由 config 設定 hidden_dims、bottleneck_dim
- 訓練只用 BENIGN 流量（One-class 學習）
- 異常分數 = 每筆樣本的 MSE 重建誤差
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..utils.logger import get_logger

logger = get_logger(__name__)


def _activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "tanh":
        return nn.Tanh()
    if name == "leakyrelu":
        return nn.LeakyReLU(0.1)
    raise ValueError(f"未知 activation：{name}")


class AnomalyAutoencoder(nn.Module):
    """對稱式 MLP Autoencoder。"""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (32, 16),
        bottleneck_dim: int = 8,
        dropout: float = 0.0,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim 必須 > 0")

        act_fn = activation

        encoder_layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            encoder_layers.append(nn.Linear(prev, h))
            encoder_layers.append(_activation(act_fn))
            if dropout > 0:
                encoder_layers.append(nn.Dropout(dropout))
            prev = h
        encoder_layers.append(nn.Linear(prev, bottleneck_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers: list[nn.Module] = []
        prev = bottleneck_dim
        for h in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(prev, h))
            decoder_layers.append(_activation(act_fn))
            if dropout > 0:
                decoder_layers.append(nn.Dropout(dropout))
            prev = h
        decoder_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


@dataclass
class TrainHistory:
    train_loss: list[float]
    val_loss: list[float]


def train_autoencoder(
    model: nn.Module,
    X_train: np.ndarray,
    X_val: np.ndarray | None = None,
    *,
    epochs: int = 50,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    early_stopping_patience: int | None = None,
    grad_clip: float | None = 1.0,
    device: str = "cpu",
) -> TrainHistory:
    """以 MSE 訓練 Autoencoder。回傳每個 epoch 的 train / val loss。

    Args:
        grad_clip: 若非 None，對 model 參數套用 L2 norm clipping。
            重尾分布資料（如 CIC-IDS-2017 的 Flow Bytes/s）容易造成梯度爆炸，
            建議至少 1.0。
    """
    model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    criterion = nn.MSELoss()

    train_ds = TensorDataset(torch.from_numpy(X_train).float())
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=False
    )

    has_val = X_val is not None and len(X_val) > 0
    # 不能整批送 GPU：大 batch 會在 Transformer attention kernel 觸發
    # `CUDA error: invalid configuration argument`（grid 維度超限）。
    # 與訓練一致，val 也分 mini-batch 推論。
    val_ds = (
        TensorDataset(torch.from_numpy(X_val).float()) if has_val else None
    )
    val_loader = (
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)
        if val_ds is not None else None
    )

    history = TrainHistory(train_loss=[], val_loss=[])
    best_val = float("inf")
    best_state: dict | None = None
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_samples = 0
        for (batch,) in train_loader:
            batch = batch.to(device)
            recon = model(batch)
            loss = criterion(recon, batch)

            optimizer.zero_grad()
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            epoch_loss += loss.item() * batch.size(0)
            n_samples += batch.size(0)
        train_loss = epoch_loss / max(n_samples, 1)
        history.train_loss.append(train_loss)

        val_loss = float("nan")
        if has_val and val_loader is not None:
            model.eval()
            val_sum = 0.0
            val_n = 0
            with torch.no_grad():
                for (batch,) in val_loader:
                    batch = batch.to(device)
                    recon = model(batch)
                    val_sum += criterion(recon, batch).item() * batch.size(0)
                    val_n += batch.size(0)
            val_loss = val_sum / max(val_n, 1)
            history.val_loss.append(val_loss)

            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            logger.info(
                "Epoch %3d/%d | train=%.6f | val=%.6f",
                epoch, epochs, train_loss, val_loss,
            )

        if (
            early_stopping_patience is not None
            and has_val
            and stale >= early_stopping_patience
        ):
            logger.info("Early stop @ epoch %d (best val=%.6f)", epoch, best_val)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return history


@torch.no_grad()
def autoencoder_scores(
    model: nn.Module, X: np.ndarray, *, batch_size: int = 1024, device: str = "cpu"
) -> np.ndarray:
    """以重建誤差（per-sample MSE）作為異常分數。"""
    if len(X) == 0:
        return np.empty((0,), dtype=np.float64)

    model.to(device)
    model.eval()
    scores: list[np.ndarray] = []
    for start in range(0, len(X), batch_size):
        chunk = torch.from_numpy(X[start:start + batch_size]).float().to(device)
        recon = model(chunk)
        mse = torch.mean((chunk - recon) ** 2, dim=1)
        scores.append(mse.detach().cpu().numpy())
    return np.concatenate(scores, axis=0)
