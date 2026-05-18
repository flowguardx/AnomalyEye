"""視覺化（重建誤差分布、ROC、PR、訓練曲線）。"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 無頭環境也能存圖

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc,
    precision_recall_curve,
    roc_curve,
)

from ..utils.logger import get_logger

logger = get_logger(__name__)


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def plot_score_distribution(
    normal_scores: np.ndarray,
    attack_scores: np.ndarray,
    threshold: float,
    path: str | Path,
    *,
    title: str = "Anomaly Score Distribution",
    log_x: bool = True,
) -> None:
    path = Path(path)
    _ensure_parent(path)

    fig, ax = plt.subplots(figsize=(10, 5))
    bins = 100

    if log_x:
        eps = 1e-12
        all_pos = np.concatenate([
            normal_scores[normal_scores > 0],
            attack_scores[attack_scores > 0],
        ])
        if len(all_pos) > 0:
            lo = max(all_pos.min(), eps)
            hi = max(all_pos.max(), lo * 10)
            bins = np.logspace(np.log10(lo), np.log10(hi), 100)
            ax.set_xscale("log")

    ax.hist(normal_scores, bins=bins, alpha=0.6, label="Normal", color="#3b82f6")
    if len(attack_scores) > 0:
        ax.hist(attack_scores, bins=bins, alpha=0.6, label="Attack", color="#ef4444")
    ax.axvline(threshold, color="black", linestyle="--", label=f"Threshold={threshold:.4g}")

    ax.set_xlabel("Reconstruction Error / Anomaly Score")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved figure -> %s", path)


def plot_roc_curve(
    normal_scores: np.ndarray,
    attack_scores: np.ndarray,
    path: str | Path,
    *,
    title: str = "ROC Curve",
) -> None:
    if len(attack_scores) == 0:
        logger.warning("沒有攻擊樣本，略過 ROC 繪製。")
        return

    path = Path(path)
    _ensure_parent(path)

    y_true = np.concatenate(
        [np.zeros(len(normal_scores)), np.ones(len(attack_scores))]
    )
    y_score = np.concatenate([normal_scores, attack_scores])
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc_value = float(auc(fpr, tpr))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, label=f"AUC = {auc_value:.4f}", color="#2563eb")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved figure -> %s", path)


def plot_pr_curve(
    normal_scores: np.ndarray,
    attack_scores: np.ndarray,
    path: str | Path,
    *,
    title: str = "Precision-Recall Curve",
) -> None:
    if len(attack_scores) == 0:
        logger.warning("沒有攻擊樣本，略過 PR 繪製。")
        return

    path = Path(path)
    _ensure_parent(path)

    y_true = np.concatenate(
        [np.zeros(len(normal_scores)), np.ones(len(attack_scores))]
    )
    y_score = np.concatenate([normal_scores, attack_scores])
    precision, recall, _ = precision_recall_curve(y_true, y_score)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(recall, precision, color="#16a34a")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved figure -> %s", path)


def plot_training_curve(
    train_loss: list[float],
    val_loss: list[float],
    path: str | Path,
    *,
    title: str = "Training Loss",
) -> None:
    path = Path(path)
    _ensure_parent(path)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, len(train_loss) + 1), train_loss, label="train", color="#2563eb")
    if val_loss:
        ax.plot(range(1, len(val_loss) + 1), val_loss, label="val", color="#ef4444")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved figure -> %s", path)
