"""異常分數的閾值決定策略。"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve


def choose_threshold(
    normal_scores: np.ndarray,
    attack_scores: np.ndarray | None = None,
    *,
    method: str = "percentile",
    percentile: float = 95.0,
) -> float:
    """決定異常分數閾值。

    支援的 method：
    - percentile：取正常分數的 `percentile`-th 分位數（預設）
    - f1_max    ：以 normal+attack 一起算 PR-curve，挑 F1 最大的閾值（需 attack_scores）
    """
    method = method.lower()

    if method == "percentile":
        if len(normal_scores) == 0:
            raise ValueError("normal_scores 為空，無法計算 percentile 閾值。")
        return float(np.percentile(normal_scores, percentile))

    if method == "f1_max":
        if attack_scores is None or len(attack_scores) == 0:
            raise ValueError("f1_max 需要非空的 attack_scores。")
        scores = np.concatenate([normal_scores, attack_scores])
        labels = np.concatenate(
            [np.zeros(len(normal_scores)), np.ones(len(attack_scores))]
        )
        precision, recall, thresholds = precision_recall_curve(labels, scores)
        f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
        # thresholds 長度比 precision/recall 少 1，因此對齊
        best_idx = int(np.nanargmax(f1[:-1])) if len(thresholds) > 0 else 0
        return float(thresholds[best_idx])

    raise ValueError(f"未知 threshold method：{method}")
