"""評估指標計算。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from ..utils.logger import get_logger

logger = get_logger(__name__)


def compute_binary_metrics(
    normal_scores: np.ndarray,
    attack_scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """以正常+攻擊兩組分數計算完整二元分類指標。"""
    all_scores = np.concatenate([normal_scores, attack_scores])
    all_labels = np.concatenate(
        [np.zeros(len(normal_scores), dtype=int), np.ones(len(attack_scores), dtype=int)]
    )
    preds = (all_scores > threshold).astype(int)

    report = classification_report(
        all_labels,
        preds,
        target_names=["Normal", "Attack"],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(all_labels, preds).tolist()

    metrics: dict[str, Any] = {
        "threshold": float(threshold),
        "n_normal": int(len(normal_scores)),
        "n_attack": int(len(attack_scores)),
        "classification_report": report,
        "confusion_matrix": cm,
    }

    if len(attack_scores) > 0:
        metrics["auc_roc"] = float(roc_auc_score(all_labels, all_scores))
        metrics["auc_pr"] = float(average_precision_score(all_labels, all_scores))
    else:
        metrics["auc_roc"] = None
        metrics["auc_pr"] = None
        logger.warning("attack_scores 為空，AUC-ROC / AUC-PR 設為 None")

    return metrics


def per_label_anomaly_accuracy(
    y_label: np.ndarray,
    y_pred_attack: np.ndarray,
    *,
    benign_value: str = "BENIGN",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """逐 CIC ``Label`` 的推論正判率（適用 one-class 二元異常輸出）。

    - 真值為 ``BENIGN``：正確 = 預測為正常（``pred_attack == 0``）。
    - 真值為非 BENIGN：正確 = 預測為攻擊（``pred_attack == 1``）。

    Returns:
        各標籤列資料表，以及整體二元指標（僅使用有標籤列）。
    """
    lab = np.asarray(y_label, dtype=object)
    prd = np.asarray(y_pred_attack, dtype=int).reshape(-1)
    if len(lab) != len(prd):
        raise ValueError("label 與 pred 長度不一致")

    rows: list[dict[str, float | int | str]] = []
    order = sorted({str(x) for x in lab})
    for raw in order:
        mask = np.array([str(x) == raw for x in lab])
        n = int(mask.sum())
        if n == 0:
            continue
        if str(raw).strip() == str(benign_value).strip():
            correct = int((prd[mask] == 0).sum())
            acc = float(correct / n)
        else:
            correct = int((prd[mask] == 1).sum())
            acc = float(correct / n)
        rows.append({"label": raw, "n": n, "correct": correct, "accuracy": acc})

    out_df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["label", "n", "correct", "accuracy"])

    yb = np.array(
        [
            0 if str(l).strip() == str(benign_value).strip() else 1
            for l in lab
        ],
        dtype=int,
    )
    overall: dict[str, float] = {}
    if len(yb):
        overall["binary_accuracy"] = float((yb == prd).mean())
        tp = int(((yb == 1) & (prd == 1)).sum())
        tn = int(((yb == 0) & (prd == 0)).sum())
        fp = int(((yb == 0) & (prd == 1)).sum())
        fn = int(((yb == 1) & (prd == 0)).sum())
        overall["tp"] = float(tp)
        overall["tn"] = float(tn)
        overall["fp"] = float(fp)
        overall["fn"] = float(fn)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        overall["precision"] = float(prec)
        overall["recall"] = float(rec)
        overall["f1"] = float(2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    return out_df, overall


def per_attack_breakdown(
    attack_scores: np.ndarray,
    attack_labels: np.ndarray,
    threshold: float,
    *,
    min_reliable_count: int = 30,
) -> dict[str, dict[str, float]]:
    """逐攻擊類型計算 detection rate（= recall）。"""
    breakdown: dict[str, dict[str, float]] = {}
    if len(attack_scores) == 0:
        return breakdown

    detected = attack_scores > threshold
    unique = sorted(set(map(str, attack_labels)))
    for label in unique:
        mask = np.array([str(l) == label for l in attack_labels])
        n = int(mask.sum())
        if n == 0:
            continue
        d = int(detected[mask].sum())
        breakdown[label] = {
            "count": n,
            "detected": d,
            "detection_rate": float(d / n),
            "reliable": n >= int(min_reliable_count),
        }
    return breakdown


def per_attack_breakdown_to_dataframe(
    breakdown: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """將 per_attack 字典轉成表格（含樣本是否達可靠門檻）。"""
    if not breakdown:
        return pd.DataFrame(
            columns=["attack", "count", "detected", "detection_rate", "reliable"]
        )
    rows = []
    for label, stats in breakdown.items():
        rows.append(
            {
                "attack": label,
                "count": int(stats["count"]),
                "detected": int(stats["detected"]),
                "detection_rate": float(stats["detection_rate"]),
                "reliable": bool(stats.get("reliable", True)),
            }
        )
    return pd.DataFrame(rows).sort_values("count", ascending=False)


def subsample_binary_scores_for_plots(
    normal_scores: np.ndarray,
    attack_scores: np.ndarray,
    attack_labels: np.ndarray | None,
    max_samples: int | None,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, bool]:
    """僅供繪圖用：分層抽樣正常/攻擊分數；指標計算應使用未抽樣的全量資料。

    Returns:
        (normal_plot, attack_plot, labels_plot, was_subsampled)
    """
    if max_samples is None or int(max_samples) <= 0:
        return normal_scores, attack_scores, attack_labels, False

    max_samples = int(max_samples)
    n_normal = len(normal_scores)
    n_attack = len(attack_scores)
    n_total = n_normal + n_attack
    if n_total <= max_samples:
        return normal_scores, attack_scores, attack_labels, False

    rng = np.random.default_rng(seed)
    if n_attack == 0:
        n_normal_plot = min(n_normal, max_samples)
        idx = rng.choice(n_normal, size=n_normal_plot, replace=False)
        return normal_scores[idx], attack_scores, attack_labels, True

    if n_normal == 0:
        n_attack_plot = min(n_attack, max_samples)
        idx = rng.choice(n_attack, size=n_attack_plot, replace=False)
        lab_plot = attack_labels[idx] if attack_labels is not None else None
        return normal_scores, attack_scores[idx], lab_plot, True

    attack_frac = n_attack / n_total
    n_attack_plot = int(round(max_samples * attack_frac))
    n_attack_plot = max(1, min(n_attack_plot, n_attack))
    n_normal_plot = max_samples - n_attack_plot
    if n_normal_plot < 1:
        n_normal_plot = 1
    n_normal_plot = min(n_normal_plot, n_normal)
    slack = max_samples - n_normal_plot - n_attack_plot
    if slack > 0:
        if n_normal - n_normal_plot >= n_attack - n_attack_plot:
            n_normal_plot = min(n_normal, n_normal_plot + slack)
        else:
            n_attack_plot = min(n_attack, n_attack_plot + slack)

    idx_n = rng.choice(n_normal, size=n_normal_plot, replace=False)
    idx_a = rng.choice(n_attack, size=n_attack_plot, replace=False)
    lab_plot = attack_labels[idx_a] if attack_labels is not None else None
    return normal_scores[idx_n], attack_scores[idx_a], lab_plot, True


def save_metrics_json(metrics: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    logger.info("Saved metrics -> %s", path)
