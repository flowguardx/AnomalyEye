"""無監督異常分數 + 監督式二元分類器（類別權重 / SMOTE 訓練）的混合偵測。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from ..utils.logger import get_logger

logger = get_logger(__name__)

SupervisedKind = Literal["logistic", "random_forest", "hist_gradient"]


def train_supervised_detector(
    X: np.ndarray,
    y: np.ndarray,
    *,
    kind: SupervisedKind = "random_forest",
    class_weight: str | None = "balanced",
    random_state: int = 42,
    max_train_samples: int | None = 100_000,
) -> Any:
    """訓練二元監督模型（y: 0=正常, 1=攻擊）。"""
    if len(X) == 0:
        raise ValueError("監督訓練資料為空")

    X_fit, y_fit = X, y
    if max_train_samples and len(X_fit) > max_train_samples:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X_fit), size=max_train_samples, replace=False)
        X_fit, y_fit = X_fit[idx], y_fit[idx]

    kind = kind.lower()
    if kind == "logistic":
        model = LogisticRegression(
            class_weight=class_weight,
            max_iter=500,
            random_state=random_state,
            n_jobs=-1,
        )
    elif kind == "hist_gradient":
        model = HistGradientBoostingClassifier(
            max_iter=200,
            random_state=random_state,
            class_weight=class_weight if class_weight else None,
        )
    else:
        model = RandomForestClassifier(
            n_estimators=200,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=-1,
            max_depth=20,
        )

    model.fit(X_fit, y_fit)
    logger.info(
        "監督混合模型 [%s]：train=%d (attack=%d benign=%d)",
        kind,
        len(y_fit),
        int((y_fit == 1).sum()),
        int((y_fit == 0).sum()),
    )
    return model


def supervised_attack_probability(model: Any, X: np.ndarray) -> np.ndarray:
    """回傳 P(攻擊) ∈ [0,1]，供與無監督分數融合。"""
    if len(X) == 0:
        return np.empty((0,), dtype=np.float64)
    proba = model.predict_proba(X)
    if proba.shape[1] == 1:
        return np.zeros(len(X), dtype=np.float64)
    classes = list(model.classes_)
    attack_idx = 1 if 1 in classes else int(np.argmax(classes))
    return proba[:, attack_idx].astype(np.float64)


def fuse_anomaly_scores(
    unsupervised: np.ndarray,
    supervised_prob: np.ndarray,
    *,
    weight_unsupervised: float = 0.6,
) -> np.ndarray:
    """線性融合：``w * norm(unsup) + (1-w) * P(attack)``。"""
    w = float(weight_unsupervised)
    w = min(max(w, 0.0), 1.0)
    u = np.asarray(unsupervised, dtype=np.float64).reshape(-1)
    s = np.asarray(supervised_prob, dtype=np.float64).reshape(-1)
    if len(u) != len(s):
        raise ValueError("無監督與監督分數長度不一致")
    if len(u) == 0:
        return u
    u_min, u_max = float(u.min()), float(u.max())
    if u_max > u_min:
        u_norm = (u - u_min) / (u_max - u_min)
    else:
        u_norm = np.zeros_like(u)
    return (w * u_norm + (1.0 - w) * s).astype(np.float64)


def save_hybrid_model(model: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("已保存混合監督模型 -> %s", path)


def load_hybrid_model(path: str | Path) -> Any:
    return joblib.load(Path(path))
