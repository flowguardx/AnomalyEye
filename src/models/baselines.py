"""傳統 Baseline：Isolation Forest 與 One-Class SVM。"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

from ..utils.logger import get_logger

logger = get_logger(__name__)


def train_isolation_forest(
    X: np.ndarray,
    *,
    n_estimators: int = 200,
    contamination: str | float = "auto",
    max_samples: str | int | float = "auto",
    random_state: int = 42,
    n_jobs: int = -1,
) -> IsolationForest:
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples=max_samples,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    logger.info("Training Isolation Forest on shape=%s", X.shape)
    model.fit(X)
    return model


def train_one_class_svm(
    X: np.ndarray,
    *,
    kernel: str = "rbf",
    nu: float = 0.05,
    gamma: str | float = "scale",
    max_train_samples: int | None = 20000,
    random_state: int = 42,
) -> OneClassSVM:
    """訓練 One-Class SVM。

    OC-SVM 對 N 的計算複雜度是 O(N^2)，因此預設會 subsample 至 `max_train_samples`。
    """
    rng = np.random.default_rng(random_state)
    if max_train_samples is not None and len(X) > max_train_samples:
        idx = rng.choice(len(X), size=max_train_samples, replace=False)
        X_fit = X[idx]
        logger.info("OC-SVM subsample %d -> %d", len(X), len(X_fit))
    else:
        X_fit = X

    model = OneClassSVM(kernel=kernel, nu=nu, gamma=gamma)
    logger.info("Training One-Class SVM on shape=%s", X_fit.shape)
    model.fit(X_fit)
    return model


def sklearn_anomaly_scores(model, X: np.ndarray) -> np.ndarray:
    """回傳越大越異常的分數（與 Autoencoder 的 reconstruction error 同向）。

    sklearn 的 `score_samples` 越大代表越正常，因此這裡取負號。
    """
    if len(X) == 0:
        return np.empty((0,), dtype=np.float64)
    return -model.score_samples(X)
