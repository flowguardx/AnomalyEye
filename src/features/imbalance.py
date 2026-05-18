"""類別不平衡：重採樣與監督式補充分割。"""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..utils.logger import get_logger

logger = get_logger(__name__)

ResampleMethod = Literal["none", "smote", "smotetomek"]


def split_attack_for_supervised(
    attack_df: pd.DataFrame,
    fraction: float,
    *,
    label_column: str,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """將攻擊列切出一部分供監督式混合模型訓練，其餘保留於 one-class 測試。"""
    if attack_df.empty or fraction <= 0:
        empty = attack_df.iloc[:0].copy()
        return empty, attack_df

    fraction = min(max(float(fraction), 0.0), 0.9)
    strat = None
    if label_column in attack_df.columns:
        counts = attack_df[label_column].astype(str).value_counts()
        if counts.min() >= 2 and len(counts) > 1:
            strat = attack_df[label_column]

    try:
        sup, test = train_test_split(
            attack_df,
            train_size=fraction,
            random_state=random_state,
            shuffle=True,
            stratify=strat,
        )
    except ValueError:
        sup, test = train_test_split(
            attack_df,
            train_size=fraction,
            random_state=random_state,
            shuffle=True,
        )
    logger.info(
        "攻擊列監督切分：supervised=%d test_attack=%d (fraction=%.2f)",
        len(sup),
        len(test),
        fraction,
    )
    return sup.reset_index(drop=True), test.reset_index(drop=True)


def build_supervised_xy(
    normal_df: pd.DataFrame,
    attack_sup_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    label_column: str,
    binary_column: str,
    max_normal_samples: int | None = None,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """合併正常 train 與攻擊監督子集，回傳 (X, y_binary, y_multiclass_label)。"""
    if normal_df.empty and attack_sup_df.empty:
        raise ValueError("監督訓練資料為空")

    parts = []
    if not normal_df.empty:
        n_df = normal_df
        if max_normal_samples and len(n_df) > max_normal_samples:
            n_df = n_df.sample(n=max_normal_samples, random_state=random_state)
        parts.append(n_df)
    if not attack_sup_df.empty:
        parts.append(attack_sup_df)

    merged = pd.concat(parts, ignore_index=True)
    X = merged[feature_cols].to_numpy(dtype=np.float64)
    y_bin = merged[binary_column].to_numpy(dtype=np.int64)
    y_lab = merged[label_column].to_numpy(dtype=object)
    return X, y_bin, y_lab


def resample_supervised(
    X: np.ndarray,
    y: np.ndarray,
    method: ResampleMethod,
    *,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """對監督訓練集做 SMOTE / SMOTETomek（僅二元 y）。"""
    method = (method or "none").lower()
    if method == "none" or len(X) == 0:
        return X, y

    try:
        if method == "smote":
            from imblearn.over_sampling import SMOTE

            n_pos = int((y == 1).sum())
            if n_pos < 2:
                logger.warning("攻擊樣本 < 2，略過 SMOTE")
                return X, y
            k = max(1, min(5, n_pos - 1))
            sampler = SMOTE(random_state=random_state, k_neighbors=k)
            X_r, y_r = sampler.fit_resample(X, y)
        elif method == "smotetomek":
            from imblearn.combine import SMOTETomek
            from imblearn.over_sampling import SMOTE

            k = min(5, max(1, int((y == 1).sum()) - 1))
            sampler = SMOTETomek(
                random_state=random_state,
                smote=SMOTE(k_neighbors=k, random_state=random_state),
            )
            if (y == 1).sum() < 2:
                logger.warning("攻擊樣本 < 2，略過 SMOTETomek")
                return X, y
            X_r, y_r = sampler.fit_resample(X, y)
        else:
            raise ValueError(f"未知 resample method: {method}")
    except ImportError as exc:
        logger.warning("未安裝 imbalanced-learn，略過 %s：%s", method, exc)
        return X, y
    except Exception as exc:  # noqa: BLE001
        logger.warning("重採樣失敗 (%s)，使用原始資料：%s", method, exc)
        return X, y

    logger.info("重採樣 %s：%d -> %d 列", method, len(X), len(X_r))
    return np.asarray(X_r, dtype=np.float64), np.asarray(y_r, dtype=np.int64)
