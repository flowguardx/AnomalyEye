"""特徵工程與前處理。

主要任務：
1. 由 config 給定的特徵欄位中，選出實際存在於 DataFrame 的欄位
2. 將 +/-inf 替換為 NaN、去除 NaN
3. 用 StandardScaler/MinMax/Robust 進行正規化（**只用正常流量 fit**）
4. 切出 One-class 訓練 / 驗證集，並保留全部攻擊樣本供測試
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from ..utils.logger import get_logger

logger = get_logger(__name__)


class SignedLog1pTransformer(BaseEstimator, TransformerMixin):
    """符號保持的 log1p 變換：``sign(x) · log1p(|x|)``。

    用途：壓縮重尾分布的動態範圍（CIC-IDS-2017 的 Flow Bytes/s 可達 10^9，
    經此轉換後 ~20），同時保留 0、正負號、單調性。
    這是後續 RobustScaler / StandardScaler 能穩定運作的前提。
    """

    def fit(self, X, y=None):  # noqa: D401, ARG002 - sklearn API
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.sign(X) * np.log1p(np.abs(X))

    def inverse_transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.sign(X) * np.expm1(np.abs(X))


SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}


@dataclass
class DatasetSplit:
    """One-class 學習所需的所有切分資料。"""

    feature_names: list[str]

    X_train: np.ndarray            # 正常流量（訓練）
    X_val: np.ndarray              # 正常流量（驗證 / 閾值校正）
    X_test_normal: np.ndarray      # 正常流量（最終測試）
    X_test_attack: np.ndarray      # 攻擊流量（最終測試）

    labels_test_normal: np.ndarray  # 多元 label, 對應 X_test_normal
    labels_test_attack: np.ndarray  # 多元 label, 對應 X_test_attack

    # 混合偵測：監督模型訓練用（已 scale，與 one-class 相同 scaler）
    X_supervised: np.ndarray | None = None
    y_supervised: np.ndarray | None = None

    def summary(self) -> str:
        return (
            f"features={len(self.feature_names)} | "
            f"train={len(self.X_train)} val={len(self.X_val)} "
            f"test_normal={len(self.X_test_normal)} test_attack={len(self.X_test_attack)}"
        )


@dataclass
class PreprocessArtifacts:
    """訓練過程中需要保存的前處理產物。"""

    scaler: object
    feature_names: list[str]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"scaler": self.scaler, "feature_names": self.feature_names},
            path,
        )
        logger.info("Saved preprocess artifacts -> %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "PreprocessArtifacts":
        data = joblib.load(Path(path))
        return cls(scaler=data["scaler"], feature_names=data["feature_names"])


def transform_feature_matrix(
    df: pd.DataFrame,
    artifacts: PreprocessArtifacts,
    *,
    fill_missing: float = 0.0,
    drop_na: bool = True,
) -> tuple[np.ndarray, pd.DataFrame]:
    """以訓練時保存的 scaler 與特徵欄位，將新資料轉成模型輸入矩陣。

    推論時必須使用與訓練相同的 ``feature_names`` 順序；缺少的欄位以 ``fill_missing`` 補齊。
    """
    cols = list(artifacts.feature_names)
    work = df.copy()
    for col in cols:
        if col not in work.columns:
            work[col] = fill_missing
    work[cols] = work[cols].replace([np.inf, -np.inf], np.nan)
    for col in cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    if drop_na:
        before = len(work)
        work = work.dropna(subset=cols)
        if before != len(work):
            logger.info("推論 NaN drop：%d -> %d", before, len(work))
    X = artifacts.scaler.transform(work[cols].to_numpy(dtype=np.float64))
    return X, work.reset_index(drop=True)


def _select_features(
    df: pd.DataFrame, candidates: Iterable[str], ignore_missing: bool
) -> list[str]:
    cols = list(candidates)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        if ignore_missing:
            logger.warning("略過資料中不存在的特徵：%s", missing)
            cols = [c for c in cols if c in df.columns]
        else:
            raise KeyError(f"資料中缺少特徵欄位：{missing}")
    if not cols:
        raise ValueError("沒有任何可用的特徵欄位。")
    return cols


def build_feature_matrix(
    df: pd.DataFrame,
    feature_candidates: Iterable[str],
    *,
    drop_inf: bool = True,
    drop_na: bool = True,
    drop_constant: bool = True,
    ignore_missing: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """從 df 萃取乾淨的特徵矩陣（仍以 DataFrame 形式回傳，保留索引/標籤）。

    Args:
        drop_constant: 若為 True，丟掉在整個資料集上 std=0 的欄位
            （避免 StandardScaler/RobustScaler 對常數欄位除以 0 → NaN）。
    """
    feature_cols = _select_features(df, feature_candidates, ignore_missing)
    work = df.copy()

    if drop_inf:
        work[feature_cols] = work[feature_cols].replace([np.inf, -np.inf], np.nan)

    if drop_na:
        before = len(work)
        work = work.dropna(subset=feature_cols)
        logger.info("特徵 NaN drop：%d -> %d", before, len(work))

    # 強制轉為 float64，避免 sklearn 因 object dtype 出錯
    for col in feature_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work = work.dropna(subset=feature_cols).reset_index(drop=True)

    if drop_constant and feature_cols:
        stds = work[feature_cols].std(numeric_only=True)
        constants = [c for c in feature_cols if not stds.get(c, 0) > 0]
        if constants:
            logger.warning(
                "丟棄 %d 個常數欄位（std=0）：%s",
                len(constants),
                constants,
            )
            feature_cols = [c for c in feature_cols if c not in constants]

    return work, feature_cols


def _log_scaling_stats(kind: str, X_scaled: np.ndarray, feature_cols: list[str]) -> None:
    """印出縮放後的全域統計（檢查是否還有極端值未被壓住）。"""
    if X_scaled.size == 0:
        return
    overall_min = float(np.nanmin(X_scaled))
    overall_max = float(np.nanmax(X_scaled))
    overall_mean = float(np.nanmean(X_scaled))
    overall_std = float(np.nanstd(X_scaled))
    abs99 = float(np.nanpercentile(np.abs(X_scaled), 99))

    logger.info(
        "縮放後 (scaler=%s)：min=%.3g max=%.3g mean=%.3g std=%.3g |99-pct|=%.3g",
        kind, overall_min, overall_max, overall_mean, overall_std, abs99,
    )

    if abs99 > 50 or overall_std > 50:
        col_max = np.nanmax(np.abs(X_scaled), axis=0)
        top_idx = np.argsort(col_max)[::-1][:5]
        worst = [(feature_cols[i], float(col_max[i])) for i in top_idx]
        logger.warning(
            "縮放後仍有極端值 (|99-pct|=%.3g)，最離譜的 5 個欄位：%s。"
            "建議改用 log_robust / log_standard。",
            abs99, worst,
        )


def fit_scaler(X: np.ndarray, kind: str = "standard"):
    """建立並 fit 一個 scaler。

    支援的 kind：
        - standard / minmax / robust  ：單純 sklearn scaler
        - log_standard / log_robust / log_minmax
          ：先做 SignedLog1p 壓縮重尾，再過 scaler
            （**推薦給 CIC-IDS-2017 這類重尾流量資料**）
    """
    kind = kind.lower()

    if kind.startswith("log_"):
        inner = kind[len("log_"):]
        if inner not in SCALERS:
            raise ValueError(
                f"未知 scaler：{kind}，可選 {list(SCALERS) + [f'log_{k}' for k in SCALERS]}"
            )
        scaler = Pipeline([
            ("log1p", SignedLog1pTransformer()),
            ("scaler", SCALERS[inner]()),
        ])
    else:
        if kind not in SCALERS:
            raise ValueError(
                f"未知 scaler：{kind}，可選 {list(SCALERS) + [f'log_{k}' for k in SCALERS]}"
            )
        scaler = SCALERS[kind]()

    scaler.fit(X)
    return scaler


def prepare_one_class_split(
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    label_column: str = "Label",
    binary_column: str = "is_anomaly",
    scaler_kind: str = "standard",
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    attack_supervised_fraction: float = 0.0,
    max_normal_for_supervised: int | None = None,
) -> tuple[DatasetSplit, PreprocessArtifacts]:
    """切分資料：

    - 正常流量 (is_anomaly=0)：依 test_size、val_size 切成 train/val/test_normal
    - 攻擊流量 (is_anomaly=1)：全部留作 test_attack
    - Scaler 僅以「正常 train」fit，後續對所有集合 transform
    """
    if binary_column not in df.columns:
        raise KeyError(f"缺少二元 label 欄位：{binary_column}")

    normal_df = df[df[binary_column] == 0].reset_index(drop=True)
    attack_all = df[df[binary_column] == 1].reset_index(drop=True)

    attack_sup_df = attack_all.iloc[:0]
    attack_df = attack_all
    if attack_supervised_fraction > 0 and len(attack_all) > 0:
        from .imbalance import split_attack_for_supervised

        attack_sup_df, attack_df = split_attack_for_supervised(
            attack_all,
            attack_supervised_fraction,
            label_column=label_column,
            random_state=random_state,
        )

    logger.info(
        "正常 %d 筆 / 攻擊 test=%d supervised_holdout=%d",
        len(normal_df),
        len(attack_df),
        len(attack_sup_df),
    )

    if normal_df.empty:
        raise ValueError("資料中沒有任何 BENIGN 樣本，無法做 One-class 訓練。")

    X_attack = (
        attack_df[feature_cols].to_numpy(dtype=np.float64)
        if not attack_df.empty
        else np.empty((0, len(feature_cols)), dtype=np.float64)
    )
    labels_attack = (
        attack_df[label_column].to_numpy()
        if not attack_df.empty
        else np.empty((0,), dtype=object)
    )

    normal_trainval_df, normal_test_df = train_test_split(
        normal_df,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
    lab_test_normal = normal_test_df[label_column].to_numpy()

    rel_val = val_size / (1.0 - test_size) if val_size > 0 else 0.0
    if rel_val > 0:
        normal_train_df, normal_val_df = train_test_split(
            normal_trainval_df,
            test_size=rel_val,
            random_state=random_state,
            shuffle=True,
        )
    else:
        normal_train_df = normal_trainval_df
        normal_val_df = normal_trainval_df.iloc[:0]

    X_train = normal_train_df[feature_cols].to_numpy(dtype=np.float64)
    X_val = (
        normal_val_df[feature_cols].to_numpy(dtype=np.float64)
        if len(normal_val_df)
        else np.empty((0, len(feature_cols)), dtype=np.float64)
    )
    X_test_normal = normal_test_df[feature_cols].to_numpy(dtype=np.float64)

    scaler = fit_scaler(X_train, kind=scaler_kind)

    X_train_scaled = scaler.transform(X_train)
    _log_scaling_stats(scaler_kind, X_train_scaled, feature_cols)

    X_supervised: np.ndarray | None = None
    y_supervised: np.ndarray | None = None
    if attack_supervised_fraction > 0 and len(attack_sup_df) > 0:
        from .imbalance import build_supervised_xy

        X_sup_raw, y_sup, _ = build_supervised_xy(
            normal_train_df,
            attack_sup_df,
            feature_cols,
            label_column=label_column,
            binary_column=binary_column,
            max_normal_samples=max_normal_for_supervised,
            random_state=random_state,
        )
        X_supervised = scaler.transform(X_sup_raw)
        y_supervised = y_sup

    split = DatasetSplit(
        feature_names=feature_cols,
        X_train=X_train_scaled,
        X_val=scaler.transform(X_val) if len(X_val) else X_val,
        X_test_normal=scaler.transform(X_test_normal),
        X_test_attack=scaler.transform(X_attack) if len(X_attack) else X_attack,
        labels_test_normal=lab_test_normal,
        labels_test_attack=labels_attack,
        X_supervised=X_supervised,
        y_supervised=y_supervised,
    )
    artifacts = PreprocessArtifacts(scaler=scaler, feature_names=feature_cols)

    logger.info("切分完成：%s", split.summary())
    return split, artifacts
