"""CIC-IDS-2017 官方 MachineLearningCSV 載入器。

特性：
- 自動合併 raw_dir 內所有符合 pattern 的 CSV
- 清理欄位名稱前後空白（CIC 官方 CSV 常見問題）
- 移除 +/-inf 與 NaN，且支援去重複
- 同時保留多元標籤（Label）與二元標籤（is_anomaly）
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.logger import get_logger

logger = get_logger(__name__)

CIC_LABEL_COLUMN = "Label"
BINARY_LABEL_COLUMN = "is_anomaly"


def _iter_csv_paths(raw_dir: Path, pattern: str) -> list[Path]:
    paths = sorted(raw_dir.glob(pattern))
    return [p for p in paths if p.is_file()]


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.strip() for c in df.columns]
    return df


def _replace_inf(df: pd.DataFrame) -> pd.DataFrame:
    """僅將 +/-inf 轉為 NaN；列級別的 dropna 留給特徵工程階段針對選定欄位處理。"""
    return df.replace([np.inf, -np.inf], np.nan)


def load_cic_dataset(
    raw_dir: str | Path,
    pattern: str = "*.csv",
    label_column: str = CIC_LABEL_COLUMN,
    benign_value: str = "BENIGN",
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """讀取一週的 CIC-IDS-2017 CSV，合併為單一 DataFrame。

    回傳的 DataFrame 一定會包含：
      - 原始多元 label (`Label`)
      - 二元 label (`is_anomaly`) 0=BENIGN, 1=Attack
      - `source_file`：紀錄此筆資料原本來自哪個 CSV
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"找不到資料目錄：{raw_dir}")

    csv_paths = _iter_csv_paths(raw_dir, pattern)
    if not csv_paths:
        raise FileNotFoundError(
            f"在 {raw_dir} 找不到符合 pattern={pattern} 的 CSV 檔案，"
            "請確認已將 CIC-IDS-2017 的 MachineLearningCSV 放入 data/raw"
        )

    logger.info("找到 %d 個 CSV：%s", len(csv_paths), [p.name for p in csv_paths])

    frames: list[pd.DataFrame] = []
    for path in csv_paths:
        logger.info("讀取 %s", path.name)
        # CIC-IDS-2017 CSV 偶爾含 BOM 與少數編碼錯誤行，採用 latin-1 較穩
        df = pd.read_csv(path, encoding="latin-1", low_memory=False)
        df = _clean_columns(df)
        df["source_file"] = path.name
        frames.append(df)

    df = pd.concat(frames, ignore_index=True, sort=False)
    logger.info("合併後共 %d 筆", len(df))

    if label_column not in df.columns:
        raise KeyError(
            f"資料中找不到 label 欄位 '{label_column}'，實際欄位前 30 個："
            f"{df.columns.tolist()[:30]}"
        )

    df[label_column] = df[label_column].astype(str).str.strip()
    # CIC-IDS-2017 Web Attack 標籤含非 ASCII 字元（在 latin-1 下顯示為 ï¿½），
    # 統一替換為 '-' 並合併連續空白
    df[label_column] = (
        df[label_column]
        .str.replace(r"[^\x00-\x7F]+", "-", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    df[BINARY_LABEL_COLUMN] = (df[label_column] != benign_value).astype(int)

    if drop_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        logger.info("去重複：%d -> %d", before, len(df))

    df = _replace_inf(df)
    logger.info("已將 +/-inf 轉為 NaN（列級 dropna 由特徵工程階段處理）")

    counts = df[label_column].value_counts()
    logger.info("標籤分布（前 10）：\n%s", counts.head(10).to_string())

    return df.reset_index(drop=True)
