"""從 Zeek 輸出目錄載入 conn.log（或其它 log），組成可訓練的 DataFrame。

目錄結構（run_zeek.sh 產物）::

    data/zeek_logs/
        Monday-WorkingHours/conn.log
        Tuesday-WorkingHours/conn.log
        ...

標籤策略（無逐 flow 攻擊標籤時）：
- ``benign_captures`` 內的擷取目錄 → ``Label=BENIGN``, ``is_anomaly=0``
- 其餘目錄（若 ``non_benign_as_attack``）→ ``Label=<目錄名>``, ``is_anomaly=1``
  這是「依擷取日粗粒度」標籤，僅適合與 CIC 實驗對照；精確標籤請用 CSV 或時間窗標註。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.logger import get_logger
from .cic_loader import BINARY_LABEL_COLUMN, CIC_LABEL_COLUMN
from .zeek_parser import read_zeek_log

logger = get_logger(__name__)

# conn.log 常用數值欄位（與 CIC flow 統計語意相近）
DEFAULT_CONN_NUMERIC = [
    "duration",
    "orig_bytes",
    "resp_bytes",
    "orig_pkts",
    "resp_pkts",
    "orig_ip_bytes",
    "resp_ip_bytes",
    "missed_bytes",
    "id.orig_p",
    "id.resp_p",
    "ip_proto",
]


def _iter_capture_logs(
    zeek_dir: Path,
    log_name: str,
    *,
    labeled_dir: Path | None = None,
    use_cic_labels: bool = False,
) -> list[tuple[str, Path]]:
    """回傳 (capture_name, log_path) 清單。若已有 CIC 對齊檔則優先讀 ``conn_labeled.csv``。"""
    zeek_dir = Path(zeek_dir)
    if not zeek_dir.exists():
        raise FileNotFoundError(f"找不到 Zeek 目錄：{zeek_dir}")

    found: list[tuple[str, Path]] = []
    for sub in sorted(zeek_dir.iterdir()):
        if not sub.is_dir():
            continue
        if use_cic_labels and labeled_dir is not None:
            labeled = labeled_dir / sub.name / "conn_labeled.csv"
            if labeled.is_file():
                found.append((sub.name, labeled))
                continue
        log_path = sub / log_name
        if log_path.is_file():
            found.append((sub.name, log_path))
    return found


def _read_labeled_or_zeek(path: Path) -> pd.DataFrame:
    if path.suffix == ".csv" and path.name == "conn_labeled.csv":
        return pd.read_csv(path, encoding="utf-8", low_memory=False)
    return read_zeek_log(path)


def _assign_labels(
    df: pd.DataFrame,
    capture_col: str,
    benign_captures: list[str],
    non_benign_as_attack: bool,
    benign_value: str,
) -> pd.DataFrame:
    benign_set = {c.strip() for c in benign_captures}
    df = df.copy()
    is_benign = df[capture_col].isin(benign_set)
    df[CIC_LABEL_COLUMN] = np.where(
        is_benign,
        benign_value,
        df[capture_col].astype(str),
    )
    if non_benign_as_attack:
        df[BINARY_LABEL_COLUMN] = (~is_benign).astype(int)
    else:
        df[BINARY_LABEL_COLUMN] = 0
    return df


def load_zeek_conn_dataset(
    zeek_dir: str | Path,
    *,
    log_name: str = "conn.log",
    label_mode: str = "coarse",
    labeled_dir: str | Path | None = None,
    benign_captures: list[str] | None = None,
    non_benign_as_attack: bool = True,
    benign_value: str = "BENIGN",
    drop_duplicates: bool = True,
    drop_unlabeled: bool = True,
    max_rows_per_capture: int | None = None,
) -> pd.DataFrame:
    """載入 ``zeek_dir`` 下各子目錄的 Zeek log 並合併。

    Args:
        benign_captures: 視為正常流量的擷取目錄名（例：Monday-WorkingHours）。
        non_benign_as_attack: 其餘目錄是否標為攻擊（粗粒度評估用）。
        max_rows_per_capture: 開發用，每個擷取最多讀取列數（None=全讀）。
    """
    zeek_dir = Path(zeek_dir)
    use_cic = label_mode.lower() == "cic_aligned"
    labeled_path = Path(labeled_dir) if labeled_dir else None
    if benign_captures is None:
        benign_captures = ["Monday-WorkingHours"]

    pairs = _iter_capture_logs(
        zeek_dir,
        log_name,
        labeled_dir=labeled_path,
        use_cic_labels=use_cic,
    )
    if not pairs:
        raise FileNotFoundError(
            f"在 {zeek_dir} 下找不到任何 */{log_name}，"
            "請先執行 bash scripts/run_zeek.sh data/raw data/zeek_logs"
        )

    logger.info(
        "找到 %d 個 Zeek 擷取：%s",
        len(pairs),
        [name for name, _ in pairs],
    )

    frames: list[pd.DataFrame] = []
    for capture, log_path in pairs:
        logger.info("讀取 %s / %s", capture, log_path.name)
        chunk = _read_labeled_or_zeek(log_path)
        if max_rows_per_capture is not None and len(chunk) > max_rows_per_capture:
            chunk = chunk.sample(
                n=max_rows_per_capture, random_state=42
            ).reset_index(drop=True)
        chunk["capture"] = capture
        chunk["source_file"] = f"{capture}/{log_name}"
        frames.append(chunk)

    df = pd.concat(frames, ignore_index=True, sort=False)
    logger.info("合併後共 %d 筆 conn 記錄", len(df))

    mode = label_mode.lower()
    if use_cic and CIC_LABEL_COLUMN in df.columns:
        df[CIC_LABEL_COLUMN] = df[CIC_LABEL_COLUMN].astype(str).str.strip()
        if drop_unlabeled:
            before = len(df)
            df = df[df[CIC_LABEL_COLUMN] != "UNLABELED"].copy()
            logger.info("移除 UNLABELED：%d -> %d", before, len(df))
        df[BINARY_LABEL_COLUMN] = (df[CIC_LABEL_COLUMN] != benign_value).astype(int)
    elif mode in ("none", "raw", "infer"):
        pass
    else:
        df = _assign_labels(
            df,
            capture_col="capture",
            benign_captures=benign_captures,
            non_benign_as_attack=non_benign_as_attack,
            benign_value=benign_value,
        )

    if drop_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        logger.info("去重複：%d -> %d", before, len(df))

    df = df.replace([np.inf, -np.inf], np.nan)

    if CIC_LABEL_COLUMN in df.columns:
        counts = df[CIC_LABEL_COLUMN].value_counts()
        logger.info("標籤分布（前 10）：\n%s", counts.head(10).to_string())
    if BINARY_LABEL_COLUMN in df.columns:
        logger.info(
            "is_anomaly：正常 %d / 攻擊 %d",
            int((df[BINARY_LABEL_COLUMN] == 0).sum()),
            int((df[BINARY_LABEL_COLUMN] == 1).sum()),
        )

    return df.reset_index(drop=True)
