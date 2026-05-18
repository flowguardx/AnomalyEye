"""Zeek TSV/JSON log 解析。

支援 Zeek 預設輸出的兩種格式：
- TSV（含 `#fields` / `#types` header）
- JSON Lines

簡化版實作，僅供本專案讀取 conn / ssl / http / dns log。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..utils.logger import get_logger

logger = get_logger(__name__)

ZEEK_NA_VALUES = {"-", "(empty)"}


def _read_zeek_tsv(path: Path) -> pd.DataFrame:
    fields: list[str] = []
    types: list[str] = []
    rows: list[list[str]] = []
    separator = "\t"

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith("#separator"):
                # 形如 "#separator \\x09"
                token = line.split(" ", 1)[1].strip()
                if token.startswith("\\x"):
                    separator = chr(int(token[2:], 16))
                else:
                    separator = token
                continue
            if line.startswith("#fields"):
                fields = line.split(separator)[1:]
                continue
            if line.startswith("#types"):
                types = line.split(separator)[1:]
                continue
            if line.startswith("#"):
                continue
            rows.append(line.split(separator))

    if not fields:
        raise ValueError(f"無法解析 Zeek log：{path}")

    df = pd.DataFrame(rows, columns=fields)
    df = df.replace(list(ZEEK_NA_VALUES), pd.NA)

    # 依 #types 嘗試型別轉換
    for col, typ in zip(fields, types):
        if typ in {"count", "int", "port"}:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
        elif typ in {"double", "interval", "time"}:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        elif typ == "bool":
            df[col] = df[col].map({"T": True, "F": False})

    return df


def _read_zeek_json(path: Path) -> pd.DataFrame:
    records: list[dict] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return pd.DataFrame.from_records(records)


def read_zeek_log(path: str | Path) -> pd.DataFrame:
    """自動偵測 TSV / JSON 並讀取為 DataFrame。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到 Zeek log：{path}")

    with path.open("r", encoding="utf-8", errors="replace") as f:
        head = f.readline()

    if head.startswith("#"):
        logger.info("以 TSV 解析 %s", path)
        return _read_zeek_tsv(path)

    logger.info("以 JSON 解析 %s", path)
    return _read_zeek_json(path)
