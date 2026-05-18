"""將 Zeek ``conn.log`` 欄位衍生為與 CIC-IDS-2017 CSV 同名的特徵欄位。

CICFlowMeter 的封包級統計（IAT 分布、逐包長度 Max/Std 等）無法從 conn 聚合完全還原；
此模組以 **可觀測欄位 + 合理代理公式** 盡量對齊，無法估計者填 0。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils.logger import get_logger

logger = get_logger(__name__)

# 與 config.yaml ``features.selected`` 對齊的輸出欄位
CIC_FEATURE_COLUMNS = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Fwd PSH Flags",
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Min Packet Length",
    "Max Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "CWE Flag Count",
    "ECE Flag Count",
    "Down/Up Ratio",
    "Average Packet Size",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "act_data_pkt_fwd",
    "min_seg_size_forward",
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",
]


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0.0)


def _duration_us(duration: pd.Series) -> pd.Series:
    """Zeek interval（秒）-> CIC Flow Duration（微秒）。"""
    d = _num(duration)
    return (d * 1_000_000.0).clip(lower=0)


def _safe_div(a: pd.Series, b: pd.Series, eps: float = 1e-9) -> pd.Series:
    return a / (b + eps)


def _count_history_flags(history: pd.Series, chars: str) -> pd.Series:
    """在 Zeek conn history 字串中計數旗標（大小寫不敏感）。"""
    chars_lower = chars.lower()

    def _one(val) -> int:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return 0
        s = str(val).strip()
        if s in {"", "-", "(empty)"}:
            return 0
        s_lower = s.lower()
        return sum(s_lower.count(c) for c in chars_lower)

    return history.map(_one).astype(np.float64)


def engineer_zeek_conn_to_cic(conn: pd.DataFrame) -> pd.DataFrame:
    """回傳附加 CIC 同名特徵欄位的 DataFrame（保留原 Zeek 欄位與 Label）。"""
    required = ["duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts"]
    missing = [c for c in required if c not in conn.columns]
    if missing:
        raise KeyError(f"conn 缺少必要欄位：{missing}")

    out = conn.copy()
    dur_s = _num(out["duration"]).clip(lower=0)
    dur_us = _duration_us(out["duration"])
    orig_bytes = _num(out["orig_bytes"])
    resp_bytes = _num(out["resp_bytes"])
    orig_pkts = _num(out["orig_pkts"])
    resp_pkts = _num(out["resp_pkts"])
    total_bytes = orig_bytes + resp_bytes
    total_pkts = orig_pkts + resp_pkts

    orig_ip_bytes = _num(out["orig_ip_bytes"]) if "orig_ip_bytes" in out.columns else orig_bytes
    resp_ip_bytes = _num(out["resp_ip_bytes"]) if "resp_ip_bytes" in out.columns else resp_bytes

    fwd_pkt_mean = _safe_div(orig_bytes, orig_pkts)
    bwd_pkt_mean = _safe_div(resp_bytes, resp_pkts)
    pkt_mean = _safe_div(total_bytes, total_pkts)

    out["Flow Duration"] = dur_us
    out["Total Fwd Packets"] = orig_pkts
    out["Total Backward Packets"] = resp_pkts
    out["Total Length of Fwd Packets"] = orig_bytes
    out["Total Length of Bwd Packets"] = resp_bytes

    out["Fwd Packet Length Mean"] = fwd_pkt_mean
    out["Bwd Packet Length Mean"] = bwd_pkt_mean
    out["Fwd Packet Length Max"] = fwd_pkt_mean
    out["Fwd Packet Length Min"] = fwd_pkt_mean
    out["Bwd Packet Length Max"] = bwd_pkt_mean
    out["Bwd Packet Length Min"] = bwd_pkt_mean
    out["Fwd Packet Length Std"] = 0.0
    out["Bwd Packet Length Std"] = 0.0

    out["Flow Bytes/s"] = _safe_div(total_bytes, dur_s)
    out["Flow Packets/s"] = _safe_div(total_pkts, dur_s)
    out["Fwd Packets/s"] = _safe_div(orig_pkts, dur_s)
    out["Bwd Packets/s"] = _safe_div(resp_pkts, dur_s)

    iat_denom = (total_pkts - 1).clip(lower=1)
    flow_iat_mean = _safe_div(dur_s, iat_denom)
    out["Flow IAT Mean"] = flow_iat_mean
    out["Flow IAT Std"] = 0.0
    out["Flow IAT Max"] = dur_us
    out["Flow IAT Min"] = np.where(total_pkts > 1, 0.0, dur_us)

    fwd_iat_denom = (orig_pkts - 1).clip(lower=1)
    bwd_iat_denom = (resp_pkts - 1).clip(lower=1)
    out["Fwd IAT Total"] = dur_us
    out["Fwd IAT Mean"] = _safe_div(dur_s, fwd_iat_denom)
    out["Fwd IAT Std"] = 0.0
    out["Fwd IAT Max"] = dur_us
    out["Fwd IAT Min"] = np.where(orig_pkts > 1, 0.0, dur_us)
    out["Bwd IAT Total"] = dur_us
    out["Bwd IAT Mean"] = _safe_div(dur_s, bwd_iat_denom)
    out["Bwd IAT Std"] = 0.0
    out["Bwd IAT Max"] = dur_us
    out["Bwd IAT Min"] = np.where(resp_pkts > 1, 0.0, dur_us)

    hist = out["history"] if "history" in out.columns else pd.Series("", index=out.index)
    out["SYN Flag Count"] = _count_history_flags(hist, "sS")
    out["FIN Flag Count"] = _count_history_flags(hist, "fF")
    out["RST Flag Count"] = _count_history_flags(hist, "rR")
    out["ACK Flag Count"] = _count_history_flags(hist, "aA")
    out["PSH Flag Count"] = _count_history_flags(hist, "pP")
    out["URG Flag Count"] = _count_history_flags(hist, "uU")
    out["Fwd PSH Flags"] = out["PSH Flag Count"]
    out["Bwd PSH Flags"] = 0.0
    out["Fwd URG Flags"] = out["URG Flag Count"]
    out["Bwd URG Flags"] = 0.0
    out["CWE Flag Count"] = 0.0
    out["ECE Flag Count"] = 0.0

    out["Fwd Header Length"] = (orig_ip_bytes - orig_bytes).clip(lower=0)
    out["Bwd Header Length"] = (resp_ip_bytes - resp_bytes).clip(lower=0)

    out["Min Packet Length"] = np.minimum(
        np.where(orig_pkts > 0, fwd_pkt_mean, np.inf),
        np.where(resp_pkts > 0, bwd_pkt_mean, np.inf),
    )
    out["Min Packet Length"] = out["Min Packet Length"].replace(np.inf, 0.0)
    out["Max Packet Length"] = np.maximum(fwd_pkt_mean, bwd_pkt_mean)
    out["Packet Length Mean"] = pkt_mean
    out["Packet Length Std"] = 0.0
    out["Packet Length Variance"] = 0.0

    out["Down/Up Ratio"] = _safe_div(resp_bytes, orig_bytes)
    out["Average Packet Size"] = pkt_mean
    out["Avg Fwd Segment Size"] = fwd_pkt_mean
    out["Avg Bwd Segment Size"] = bwd_pkt_mean

    out["Subflow Fwd Packets"] = orig_pkts
    out["Subflow Fwd Bytes"] = orig_bytes
    out["Subflow Bwd Packets"] = resp_pkts
    out["Subflow Bwd Bytes"] = resp_bytes

    # CIC 常為 0 或 conn 無法取得
    for col in [
        "Fwd Avg Bytes/Bulk",
        "Fwd Avg Packets/Bulk",
        "Fwd Avg Bulk Rate",
        "Bwd Avg Bytes/Bulk",
        "Bwd Avg Packets/Bulk",
        "Bwd Avg Bulk Rate",
        "Init_Win_bytes_forward",
        "Init_Win_bytes_backward",
        "act_data_pkt_fwd",
        "min_seg_size_forward",
        "Active Std",
        "Active Max",
        "Active Min",
        "Idle Mean",
        "Idle Std",
        "Idle Max",
        "Idle Min",
    ]:
        out[col] = 0.0
    out["Active Mean"] = dur_us

    logger.info(
        "Zeek->CIC 特徵工程完成：產出 %d 個 CIC 對齊欄位（conn 列數 %d）",
        len(CIC_FEATURE_COLUMNS),
        len(out),
    )
    return out
