"""Zeek conn 端點層級情境特徵（改善 SSH-Patator 等單 flow 與正常難分的攻擊）。

以 ``id.orig_h`` 在整份擷取內聚合，捕捉掃描/暴力破解的「多連線、多埠、高 REJ」模式。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils.logger import get_logger

logger = get_logger(__name__)

ZEEK_CONTEXT_COLUMNS = [
    "Ctx Orig Flow Count",
    "Ctx Orig REJ Ratio",
    "Ctx Orig Unique Resp Ports",
    "Ctx Orig SYN Ratio",
    "Ctx Orig Zero Resp Bytes Ratio",
]


def add_zeek_context_features(conn: pd.DataFrame) -> pd.DataFrame:
    """為每列附加來源主機 ``id.orig_h`` 的聚合情境特徵。"""
    if "id.orig_h" not in conn.columns:
        logger.warning("缺少 id.orig_h，略過 Zeek 情境特徵")
        return conn

    out = conn.copy()
    orig = out["id.orig_h"].astype(str).str.strip()

    out["Ctx Orig Flow Count"] = orig.groupby(orig).transform("size").astype(np.float64)

    if "conn_state" in out.columns:
        is_rej = out["conn_state"].astype(str).str.upper().eq("REJ")
        out["Ctx Orig REJ Ratio"] = (
            is_rej.astype(np.float64).groupby(orig).transform("mean").astype(np.float64)
        )
    else:
        out["Ctx Orig REJ Ratio"] = 0.0

    if "id.resp_p" in out.columns:
        resp_p = pd.to_numeric(out["id.resp_p"], errors="coerce")
        out["Ctx Orig Unique Resp Ports"] = (
            resp_p.groupby(orig).transform(lambda s: s.nunique()).astype(np.float64)
        )
    else:
        out["Ctx Orig Unique Resp Ports"] = 1.0

    if "SYN Flag Count" in out.columns:
        syn = pd.to_numeric(out["SYN Flag Count"], errors="coerce").fillna(0) > 0
    elif "history" in out.columns:
        syn = out["history"].astype(str).str.lower().str.contains("s", regex=False)
    else:
        syn = pd.Series(False, index=out.index)
    out["Ctx Orig SYN Ratio"] = (
        syn.astype(np.float64).groupby(orig).transform("mean").astype(np.float64)
    )

    if "resp_bytes" in out.columns:
        zero_resp = pd.to_numeric(out["resp_bytes"], errors="coerce").fillna(0) <= 0
        out["Ctx Orig Zero Resp Bytes Ratio"] = (
            zero_resp.astype(np.float64).groupby(orig).transform("mean").astype(np.float64)
        )
    else:
        out["Ctx Orig Zero Resp Bytes Ratio"] = 0.0

    logger.info("Zeek 情境特徵：已附加 %d 欄", len(ZEEK_CONTEXT_COLUMNS))
    return out
