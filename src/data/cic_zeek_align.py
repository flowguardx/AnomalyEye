"""將 Zeek conn.log 與 CIC CSV 以 flow 特徵對齊並貼上 Label（IDS-2017 / IDS-2018）。

- **flow_id_only**（建議，``GeneratedLabelledFlows``）：僅 canonical ``Flow ID``；
  同一 ID 下所有 CSV 列（含 CIC 拆成多筆、封包數較小的 flow）合併後再貼標。
  **任一非 BENIGN 則標攻擊**。不依賴時間與封包/位元組（Zeek 一筆 conn 常對多筆 CSV）。
- **flow_id_stats**：``Flow ID`` + 封包數 + 位元組；僅在 Zeek/CIC **切分粒度相近** 時可靠。
- **flow_id_ts**：以 CSV ``Flow ID`` 與 Zeek 端點推導的 canonical Flow ID 比對，並以**分鐘桶**
  對齊時間；``minute_tolerance``（預設 1）會合併 Zeek 分鐘 ±N 內所有 CSV 列再聚合。
  **任一 CSV 為攻擊則 Zeek 標為該攻擊類別，全為 BENIGN 才標 BENIGN**。
- **stats**：CICFlowMeter 統計複合鍵（無 Flow ID 的舊版 CSV）。
- **stats_ts** / **tuple_ts**：舊版統計鍵 + 時間（見各函式說明）。
- **port_ts**（TrafficForML 等無 Flow ID）：僅 ``Destination Port`` + **分鐘時間桶**；
  同鍵下多筆 CSV 先合併標籤（不比封包數）。Zeek 以 ``id.orig_p`` / ``id.resp_p`` 查表。
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.logger import get_logger
from .cic_loader import BINARY_LABEL_COLUMN, CIC_LABEL_COLUMN
from .zeek_parser import read_zeek_log

logger = get_logger(__name__)

MATCH_MODES = frozenset(
    {
        "flow_id_only",
        "flow_id_stats",
        "flow_id_ts",
        "port_ts",
        "stats",
        "stats_ts",
        "tuple_ts",
    }
)

PORT_TS_CSV_COLS = ["Destination Port", "Timestamp", "Label"]

FLOW_ID_CSV_COLS = ["Flow ID", "Timestamp", "Label"]

FLOW_ID_ONLY_CSV_COLS = ["Flow ID", "Label"]

FLOW_ID_STATS_CSV_COLS = [
    "Flow ID",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Label",
]

FlowStatsKey = tuple[str, int, int, int, int]
FlowPktKey = tuple[str, int, int]

# GeneratedLabelledFlows 等：以 IP/埠/協定/時間/duration 對齊
TUPLE_CSV_COLS = [
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Protocol",
    "Timestamp",
    "Flow Duration",
]

# Zeek 擷取目錄 -> 對應的 CIC CSV 檔名（同一次 PCAP 實驗日）
CAPTURE_TO_CSV: dict[str, list[str]] = {
    "Monday-WorkingHours": ["Monday-WorkingHours.pcap_ISCX.csv"],
    "Tuesday-WorkingHours": ["Tuesday-WorkingHours.pcap_ISCX.csv"],
    "Wednesday-workingHours": ["Wednesday-workingHours.pcap_ISCX.csv"],
    "Thursday-WorkingHours": [
        "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    ],
    "Friday-WorkingHours": [
        "Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    ],
}

CIC_KEY_COLS = [
    "Destination Port",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow Duration",
]

# CIC-IDS-2018 TrafficForML 欄位別名 -> 2017 / 對齊模組慣用名
CIC_2018_COLUMN_ALIASES: dict[str, str] = {
    "Dst Port": "Destination Port",
    "Tot Fwd Pkts": "Total Fwd Packets",
    "Tot Bwd Pkts": "Total Backward Packets",
    "TotLen Fwd Pkts": "Total Length of Fwd Packets",
    "TotLen Bwd Pkts": "Total Length of Bwd Packets",
    "Src IP": "Source IP",
    "Dst IP": "Destination IP",
    "Src Port": "Source Port",
}

ChunkPreprocess = Callable[[pd.DataFrame], pd.DataFrame]

_HOST_IP_RE = re.compile(r"(172\.31\.\d{1,3}\.\d{1,3})")


def normalize_cic_2018_columns(df: pd.DataFrame) -> pd.DataFrame:
    """將 2018 TrafficForML 欄位名對齊至 2017 慣用名；Benign -> BENIGN。"""
    out = df.rename(
        columns={
            k: v for k, v in CIC_2018_COLUMN_ALIASES.items() if k in df.columns
        }
    )
    if "Label" in out.columns:
        out["Label"] = (
            out["Label"]
            .astype(str)
            .str.strip()
            .replace({"Benign": "BENIGN", "benign": "BENIGN"})
        )
    return out


def extract_capture_host_ip(capture_name: str) -> str | None:
    """從 capDESKTOP-...-172.31.x.x 擷取目錄名取出主機 IP。"""
    m = _HOST_IP_RE.search(capture_name)
    return m.group(1) if m else None


def resolve_cic_csv_paths(cic_dir: Path) -> list[Path]:
    """列出 cic 目錄內所有 CICFlowMeter CSV（含 *_parts 子目錄）。"""
    if cic_dir.is_file() and cic_dir.suffix.lower() == ".csv":
        return [cic_dir.resolve()]
    paths: list[Path] = []
    if not cic_dir.is_dir():
        return paths
    paths.extend(sorted(cic_dir.glob("*.csv")))
    for sub in sorted(cic_dir.iterdir()):
        if sub.is_dir():
            paths.extend(sorted(sub.glob("*.csv")))
    seen: set[str] = set()
    unique: list[Path] = []
    for p in paths:
        key = str(p.resolve()).lower()
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def detect_cic_2018_schema(csv_paths: list[Path]) -> dict[str, bool]:
    """檢查 2018 CSV 是否含 Flow ID / IP 欄位（正規化後）。"""
    if not csv_paths:
        return {"has_flow_id": False, "has_ip": False}
    cols = [str(c).strip() for c in pd.read_csv(csv_paths[0], nrows=0).columns]
    norm = {c: CIC_2018_COLUMN_ALIASES.get(c, c) for c in cols}
    names = set(norm.values()) | set(cols)
    return {
        "has_flow_id": "Flow ID" in names,
        "has_ip": "Source IP" in names or "Src IP" in cols,
    }


def discover_zeek_captures(zeek_dir: Path, *, log_name: str = "conn.log") -> list[str]:
    """列出 zeek_dir 下含 conn.log 的子目錄名（2018 每 pcap 一資料夾）。"""
    if not zeek_dir.is_dir():
        return []
    caps: list[str] = []
    for d in sorted(zeek_dir.iterdir()):
        if d.is_dir() and (d / log_name).is_file():
            caps.append(d.name)
    return caps


def is_2018_zeek_layout(zeek_dir: Path, *, log_name: str = "conn.log") -> bool:
    """zeek_dir 是否為 cap*/UCAP* 子目錄（非 2017 的 Monday-WorkingHours）。"""
    if not zeek_dir.is_dir():
        return False
    if any((zeek_dir / day).is_dir() for day in CAPTURE_TO_CSV):
        return False
    caps = discover_zeek_captures(zeek_dir, log_name=log_name)
    if not caps:
        return False
    sample = caps[0]
    return sample.startswith(("cap", "UCAP")) or _HOST_IP_RE.search(sample) is not None


def filter_cic_chunk_by_host(chunk: pd.DataFrame, host_ip: str) -> pd.DataFrame:
    """僅保留與擷取主機 IP 相關的 flow（需 CSV 含 Source/Destination IP）。"""
    if not host_ip:
        return chunk
    src_col = "Source IP" if "Source IP" in chunk.columns else "Src IP"
    dst_col = "Destination IP" if "Destination IP" in chunk.columns else "Dst IP"
    if src_col not in chunk.columns or dst_col not in chunk.columns:
        return chunk
    src = chunk[src_col].astype(str).str.strip()
    dst = chunk[dst_col].astype(str).str.strip()
    return chunk[(src == host_ip) | (dst == host_ip)]


def make_2018_chunk_preprocess(
    host_ip: str | None,
    *,
    filter_by_host: bool,
) -> ChunkPreprocess:
    """建立 2018 CSV 分塊前處理（欄位正規化 + 可選主機 IP 篩選）。"""

    def _pre(chunk: pd.DataFrame) -> pd.DataFrame:
        chunk = normalize_cic_2018_columns(chunk)
        if filter_by_host and host_ip:
            chunk = filter_cic_chunk_by_host(chunk, host_ip)
        return chunk

    return _pre


def make_2018_normalize_preprocess() -> ChunkPreprocess:
    """僅欄位正規化（不篩 IP）；供批次 flow_id_only 單次掃描 CSV 建全域 lookup。"""

    def _pre(chunk: pd.DataFrame) -> pd.DataFrame:
        return normalize_cic_2018_columns(chunk)

    return _pre


def resolve_2018_match_mode(requested: str, schema: dict[str, bool]) -> str:
    """依 CSV 欄位選擇可行 match_mode。"""
    if requested == "port_ts":
        return "port_ts"
    if schema["has_flow_id"]:
        if requested in MATCH_MODES and requested.startswith("flow_id"):
            return requested
        return "flow_id_only"
    if requested in ("stats", "stats_ts", "port_ts"):
        return requested
    return "port_ts"


def _ts_minute_bucket_unix(sec: pd.Series) -> pd.Series:
    """將 Unix 秒對齊到分鐘起始（與僅含「時:分」之 CSV 時間相容）。"""
    s = pd.to_numeric(sec, errors="coerce").fillna(-1).astype(np.int64)
    return ((s // 60) * 60).astype(np.int64)


def _parse_csv_ts_series(s: pd.Series, *, utc_offset_hours: float = 3.0) -> pd.Series:
    """將 CSV 時間字串轉成 Unix「整數秒」；無法解析為 -1。

    - 常見 **日/月/年**（例 ``03/07/2017`` = 2017-07-03），使用 ``dayfirst=True``；
      若以美國月/日會與 PCAP/Zeek 差數月，對齊率變 **0**。
    - PCAP 上 Zeek ``conn.ts`` 多為 UTC；資料集 CSV 牆鐘常早 UTC 約 3 小時（大西洋時區等），
      預設 ``utc_offset_hours=3`` **加時**後再對齊 epoch。**若 CSV 已是 UTC**，請改成 ``0``。
    """
    dt = pd.to_datetime(s, errors="coerce", dayfirst=True)
    if utc_offset_hours:
        dt = dt + pd.to_timedelta(utc_offset_hours, unit="h")
    epoch = pd.Timestamp("1970-01-01 00:00:00")
    secs_raw = ((dt - epoch) / pd.Timedelta(seconds=1)).astype(np.float64)
    secs = secs_raw.where(dt.notna(), -1.0).fillna(-1.0).astype(np.int64)
    return secs


def _load_merged_cic(
    csv_paths: list[Path],
    *,
    preprocess_chunk: ChunkPreprocess | None = None,
    chunksize: int = 200_000,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in csv_paths:
        logger.info("建立 lookup：讀取 %s", path.name)
        if preprocess_chunk is None:
            df = pd.read_csv(path, encoding="latin-1", low_memory=False)
            df.columns = [c.strip() for c in df.columns]
            frames.append(df)
            continue
        for chunk in pd.read_csv(
            path, encoding="latin-1", chunksize=chunksize, low_memory=False
        ):
            chunk.columns = [str(c).strip() for c in chunk.columns]
            chunk = preprocess_chunk(chunk)
            if len(chunk) > 0:
                frames.append(chunk)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def canonical_flow_id(
    host_a: str,
    port_a: int,
    host_b: str,
    port_b: int,
    proto: int,
) -> str:
    """CIC Flow ID：兩端點依 IP（同 IP 則依埠）排序後 ``ip1-ip2-port1-port2-proto``。"""
    ha, hb = str(host_a).strip(), str(host_b).strip()
    pa, pb = int(port_a), int(port_b)
    pr = int(proto)
    if (ha, pa) <= (hb, pb):
        return f"{ha}-{hb}-{pa}-{pb}-{pr}"
    return f"{hb}-{ha}-{pb}-{pa}-{pr}"


def zeek_conn_flow_id(
    orig_h: str,
    orig_p: int,
    resp_h: str,
    resp_p: int,
    proto: int,
) -> str:
    return canonical_flow_id(orig_h, orig_p, resp_h, resp_p, proto)


def _canonical_first_is_orig(
    orig_h: str,
    orig_p: int,
    resp_h: str,
    resp_p: int,
) -> bool:
    ha, hb = str(orig_h).strip(), str(resp_h).strip()
    pa, pb = int(orig_p), int(resp_p)
    return (ha, pa) <= (hb, pb)


def _zeek_byte_count(
    payload_bytes: object,
    ip_bytes: object | None = None,
) -> int:
    """Zeek 位元組：優先 payload ``orig_bytes``，為 0 時改 ``orig_ip_bytes``（REJ 等常見）。"""
    b = int(_to_int(pd.Series([payload_bytes])).iloc[0])
    if b == 0 and ip_bytes is not None:
        ip_b = int(_to_int(pd.Series([ip_bytes])).iloc[0])
        if ip_b > 0:
            return ip_b
    return b


def zeek_flow_stats_key(
    orig_h: str,
    orig_p: int,
    resp_h: str,
    resp_p: int,
    proto: int,
    orig_pkts: int,
    resp_pkts: int,
    orig_bytes: int,
    resp_bytes: int,
    *,
    orig_ip_bytes: int | None = None,
    resp_ip_bytes: int | None = None,
) -> FlowStatsKey:
    """``(flow_id, fwd_pkts, bwd_pkts, fwd_bytes, bwd_bytes)``，方向與 canonical Flow ID 一致。"""
    fid = zeek_conn_flow_id(orig_h, orig_p, resp_h, resp_p, proto)
    ob = _zeek_byte_count(orig_bytes, orig_ip_bytes)
    rb = _zeek_byte_count(resp_bytes, resp_ip_bytes)
    opk, rpk = int(orig_pkts), int(resp_pkts)
    if _canonical_first_is_orig(orig_h, orig_p, resp_h, resp_p):
        return (fid, opk, rpk, ob, rb)
    return (fid, rpk, opk, rb, ob)


def _normalize_label_str(raw: object) -> str:
    s = str(raw).strip()
    return s.replace("\x96", "–").replace("\u2013", "–")


def _aggregate_labels_for_flow(labels: list[str], *, benign_value: str) -> str:
    """多筆 CSV 對同一 (Flow ID, 分鐘)：任一非 BENIGN → 取眾數攻擊標籤，否則 BENIGN。"""
    cleaned = [
        _normalize_label_str(x)
        for x in labels
        if str(x).strip() not in ("", "nan", "None", "NaN")
    ]
    if not cleaned:
        return benign_value
    attacks = [x for x in cleaned if x != benign_value]
    if attacks:
        return Counter(attacks).most_common(1)[0][0]
    return benign_value


def _lookup_flow_id_ts_label(
    flow_id: str,
    minute: int,
    label_lists: dict[tuple[str, int], list[str]],
    *,
    minute_tolerance: int,
    benign_value: str,
) -> str | None:
    """合併 ``(flow_id, 分鐘桶±tolerance)`` 內所有 CSV 原始 Label 後再聚合。

    ``minute`` 為分鐘起始 Unix 秒（``ts // 60 * 60``），``tolerance=1`` 表示 ±60 秒。
    """
    tol = max(0, int(minute_tolerance))
    combined: list[str] = []
    for delta in range(-tol, tol + 1):
        combined.extend(label_lists.get((flow_id, minute + delta * 60), []))
    if not combined:
        return None
    return _aggregate_labels_for_flow(combined, benign_value=benign_value)


def build_flow_id_ts_agg(
    csv_paths: list[Path],
    *,
    benign_value: str = "BENIGN",
    csv_ts_offset_hours: float = 3.0,
    chunksize: int = 100_000,
    preprocess_chunk: ChunkPreprocess | None = None,
) -> tuple[dict[tuple[str, int], list[str]], dict[str, int]]:
    """自 CSV 建立 ``(flow_id, minute_unix) -> [Label, ...]``（查表時再依 tolerance 合併）。"""
    label_lists: dict[tuple[str, int], list[str]] = defaultdict(list)
    csv_rows = 0
    skipped_ts = 0

    for path in csv_paths:
        logger.info("Flow ID 聚合：讀取 %s", path.name)
        for chunk in pd.read_csv(
            path, encoding="latin-1", chunksize=chunksize, low_memory=False
        ):
            chunk.columns = [str(c).strip() for c in chunk.columns]
            if preprocess_chunk is not None:
                chunk = preprocess_chunk(chunk)
            if len(chunk) == 0:
                continue
            for col in FLOW_ID_CSV_COLS:
                if col not in chunk.columns:
                    raise KeyError(f"{path.name} 缺少欄位 {col}（flow_id_ts 模式需要）")

            fid = chunk["Flow ID"].astype(str).str.strip()
            minutes = _ts_minute_bucket_unix(
                _parse_csv_ts_series(
                    chunk["Timestamp"], utc_offset_hours=csv_ts_offset_hours
                )
            )
            labs = chunk["Label"].map(_normalize_label_str)

            for i in range(len(chunk)):
                csv_rows += 1
                minute = int(minutes.iloc[i])
                if minute < 0:
                    skipped_ts += 1
                    continue
                key = (fid.iloc[i], minute)
                label_lists[key].append(labs.iloc[i])

    stats = {
        "cic_rows": csv_rows,
        "unique_flow_minute_keys": len(label_lists),
        "csv_rows_skipped_bad_ts": skipped_ts,
        "match_mode": "flow_id_ts",
    }
    logger.info(
        "Flow ID 查表：%d 筆 CSV -> %d 個 (flow_id, 分鐘) 鍵",
        csv_rows,
        len(label_lists),
    )
    return label_lists, stats


def _lookup_port_ts_label(
    port: int,
    minute: int,
    label_lists: dict[tuple[int, int], list[str]],
    *,
    minute_tolerance: int,
    benign_value: str,
) -> str | None:
    """合併 ``(port, 分鐘桶±tolerance)`` 內所有 CSV 列後聚合標籤。"""
    tol = max(0, int(minute_tolerance))
    combined: list[str] = []
    for delta in range(-tol, tol + 1):
        combined.extend(label_lists.get((int(port), minute + delta * 60), []))
    if not combined:
        return None
    return _aggregate_labels_for_flow(combined, benign_value=benign_value)


def build_port_ts_agg(
    csv_paths: list[Path],
    *,
    benign_value: str = "BENIGN",
    csv_ts_offset_hours: float = 3.0,
    chunksize: int = 100_000,
    preprocess_chunk: ChunkPreprocess | None = None,
) -> tuple[dict[tuple[int, int], list[str]], dict[str, int]]:
    """自 CSV 建立 ``(destination_port, minute_unix) -> [Label, ...]``（查表時再合併）。"""
    label_lists: dict[tuple[int, int], list[str]] = defaultdict(list)
    csv_rows = 0
    skipped_ts = 0

    for path in csv_paths:
        logger.info("port_ts 聚合：讀取 %s", path.name)
        for chunk in pd.read_csv(
            path, encoding="latin-1", chunksize=chunksize, low_memory=False
        ):
            chunk.columns = [str(c).strip() for c in chunk.columns]
            if preprocess_chunk is not None:
                chunk = preprocess_chunk(chunk)
            if len(chunk) == 0:
                continue
            for col in PORT_TS_CSV_COLS:
                if col not in chunk.columns:
                    raise KeyError(
                        f"{path.name} 缺少欄位 {col}（port_ts 需要 Destination Port、Timestamp、Label）"
                    )

            ports = pd.to_numeric(chunk["Destination Port"], errors="coerce")
            minutes = _ts_minute_bucket_unix(
                _parse_csv_ts_series(
                    chunk["Timestamp"], utc_offset_hours=csv_ts_offset_hours
                )
            )
            labs = chunk["Label"].map(_normalize_label_str)

            for i in range(len(chunk)):
                csv_rows += 1
                minute = int(minutes.iloc[i])
                if minute < 0 or pd.isna(ports.iloc[i]):
                    skipped_ts += 1
                    continue
                key = (int(ports.iloc[i]), minute)
                label_lists[key].append(labs.iloc[i])

    stats = {
        "cic_rows": csv_rows,
        "unique_port_minute_keys": len(label_lists),
        "csv_rows_skipped_bad_ts_or_port": skipped_ts,
        "match_mode": "port_ts",
    }
    logger.info(
        "port_ts 查表：%d 筆 CSV -> %d 個 (port, 分鐘) 鍵",
        csv_rows,
        len(label_lists),
    )
    return label_lists, stats


def align_conn_with_port_ts(
    conn: pd.DataFrame,
    label_lists: dict[tuple[int, int], list[str]],
    *,
    benign_value: str = "BENIGN",
    minute_tolerance: int = 1,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """以 Zeek ``ts`` 分鐘桶 + ``id.orig_p`` / ``id.resp_p`` 對齊 CSV ``Destination Port``。"""
    required = ["ts", "id.orig_p", "id.resp_p"]
    missing = [c for c in required if c not in conn.columns]
    if missing:
        raise KeyError(f"port_ts 對齊 conn.log 缺少欄位：{missing}")

    minutes = _ts_minute_bucket_unix(
        (conn["ts"].astype(float)).map(lambda x: int(round(float(x)))).astype(np.int64)
    )
    labels_out: list[str | None] = []
    sides: list[str] = []
    matched_resp = 0
    matched_orig = 0

    for i in range(len(conn)):
        minute = int(minutes.iloc[i])
        resp_p = int(conn["id.resp_p"].iloc[i])
        orig_p = int(conn["id.orig_p"].iloc[i])
        lab = _lookup_port_ts_label(
            resp_p, minute, label_lists, minute_tolerance=minute_tolerance, benign_value=benign_value
        )
        if lab is not None:
            labels_out.append(lab)
            sides.append("resp_p")
            matched_resp += 1
            continue
        lab = _lookup_port_ts_label(
            orig_p, minute, label_lists, minute_tolerance=minute_tolerance, benign_value=benign_value
        )
        if lab is not None:
            labels_out.append(lab)
            sides.append("orig_p")
            matched_orig += 1
        else:
            labels_out.append(None)
            sides.append("")

    out = conn.copy()
    out[CIC_LABEL_COLUMN] = labels_out
    out["match_port_side"] = sides
    unlabeled = int(out[CIC_LABEL_COLUMN].isna().sum())
    out[CIC_LABEL_COLUMN] = out[CIC_LABEL_COLUMN].fillna("UNLABELED")
    out[BINARY_LABEL_COLUMN] = (out[CIC_LABEL_COLUMN] != benign_value).astype(int)
    out.loc[out[CIC_LABEL_COLUMN] == "UNLABELED", BINARY_LABEL_COLUMN] = -1

    stats = {
        "zeek_rows": len(out),
        "matched_resp_port": matched_resp,
        "matched_orig_port": matched_orig,
        "matched_total": matched_resp + matched_orig,
        "unlabeled": unlabeled,
    }
    return out, stats


def build_flow_id_only_agg(
    csv_paths: list[Path],
    *,
    benign_value: str = "BENIGN",
    chunksize: int = 100_000,
    preprocess_chunk: ChunkPreprocess | None = None,
) -> tuple[dict[str, str], dict[str, int]]:
    """自 CSV 建立 ``flow_id -> Label``（同 ID 多列先合併再聚合）。"""
    label_lists: dict[str, list[str]] = defaultdict(list)
    csv_rows = 0

    for path in csv_paths:
        logger.info("Flow ID-only 聚合：讀取 %s", path.name)
        for chunk in pd.read_csv(
            path, encoding="latin-1", chunksize=chunksize, low_memory=False
        ):
            chunk.columns = [str(c).strip() for c in chunk.columns]
            if preprocess_chunk is not None:
                chunk = preprocess_chunk(chunk)
            if len(chunk) == 0:
                continue
            for col in FLOW_ID_ONLY_CSV_COLS:
                if col not in chunk.columns:
                    raise KeyError(f"{path.name} 缺少欄位 {col}（flow_id_only 模式需要）")

            fid = chunk["Flow ID"].astype(str).str.strip()
            labs = chunk["Label"].map(_normalize_label_str)
            valid = fid != ""
            fid = fid.loc[valid]
            labs = labs.loc[valid]

            for i in range(len(fid)):
                csv_rows += 1
                label_lists[fid.iloc[i]].append(labs.iloc[i])

    fid_agg = {
        k: _aggregate_labels_for_flow(v, benign_value=benign_value)
        for k, v in label_lists.items()
    }
    stats = {
        "cic_rows": csv_rows,
        "unique_flow_id_keys": len(fid_agg),
        "match_mode": "flow_id_only",
    }
    logger.info(
        "Flow ID-only 查表：%d 筆 CSV -> %d 個唯一 Flow ID",
        csv_rows,
        len(fid_agg),
    )
    return fid_agg, stats


def _zeek_flow_id_series(conn: pd.DataFrame) -> pd.Series:
    """由 conn.log 端點向量化產生 canonical Flow ID。"""
    proto = _zeek_ip_proto(conn)
    oh = conn["id.orig_h"].astype(str).str.strip()
    rh = conn["id.resp_h"].astype(str).str.strip()
    op = _to_int(conn["id.orig_p"])
    rp = _to_int(conn["id.resp_p"])
    pr = proto.astype(np.int64)

    swap = (oh < rh) | ((oh == rh) & (op <= rp))
    h1 = oh.where(swap, rh)
    h2 = rh.where(swap, oh)
    p1 = op.where(swap, rp).astype(str)
    p2 = rp.where(swap, op).astype(str)
    return h1 + "-" + h2 + "-" + p1 + "-" + p2 + "-" + pr.astype(str)


def align_conn_with_flow_id_only(
    conn: pd.DataFrame,
    fid_agg: dict[str, str],
    *,
    benign_value: str = "BENIGN",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """僅以 canonical Flow ID 對齊（合併 CIC 同 ID 多筆 flow 的標籤）。"""
    required = ["id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p"]
    missing = [c for c in required if c not in conn.columns]
    if missing:
        raise KeyError(f"flow_id_only 對齊 conn.log 缺少欄位：{missing}")

    flow_ids = _zeek_flow_id_series(conn)
    labels = flow_ids.map(fid_agg)
    matched = int(labels.notna().sum())

    out = conn.copy()
    out["flow_id"] = flow_ids.values
    out[CIC_LABEL_COLUMN] = labels
    out["match_port_side"] = np.where(labels.notna(), "flow_id_only", "")
    unlabeled = int(labels.isna().sum())
    out[CIC_LABEL_COLUMN] = out[CIC_LABEL_COLUMN].fillna("UNLABELED")
    out[BINARY_LABEL_COLUMN] = (out[CIC_LABEL_COLUMN] != benign_value).astype(int)
    out.loc[out[CIC_LABEL_COLUMN] == "UNLABELED", BINARY_LABEL_COLUMN] = -1

    stats = {
        "zeek_rows": len(out),
        "matched_resp_port": matched,
        "matched_orig_port": 0,
        "matched_total": matched,
        "unlabeled": unlabeled,
    }
    return out, stats


def align_conn_with_flow_id_ts(
    conn: pd.DataFrame,
    label_lists: dict[tuple[str, int], list[str]],
    *,
    benign_value: str = "BENIGN",
    minute_tolerance: int = 1,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """以 Flow ID + 分鐘時間戳（±``minute_tolerance`` 分鐘）對齊 Zeek conn。"""
    required = ["ts", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p"]
    missing = [c for c in required if c not in conn.columns]
    if missing:
        raise KeyError(f"flow_id_ts 對齊 conn.log 缺少欄位：{missing}")

    proto = _zeek_ip_proto(conn)
    flow_ids: list[str] = []
    minutes: list[int] = []
    for i in range(len(conn)):
        flow_ids.append(
            zeek_conn_flow_id(
                conn["id.orig_h"].iloc[i],
                int(conn["id.orig_p"].iloc[i]),
                conn["id.resp_h"].iloc[i],
                int(conn["id.resp_p"].iloc[i]),
                int(proto.iloc[i]),
            )
        )
        zsec = int(round(float(conn["ts"].iloc[i])))
        minutes.append(int(_ts_minute_bucket_unix(pd.Series([zsec])).iloc[0]))

    labels: list[str | None] = []
    matched = 0
    for fid, minute in zip(flow_ids, minutes):
        lab = _lookup_flow_id_ts_label(
            fid,
            minute,
            label_lists,
            minute_tolerance=minute_tolerance,
            benign_value=benign_value,
        )
        if lab is not None:
            labels.append(lab)
            matched += 1
        else:
            labels.append(None)

    out = conn.copy()
    out["flow_id"] = flow_ids
    out["ts_minute"] = minutes
    out[CIC_LABEL_COLUMN] = labels
    out["match_port_side"] = ["flow_id_ts"] * len(out)
    unlabeled = int(out[CIC_LABEL_COLUMN].isna().sum())
    out[CIC_LABEL_COLUMN] = out[CIC_LABEL_COLUMN].fillna("UNLABELED")
    out[BINARY_LABEL_COLUMN] = (out[CIC_LABEL_COLUMN] != benign_value).astype(int)
    out.loc[out[CIC_LABEL_COLUMN] == "UNLABELED", BINARY_LABEL_COLUMN] = -1

    stats = {
        "zeek_rows": len(out),
        "matched_resp_port": 0,
        "matched_orig_port": 0,
        "matched_total": matched,
        "unlabeled": unlabeled,
    }
    return out, stats


def _lookup_flow_id_stats_label(
    key: FlowStatsKey,
    exact_lists: dict[FlowStatsKey, list[str]],
    pkt_lists: dict[FlowPktKey, list[str]],
    *,
    benign_value: str,
) -> tuple[str | None, str]:
    """先精確鍵，再 ``(flow_id, fwd_pkts, bwd_pkts)``。回傳 (label, match_kind)。"""
    combined = list(exact_lists.get(key, []))
    if combined:
        return _aggregate_labels_for_flow(combined, benign_value=benign_value), "flow_id_stats"
    pkt_key: FlowPktKey = (key[0], key[1], key[2])
    combined = list(pkt_lists.get(pkt_key, []))
    if combined:
        return (
            _aggregate_labels_for_flow(combined, benign_value=benign_value),
            "flow_id_stats_pkts",
        )
    return None, ""


def build_flow_id_stats_agg(
    csv_paths: list[Path],
    *,
    benign_value: str = "BENIGN",
    chunksize: int = 100_000,
    preprocess_chunk: ChunkPreprocess | None = None,
) -> tuple[
    dict[FlowStatsKey, list[str]],
    dict[FlowPktKey, list[str]],
    dict[str, int],
]:
    """自 CSV 建立 ``(flow_id, fwd_pkts, bwd_pkts, fwd_bytes, bwd_bytes)`` 與封包數後備鍵。"""
    _ = benign_value
    exact_lists: dict[FlowStatsKey, list[str]] = defaultdict(list)
    pkt_lists: dict[FlowPktKey, list[str]] = defaultdict(list)
    csv_rows = 0
    stat_cols = FLOW_ID_STATS_CSV_COLS[:-1]

    for path in csv_paths:
        logger.info("Flow ID+統計 聚合：讀取 %s", path.name)
        for chunk in pd.read_csv(
            path, encoding="latin-1", chunksize=chunksize, low_memory=False
        ):
            chunk.columns = [str(c).strip() for c in chunk.columns]
            if preprocess_chunk is not None:
                chunk = preprocess_chunk(chunk)
            if len(chunk) == 0:
                continue
            for col in FLOW_ID_STATS_CSV_COLS:
                if col not in chunk.columns:
                    raise KeyError(f"{path.name} 缺少欄位 {col}（flow_id_stats 模式需要）")

            fid = chunk["Flow ID"].astype(str).str.strip()
            nums = chunk[stat_cols[1:]].apply(pd.to_numeric, errors="coerce")
            valid = nums.notna().all(axis=1) & (fid != "")
            chunk = chunk.loc[valid]
            fid = fid.loc[valid]
            nums = nums.loc[valid].astype(np.int64)
            labs = chunk["Label"].map(_normalize_label_str)

            for i in range(len(chunk)):
                csv_rows += 1
                fp = int(nums["Total Fwd Packets"].iloc[i])
                bp = int(nums["Total Backward Packets"].iloc[i])
                fb = int(nums["Total Length of Fwd Packets"].iloc[i])
                bb = int(nums["Total Length of Bwd Packets"].iloc[i])
                flow = fid.iloc[i]
                exact_key: FlowStatsKey = (flow, fp, bp, fb, bb)
                pkt_key: FlowPktKey = (flow, fp, bp)
                exact_lists[exact_key].append(labs.iloc[i])
                pkt_lists[pkt_key].append(labs.iloc[i])

    exact_agg = {
        k: _aggregate_labels_for_flow(v, benign_value=benign_value)
        for k, v in exact_lists.items()
    }
    pkt_agg = {
        k: _aggregate_labels_for_flow(v, benign_value=benign_value)
        for k, v in pkt_lists.items()
    }
    stats = {
        "cic_rows": csv_rows,
        "unique_flow_stats_keys": len(exact_agg),
        "unique_flow_pkt_keys": len(pkt_agg),
        "match_mode": "flow_id_stats",
    }
    logger.info(
        "Flow ID+統計 查表：%d 筆 CSV -> %d 精確鍵、%d 封包數鍵",
        csv_rows,
        len(exact_agg),
        len(pkt_agg),
    )
    return exact_agg, pkt_agg, stats


def _zeek_flow_stats_key_df(conn: pd.DataFrame) -> pd.DataFrame:
    """向量化產生 canonical Flow ID 與 fwd/bwd 封包數、位元組。"""
    flow_id = _zeek_flow_id_series(conn)
    oh = conn["id.orig_h"].astype(str).str.strip()
    rh = conn["id.resp_h"].astype(str).str.strip()
    op = _to_int(conn["id.orig_p"])
    rp = _to_int(conn["id.resp_p"])
    swap = (oh < rh) | ((oh == rh) & (op <= rp))

    opk = _to_int(conn["orig_pkts"])
    rpk = _to_int(conn["resp_pkts"])
    ob = _to_int(conn["orig_bytes"]).to_numpy()
    rb = _to_int(conn["resp_bytes"]).to_numpy()
    if "orig_ip_bytes" in conn.columns and "resp_ip_bytes" in conn.columns:
        oip = _to_int(conn["orig_ip_bytes"]).to_numpy()
        rip = _to_int(conn["resp_ip_bytes"]).to_numpy()
        ob = np.where((ob == 0) & (oip > 0), oip, ob)
        rb = np.where((rb == 0) & (rip > 0), rip, rb)

    swap_arr = swap.to_numpy()
    fwd_pkts = np.where(swap_arr, opk, rpk)
    bwd_pkts = np.where(swap_arr, rpk, opk)
    fwd_bytes = np.where(swap_arr, ob, rb)
    bwd_bytes = np.where(swap_arr, rb, ob)

    return pd.DataFrame(
        {
            "flow_id": flow_id,
            "fwd_pkts": fwd_pkts.astype(np.int64),
            "bwd_pkts": bwd_pkts.astype(np.int64),
            "fwd_bytes": fwd_bytes.astype(np.int64),
            "bwd_bytes": bwd_bytes.astype(np.int64),
        },
        index=conn.index,
    )


def _flow_stats_lookup_df(
    exact_agg: dict[FlowStatsKey, str],
    pkt_agg: dict[FlowPktKey, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if exact_agg:
        exact_df = pd.DataFrame(
            [(*k, v) for k, v in exact_agg.items()],
            columns=[
                "flow_id",
                "fwd_pkts",
                "bwd_pkts",
                "fwd_bytes",
                "bwd_bytes",
                CIC_LABEL_COLUMN,
            ],
        )
    else:
        exact_df = pd.DataFrame(
            columns=[
                "flow_id",
                "fwd_pkts",
                "bwd_pkts",
                "fwd_bytes",
                "bwd_bytes",
                CIC_LABEL_COLUMN,
            ]
        )
    if pkt_agg:
        pkt_df = pd.DataFrame(
            [(*k, v) for k, v in pkt_agg.items()],
            columns=["flow_id", "fwd_pkts", "bwd_pkts", f"{CIC_LABEL_COLUMN}_pkt"],
        )
    else:
        pkt_df = pd.DataFrame(
            columns=["flow_id", "fwd_pkts", "bwd_pkts", f"{CIC_LABEL_COLUMN}_pkt"]
        )
    return exact_df, pkt_df


def align_conn_with_flow_id_stats(
    conn: pd.DataFrame,
    exact_agg: dict[FlowStatsKey, str],
    pkt_agg: dict[FlowPktKey, str],
    *,
    benign_value: str = "BENIGN",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """以 Flow ID + 封包數/位元組對齊 Zeek conn（不依賴時間）。"""
    required = [
        "id.orig_h",
        "id.orig_p",
        "id.resp_h",
        "id.resp_p",
        "orig_pkts",
        "resp_pkts",
        "orig_bytes",
        "resp_bytes",
    ]
    missing = [c for c in required if c not in conn.columns]
    if missing:
        raise KeyError(f"flow_id_stats 對齊 conn.log 缺少欄位：{missing}")

    keys = _zeek_flow_stats_key_df(conn)
    exact_df, pkt_df = _flow_stats_lookup_df(exact_agg, pkt_agg)
    merge_cols = ["flow_id", "fwd_pkts", "bwd_pkts", "fwd_bytes", "bwd_bytes"]
    pkt_cols = ["flow_id", "fwd_pkts", "bwd_pkts"]
    pkt_label_col = f"{CIC_LABEL_COLUMN}_pkt"

    merged = keys.merge(exact_df, on=merge_cols, how="left")
    exact_hit = merged[CIC_LABEL_COLUMN].notna()
    labels = merged[CIC_LABEL_COLUMN].copy()
    pkt_hit = pd.Series(False, index=keys.index)
    if not pkt_df.empty:
        pkt_vals = keys[pkt_cols].merge(pkt_df, on=pkt_cols, how="left")[pkt_label_col]
        fill_pkt = labels.isna() & pkt_vals.notna()
        labels = labels.fillna(pkt_vals)
        pkt_hit = fill_pkt

    match_kind = np.where(
        exact_hit,
        "flow_id_stats",
        np.where(pkt_hit, "flow_id_stats_pkts", ""),
    )

    out = conn.copy()
    out["flow_id"] = keys["flow_id"].values
    out[CIC_LABEL_COLUMN] = labels
    out["match_port_side"] = match_kind
    unlabeled = int(labels.isna().sum())
    out[CIC_LABEL_COLUMN] = out[CIC_LABEL_COLUMN].fillna("UNLABELED")
    out[BINARY_LABEL_COLUMN] = (out[CIC_LABEL_COLUMN] != benign_value).astype(int)
    out.loc[out[CIC_LABEL_COLUMN] == "UNLABELED", BINARY_LABEL_COLUMN] = -1

    matched_exact = int(exact_hit.sum())
    matched_pkts = int(pkt_hit.sum())
    stats = {
        "zeek_rows": len(out),
        "matched_resp_port": matched_exact,
        "matched_orig_port": matched_pkts,
        "matched_total": matched_exact + matched_pkts,
        "unlabeled": unlabeled,
    }
    return out, stats


def _zeek_ip_proto(conn: pd.DataFrame) -> pd.Series:
    """conn.log 的 IP 協定編號（6=TCP）。"""
    if "ip_proto" in conn.columns and conn["ip_proto"].notna().any():
        return _to_int(conn["ip_proto"])
    return pd.Series(6, index=conn.index, dtype=np.int64)


def _dur_us_zeek(duration) -> int:
    """Zeek interval（秒）-> 微秒整數，對齊 CIC Flow Duration。"""
    if duration is None or (isinstance(duration, float) and np.isnan(duration)):
        return -1
    return int(round(float(duration) * 1_000_000))


def _to_int(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(-1).astype(np.int64)


def _make_key_df(
    dest_port: pd.Series,
    orig_pkts: pd.Series,
    resp_pkts: pd.Series,
    orig_bytes: pd.Series,
    resp_bytes: pd.Series,
    dur_us: pd.Series,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dest_port": _to_int(dest_port),
            "fwd_pkts": _to_int(orig_pkts),
            "bwd_pkts": _to_int(resp_pkts),
            "fwd_bytes": _to_int(orig_bytes),
            "bwd_bytes": _to_int(resp_bytes),
            "dur_us": _to_int(dur_us),
        }
    )


def build_cic_lookup(
    csv_paths: list[Path],
    *,
    duration_tolerance_us: int = 0,
    benign_value: str = "BENIGN",
    match_mode: str = "stats",
    csv_ts_offset_hours: float = 3.0,
    preprocess_chunk: ChunkPreprocess | None = None,
) -> tuple[dict[tuple[int, ...], str], dict[str, int]]:
    """從一或多個 CIC CSV 建立 lookup：key -> Label。

    Args:
        match_mode: ``stats`` | ``stats_ts`` | ``tuple_ts``。
            ``stats_ts`` 需 CSV 含 ``Timestamp``；``tuple_ts`` 需含 ``Source IP`` 等欄位。
        csv_ts_offset_hours: 僅於 ``stats_ts`` / ``tuple_ts``：解析 CSV 時間後加的時數（預設 3，
            對齊 CIC PCAP 常用 UTC Zeek）。若對齊仍偏掉可改用 ``0`` 或 ``-4`` 等微調。
    """
    _ = benign_value
    if match_mode not in MATCH_MODES:
        raise ValueError(f"match_mode 必須為 {sorted(MATCH_MODES)}，收到 {match_mode}")
    if match_mode == "tuple_ts":
        return _build_tuple_ts_lookup(
            csv_paths,
            csv_ts_offset_hours=csv_ts_offset_hours,
            preprocess_chunk=preprocess_chunk,
        )

    df = _load_merged_cic(csv_paths, preprocess_chunk=preprocess_chunk)
    for col in CIC_KEY_COLS:
        if col not in df.columns:
            raise KeyError(f"CIC CSV 缺少欄位 {col}")

    df[CIC_KEY_COLS] = df[CIC_KEY_COLS].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=CIC_KEY_COLS)
    for col in CIC_KEY_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.int64)

    df["Label"] = df["Label"].astype(str).str.strip()
    key_df = _make_key_df(
        df["Destination Port"],
        df["Total Fwd Packets"],
        df["Total Backward Packets"],
        df["Total Length of Fwd Packets"],
        df["Total Length of Bwd Packets"],
        df["Flow Duration"],
    )
    key_df["Label"] = df["Label"].values

    group_cols = [
        "dest_port",
        "fwd_pkts",
        "bwd_pkts",
        "fwd_bytes",
        "bwd_bytes",
        "dur_us",
    ]
    if match_mode == "stats_ts":
        if "Timestamp" not in df.columns:
            raise KeyError("match_mode=stats_ts 需要 CSV 欄位 Timestamp")
        key_df["ts_sec"] = _ts_minute_bucket_unix(
            _parse_csv_ts_series(
                df["Timestamp"], utc_offset_hours=csv_ts_offset_hours
            )
        ).to_numpy()
        group_cols.append("ts_sec")

    grouped = (
        key_df.groupby(group_cols, as_index=False)["Label"].agg(
            lambda s: s.mode().iloc[0] if len(s.mode()) else s.iloc[0]
        )
    )

    lookup: dict[tuple[int, ...], str] = {}
    for _, r in grouped.iterrows():
        tup = tuple(int(r[c]) for c in group_cols)
        lookup[tup] = str(r["Label"])

    stats = {
        "cic_rows": len(df),
        "unique_keys": len(lookup),
        "match_mode": match_mode,
    }
    if duration_tolerance_us > 0:
        logger.info(
            "Lookup 建立完成（含 duration 容差 %d us 將於查詢時套用）",
            duration_tolerance_us,
        )
    else:
        logger.info(
            "Lookup 建立完成：%d 筆 CIC -> %d 個唯一鍵 [%s]",
            stats["cic_rows"],
            stats["unique_keys"],
            match_mode,
        )
    return lookup, stats


def _build_tuple_ts_lookup(
    csv_paths: list[Path],
    *,
    csv_ts_offset_hours: float = 3.0,
    preprocess_chunk: ChunkPreprocess | None = None,
) -> tuple[dict[tuple, str], dict[str, int]]:
    """以（雙向）五元組 + Unix 秒 + Flow Duration（微秒）建立 lookup。"""
    df = _load_merged_cic(csv_paths, preprocess_chunk=preprocess_chunk)
    for col in TUPLE_CSV_COLS + ["Label"]:
        if col not in df.columns:
            raise KeyError(f"tuple_ts 對齊需要 CSV 欄位：{col}")

    df["Label"] = df["Label"].astype(str).str.strip()
    ts_sec = _ts_minute_bucket_unix(
        _parse_csv_ts_series(df["Timestamp"], utc_offset_hours=csv_ts_offset_hours)
    )
    df["Flow Duration"] = pd.to_numeric(df["Flow Duration"], errors="coerce")
    df["Source Port"] = pd.to_numeric(df["Source Port"], errors="coerce").astype("Int64")
    df["Destination Port"] = pd.to_numeric(df["Destination Port"], errors="coerce").astype(
        "Int64"
    )
    df["Protocol"] = pd.to_numeric(df["Protocol"], errors="coerce").astype("Int64")
    df = df.dropna(
        subset=["Source IP", "Source Port", "Destination IP", "Destination Port", "Protocol", "Flow Duration"]
    )

    lookup: dict[tuple, str] = {}
    collisions = 0
    for i in range(len(df)):
        sip = str(df["Source IP"].iloc[i]).strip()
        dip = str(df["Destination IP"].iloc[i]).strip()
        sp = int(df["Source Port"].iloc[i])
        dp = int(df["Destination Port"].iloc[i])
        pr = int(df["Protocol"].iloc[i])
        d_us = int(df["Flow Duration"].iloc[i])
        ts = int(ts_sec.iloc[i])
        lab = df["Label"].iloc[i]
        for key in (
            (sip, sp, dip, dp, pr, ts, d_us),
            (dip, dp, sip, sp, pr, ts, d_us),
        ):
            if key in lookup and lookup[key] != lab:
                collisions += 1
            lookup[key] = lab

    stats = {
        "cic_rows": len(df),
        "unique_keys": len(lookup),
        "match_mode": "tuple_ts",
        "key_collisions": collisions,
    }
    logger.info(
        "tuple_ts Lookup：%d 筆 CIC，%d 個查詢鍵，標籤衝突 %d",
        stats["cic_rows"],
        stats["unique_keys"],
        collisions,
    )
    return lookup, stats


def _lookup_label(
    lookup: dict[tuple[int, ...], str],
    key_row: pd.Series,
    duration_tolerance_us: int,
    *,
    use_ts: bool = False,
) -> str | None:
    base = (
        int(key_row["fwd_pkts"]),
        int(key_row["bwd_pkts"]),
        int(key_row["fwd_bytes"]),
        int(key_row["bwd_bytes"]),
    )
    dur = int(key_row["dur_us"])
    port = int(key_row["dest_port"])
    ts_sec = int(key_row["ts_sec"]) if use_ts else None

    if duration_tolerance_us <= 0:
        candidates = [dur]
    else:
        candidates = range(dur - duration_tolerance_us, dur + duration_tolerance_us + 1)

    for d in candidates:
        if use_ts and ts_sec is not None:
            key: tuple = (port, *base, d, ts_sec)
        else:
            key = (port, *base, d)
        label = lookup.get(key)
        if label is not None:
            return label
    return None


def align_conn_with_cic(
    conn: pd.DataFrame,
    lookup: dict[tuple[int, ...], str],
    *,
    duration_tolerance_us: int = 1,
    benign_value: str = "BENIGN",
    match_mode: str = "stats",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """為 Zeek conn DataFrame 貼上 CIC Label（``stats`` 或 ``stats_ts``）。"""
    use_ts = match_mode == "stats_ts"
    required = [
        "id.orig_p",
        "id.resp_p",
        "orig_pkts",
        "resp_pkts",
        "orig_bytes",
        "resp_bytes",
        "duration",
    ]
    if use_ts and "ts" not in conn.columns:
        raise KeyError("stats_ts 對齊需要 conn.log 欄位 ts")
    missing = [c for c in required if c not in conn.columns]
    if missing:
        raise KeyError(f"conn.log 缺少欄位：{missing}")

    dur_us = conn["duration"].map(_dur_us_zeek)
    base_keys = _make_key_df(
        conn["id.resp_p"],
        conn["orig_pkts"],
        conn["resp_pkts"],
        conn["orig_bytes"],
        conn["resp_bytes"],
        dur_us,
    )
    if use_ts:
        zsec = (conn["ts"].astype(float)).map(lambda x: int(round(float(x)))).astype(np.int64)
        base_keys["ts_sec"] = _ts_minute_bucket_unix(zsec)
    orig_keys = base_keys.copy()
    orig_keys["dest_port"] = _to_int(conn["id.orig_p"])

    labels: list[str | None] = []
    port_sides: list[str | None] = []
    matched_resp = 0
    matched_orig = 0
    for i in range(len(conn)):
        lab = _lookup_label(
            lookup, base_keys.iloc[i], duration_tolerance_us, use_ts=use_ts
        )
        if lab is not None:
            labels.append(lab)
            port_sides.append("resp_p")
            matched_resp += 1
            continue
        lab = _lookup_label(
            lookup, orig_keys.iloc[i], duration_tolerance_us, use_ts=use_ts
        )
        if lab is not None:
            labels.append(lab)
            port_sides.append("orig_p")
            matched_orig += 1
        else:
            labels.append(None)
            port_sides.append(None)

    out = conn.copy()
    out[CIC_LABEL_COLUMN] = labels
    out["match_port_side"] = port_sides
    unlabeled = int(out[CIC_LABEL_COLUMN].isna().sum())
    out[CIC_LABEL_COLUMN] = out[CIC_LABEL_COLUMN].fillna("UNLABELED")
    out[BINARY_LABEL_COLUMN] = (out[CIC_LABEL_COLUMN] != benign_value).astype(int)
    out.loc[out[CIC_LABEL_COLUMN] == "UNLABELED", BINARY_LABEL_COLUMN] = -1

    stats = {
        "zeek_rows": len(out),
        "matched_resp_port": matched_resp,
        "matched_orig_port": matched_orig,
        "matched_total": matched_resp + matched_orig,
        "unlabeled": unlabeled,
    }
    return out, stats


def align_conn_with_tuple_ts(
    conn: pd.DataFrame,
    lookup: dict[tuple, str],
    *,
    duration_tolerance_us: int = 1,
    benign_value: str = "BENIGN",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """五元組 + 時間戳 + duration（``tuple_ts`` lookup）對齊。"""
    required = [
        "ts",
        "id.orig_h",
        "id.orig_p",
        "id.resp_h",
        "id.resp_p",
        "duration",
    ]
    missing = [c for c in required if c not in conn.columns]
    if missing:
        raise KeyError(f"tuple_ts 對齊 conn.log 缺少欄位：{missing}")

    proto_ser = _zeek_ip_proto(conn)
    zeek_ts_bucket = _ts_minute_bucket_unix(
        (conn["ts"].astype(float)).map(lambda x: int(round(float(x)))).astype(np.int64)
    )
    labels: list[str | None] = []
    matched = 0
    tol = max(0, int(duration_tolerance_us))

    for i in range(len(conn)):
        ts_sec = int(zeek_ts_bucket.iloc[i])
        dur = _dur_us_zeek(conn["duration"].iloc[i])
        oh = str(conn["id.orig_h"].iloc[i]).strip()
        op = int(conn["id.orig_p"].iloc[i])
        rh = str(conn["id.resp_h"].iloc[i]).strip()
        rp = int(conn["id.resp_p"].iloc[i])
        pr = int(proto_ser.iloc[i])
        lab: str | None = None
        for d in range(dur - tol, dur + tol + 1):
            for key in (
                (oh, op, rh, rp, pr, ts_sec, d),
                (rh, rp, oh, op, pr, ts_sec, d),
            ):
                lab = lookup.get(key)
                if lab is not None:
                    break
            if lab is not None:
                break
        if lab is not None:
            matched += 1
        labels.append(lab)

    out = conn.copy()
    out[CIC_LABEL_COLUMN] = labels
    out["match_port_side"] = ["tuple_ts"] * len(out)
    unlabeled = int(out[CIC_LABEL_COLUMN].isna().sum())
    out[CIC_LABEL_COLUMN] = out[CIC_LABEL_COLUMN].fillna("UNLABELED")
    out[BINARY_LABEL_COLUMN] = (out[CIC_LABEL_COLUMN] != benign_value).astype(int)
    out.loc[out[CIC_LABEL_COLUMN] == "UNLABELED", BINARY_LABEL_COLUMN] = -1

    stats = {
        "zeek_rows": len(out),
        "matched_resp_port": matched,
        "matched_orig_port": 0,
        "matched_total": matched,
        "unlabeled": unlabeled,
    }
    return out, stats


def label_zeek_capture(
    capture: str,
    zeek_dir: Path,
    cic_csv_dir: Path,
    output_dir: Path,
    *,
    log_name: str = "conn.log",
    duration_tolerance_us: int = 1,
    benign_value: str = "BENIGN",
    match_mode: str = "stats",
    csv_ts_offset_hours: float = 3.0,
    minute_tolerance: int = 1,
    csv_paths: list[Path] | None = None,
    preprocess_chunk: ChunkPreprocess | None = None,
    flow_id_agg: dict[str, str] | None = None,
    port_ts_agg: dict[tuple[int, int], list[str]] | None = None,
) -> dict[str, int]:
    """對單一擷取目錄執行對齊並寫出 conn_labeled.csv。

    Args:
        match_mode: 見模組說明；``flow_id_stats`` / ``flow_id_ts`` 用 GeneratedLabelledFlows。
        csv_ts_offset_hours: ``flow_id_ts`` / ``port_ts``：CSV 時間解析偏移（小時）。
        minute_tolerance: ``flow_id_ts`` / ``port_ts``：Zeek 分鐘 ±N 內合併 CSV 列（預設 1）。
        csv_paths: 若提供則略過 ``CAPTURE_TO_CSV``（IDS-2018 用）。
        preprocess_chunk: CSV 分塊前處理（2018 欄位正規化、依主機 IP 篩選）。
        flow_id_agg: 已建好的全域 Flow ID 查表（``flow_id_only``）；提供時不再讀 CSV。
        port_ts_agg: 已建好的全域 (port, 分鐘) 查表（``port_ts``）；提供時不再讀 CSV。
    """
    if match_mode not in MATCH_MODES:
        raise ValueError(f"match_mode 必須為 {sorted(MATCH_MODES)}")

    log_path = zeek_dir / capture / log_name
    if not log_path.is_file():
        raise FileNotFoundError(log_path)

    if csv_paths is None:
        if capture not in CAPTURE_TO_CSV:
            raise ValueError(f"未知擷取目錄 {capture}，已知：{list(CAPTURE_TO_CSV)}")
        csv_paths = [cic_csv_dir / name for name in CAPTURE_TO_CSV[capture]]
    for p in csv_paths:
        if not p.is_file():
            raise FileNotFoundError(f"找不到 CIC CSV：{p}")

    conn = read_zeek_log(log_path)
    if match_mode == "flow_id_only":
        if flow_id_agg is not None:
            fid_agg = flow_id_agg
            cic_stats = {"match_mode": "flow_id_only", "csv_lookup_reused": True}
        else:
            fid_agg, cic_stats = build_flow_id_only_agg(
                csv_paths,
                benign_value=benign_value,
                preprocess_chunk=preprocess_chunk,
            )
        labeled, align_stats = align_conn_with_flow_id_only(
            conn,
            fid_agg,
            benign_value=benign_value,
        )
    elif match_mode == "flow_id_stats":
        exact_agg, pkt_agg, cic_stats = build_flow_id_stats_agg(
            csv_paths,
            benign_value=benign_value,
            preprocess_chunk=preprocess_chunk,
        )
        labeled, align_stats = align_conn_with_flow_id_stats(
            conn,
            exact_agg,
            pkt_agg,
            benign_value=benign_value,
        )
    elif match_mode == "flow_id_ts":
        label_lists, cic_stats = build_flow_id_ts_agg(
            csv_paths,
            benign_value=benign_value,
            csv_ts_offset_hours=csv_ts_offset_hours,
            preprocess_chunk=preprocess_chunk,
        )
        cic_stats["minute_tolerance"] = minute_tolerance
        labeled, align_stats = align_conn_with_flow_id_ts(
            conn,
            label_lists,
            benign_value=benign_value,
            minute_tolerance=minute_tolerance,
        )
    elif match_mode == "port_ts":
        if port_ts_agg is not None:
            pt_lists = port_ts_agg
            cic_stats = {"match_mode": "port_ts", "csv_lookup_reused": True}
        else:
            pt_lists, cic_stats = build_port_ts_agg(
                csv_paths,
                benign_value=benign_value,
                csv_ts_offset_hours=csv_ts_offset_hours,
                preprocess_chunk=preprocess_chunk,
            )
        cic_stats["minute_tolerance"] = minute_tolerance
        labeled, align_stats = align_conn_with_port_ts(
            conn,
            pt_lists,
            benign_value=benign_value,
            minute_tolerance=minute_tolerance,
        )
    else:
        lookup, cic_stats = build_cic_lookup(
            csv_paths,
            duration_tolerance_us=duration_tolerance_us,
            benign_value=benign_value,
            match_mode=match_mode,
            csv_ts_offset_hours=csv_ts_offset_hours,
            preprocess_chunk=preprocess_chunk,
        )
        if match_mode == "tuple_ts":
            labeled, align_stats = align_conn_with_tuple_ts(
                conn,
                lookup,
                duration_tolerance_us=duration_tolerance_us,
                benign_value=benign_value,
            )
        else:
            labeled, align_stats = align_conn_with_cic(
                conn,
                lookup,
                duration_tolerance_us=duration_tolerance_us,
                benign_value=benign_value,
                match_mode=match_mode,
            )

    out_dir = output_dir / capture
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "conn_labeled.csv"
    labeled.to_csv(out_path, index=False)
    logger.info("寫入 %s", out_path)

    rate = align_stats["matched_total"] / max(align_stats["zeek_rows"], 1)
    logger.info(
        "[%s] 對齊率 %.2f%% (%d/%d)，未標註 %d",
        capture,
        rate * 100,
        align_stats["matched_total"],
        align_stats["zeek_rows"],
        align_stats["unlabeled"],
    )
    return {**cic_stats, **align_stats, "match_rate": rate}


def resolve_label_csv_paths(
    cic_dir: Path,
    cic_csv_files: list[Path] | None = None,
) -> list[Path]:
    """合併 --cic-csv 指定檔與 cic_dir 目錄列舉（單檔 cic_dir 亦可）。"""
    paths: list[Path] = []
    seen: set[str] = set()
    for raw in cic_csv_files or []:
        p = Path(raw).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"找不到 CIC CSV：{p}")
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            paths.append(p)
    if paths:
        return paths
    paths = resolve_cic_csv_paths(cic_dir)
    return paths


def label_all_captures_2018(
    zeek_dir: Path,
    cic_csv_dir: Path,
    output_dir: Path,
    *,
    captures: list[str] | None = None,
    duration_tolerance_us: int = 1,
    match_mode: str = "flow_id_only",
    csv_ts_offset_hours: float = 3.0,
    minute_tolerance: int = 1,
    csv_paths: list[Path] | None = None,
    benign_value: str = "BENIGN",
) -> pd.DataFrame:
    """IDS-2018：zeek_dir 下每個 cap*/UCAP* 子目錄對應同日 cic_csv_dir 內 CSV。

    ``flow_id_only`` 時僅掃描 CSV 一次建全域 Flow ID 查表，各 cap 只做 conn.log hash 查表。
    """
    if csv_paths is None:
        csv_paths = resolve_cic_csv_paths(cic_csv_dir)
    if not csv_paths:
        raise FileNotFoundError(f"找不到 CIC CSV：{cic_csv_dir}")

    schema = detect_cic_2018_schema(csv_paths)
    effective_mode = resolve_2018_match_mode(match_mode, schema)
    if effective_mode != match_mode:
        logger.warning(
            "2018 CSV 欄位不支援 %s，改用 %s（flow_id=%s, ip=%s）",
            match_mode,
            effective_mode,
            schema["has_flow_id"],
            schema["has_ip"],
        )
    if not schema["has_ip"]:
        logger.warning(
            "CSV 無 Src/Dst IP（如 TrafficForML 僅 Dst Port），無法依擷取主機篩選；"
            "對齊使用全日全網 flow，易碰撞、對齊率參考價值有限。"
        )

    caps = captures or discover_zeek_captures(zeek_dir)
    if not caps:
        logger.warning("zeek_dir 下無含 conn.log 的子目錄：%s", zeek_dir)
        return pd.DataFrame()

    logger.info(
        "2018 貼標：%d 個擷取、%d 個 CSV、match_mode=%s",
        len(caps),
        len(csv_paths),
        effective_mode,
    )

    global_flow_id_agg: dict[str, str] | None = None
    global_port_ts_agg: dict[tuple[int, int], list[str]] | None = None
    global_cic_stats: dict[str, int] = {}
    if effective_mode == "flow_id_only" and schema["has_flow_id"]:
        logger.info(
            "flow_id_only：單次掃描 %d 個 CSV 建全域 Flow ID 查表（各 cap 僅 hash 查表）",
            len(csv_paths),
        )
        global_flow_id_agg, global_cic_stats = build_flow_id_only_agg(
            csv_paths,
            benign_value=benign_value,
            preprocess_chunk=make_2018_normalize_preprocess(),
        )
        global_cic_stats["csv_scan_once"] = 1
    elif effective_mode == "port_ts":
        logger.info(
            "port_ts：單次掃描 %d 個 CSV 建全域 (Destination Port, 分鐘) 查表",
            len(csv_paths),
        )
        global_port_ts_agg, global_cic_stats = build_port_ts_agg(
            csv_paths,
            benign_value=benign_value,
            csv_ts_offset_hours=csv_ts_offset_hours,
            preprocess_chunk=make_2018_normalize_preprocess(),
        )
        global_cic_stats["csv_scan_once"] = 1

    rows = []
    for cap in caps:
        host_ip = extract_capture_host_ip(cap) if schema["has_ip"] else None
        preprocess = None
        reuse_lookup = (
            (effective_mode == "flow_id_only" and global_flow_id_agg is not None)
            or (effective_mode == "port_ts" and global_port_ts_agg is not None)
        )
        if not reuse_lookup:
            preprocess = make_2018_chunk_preprocess(
                host_ip,
                filter_by_host=schema["has_ip"],
            )
        try:
            stats = label_zeek_capture(
                cap,
                zeek_dir,
                cic_csv_dir,
                output_dir,
                duration_tolerance_us=duration_tolerance_us,
                benign_value=benign_value,
                match_mode=effective_mode,
                csv_ts_offset_hours=csv_ts_offset_hours,
                minute_tolerance=minute_tolerance,
                csv_paths=csv_paths,
                preprocess_chunk=preprocess,
                flow_id_agg=global_flow_id_agg,
                port_ts_agg=global_port_ts_agg,
            )
            row = {
                "capture": cap,
                "host_ip": host_ip or "",
                "match_mode": effective_mode,
                **stats,
            }
            if global_cic_stats:
                row["global_unique_flow_ids"] = global_cic_stats.get(
                    "unique_flow_id_keys", 0
                )
                row["global_unique_port_minute_keys"] = global_cic_stats.get(
                    "unique_port_minute_keys", 0
                )
            rows.append(row)
        except Exception as exc:  # noqa: BLE001
            logger.exception("[%s] 對齊失敗：%s", cap, exc)
            rows.append({"capture": cap, "host_ip": host_ip or "", "error": str(exc)})
    return pd.DataFrame(rows)


def label_all_captures(
    zeek_dir: Path,
    cic_csv_dir: Path,
    output_dir: Path,
    *,
    captures: list[str] | None = None,
    duration_tolerance_us: int = 1,
    match_mode: str = "stats",
    csv_ts_offset_hours: float = 3.0,
    minute_tolerance: int = 1,
    layout: str = "auto",
    csv_paths: list[Path] | None = None,
) -> pd.DataFrame:
    """對所有（或指定）擷取目錄執行對齊。layout=auto 時自動判斷 2017 / 2018。"""
    if layout == "auto":
        layout = "2018" if is_2018_zeek_layout(zeek_dir) else "2017"
    if layout == "2018":
        return label_all_captures_2018(
            zeek_dir,
            cic_csv_dir,
            output_dir,
            captures=captures,
            duration_tolerance_us=duration_tolerance_us,
            match_mode=match_mode,
            csv_ts_offset_hours=csv_ts_offset_hours,
            minute_tolerance=minute_tolerance,
            csv_paths=csv_paths,
        )

    caps = captures or list(CAPTURE_TO_CSV.keys())
    rows = []
    for cap in caps:
        if not (zeek_dir / cap).is_dir():
            logger.warning("略過不存在的擷取目錄：%s", cap)
            continue
        try:
            stats = label_zeek_capture(
                cap,
                zeek_dir,
                cic_csv_dir,
                output_dir,
                duration_tolerance_us=duration_tolerance_us,
                match_mode=match_mode,
                csv_ts_offset_hours=csv_ts_offset_hours,
                minute_tolerance=minute_tolerance,
            )
            rows.append({"capture": cap, **stats})
        except Exception as exc:  # noqa: BLE001
            logger.exception("[%s] 對齊失敗：%s", cap, exc)
            rows.append({"capture": cap, "error": str(exc)})
    return pd.DataFrame(rows)
