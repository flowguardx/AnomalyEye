"""將 Zeek conn.log 與 CIC CSV 對齊並寫出帶 Label 的 conn_labeled.csv。

用法（IDS-2017）：
    python -m scripts.label_zeek_from_cic
    python -m scripts.label_zeek_from_cic --capture Monday-WorkingHours

用法（IDS-2018 TrafficForML：僅 Dst Port + 時間，不比封包數）：
    python -m scripts.label_zeek_from_cic --layout 2018 ^
        --zeek-dir data/zeek_logs/cse-cic-ids2018/Thursday-22-02-2018 ^
        --cic-csv data/raw/cse-cic-ids2018/Thursday-22-02-2018/Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv ^
        --output-dir data/processed/zeek_labeled/cse-cic-ids2018/Thursday-22-02-2018 ^
        --match-mode port_ts

用法（IDS-2018 Tuesday + 含 Flow ID 的 CSV）：
    python -m scripts.label_zeek_from_cic --layout 2018 ^
        --zeek-dir data/zeek_logs/cse-cic-ids2018/Tuesday-20-02-2018 ^
        --cic-csv data/raw/cse-cic-ids2018/Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv ^
        --output-dir data/processed/zeek_labeled/cse-cic-ids2018/Tuesday-20-02-2018 ^
        --match-mode flow_id_only

或改用已分片的 CSV 目錄（較省記憶體，內容相同）：
    --cic-dir data/raw/cse-cic-ids2018/Thuesday-20-02-2018_parts
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cic_zeek_align import (  # noqa: E402
    CAPTURE_TO_CSV,
    MATCH_MODES,
    detect_cic_2018_schema,
    discover_zeek_captures,
    extract_capture_host_ip,
    is_2018_zeek_layout,
    label_all_captures,
    label_zeek_capture,
    make_2018_chunk_preprocess,
    resolve_2018_match_mode,
    resolve_label_csv_paths,
)
from src.utils import get_logger  # noqa: E402

logger = get_logger("scripts.label_zeek_from_cic")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Align Zeek conn.log with CIC CSV labels.")
    p.add_argument(
        "--zeek-dir",
        type=Path,
        default=ROOT / "data" / "zeek_logs",
    )
    p.add_argument(
        "--cic-dir",
        type=Path,
        default=ROOT / "data" / "raw" / "MachineLearningCVE" / "MachineLearningCVE",
        help="CIC CSV 目錄（2018 可為 *_parts 資料夾）",
    )
    p.add_argument(
        "--cic-csv",
        type=Path,
        action="append",
        default=[],
        dest="cic_csv_files",
        help="直接指定一個或多個 CSV（可重複下參數）；指定後優先於 --cic-dir 列舉",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "zeek_labeled",
    )
    p.add_argument(
        "--layout",
        type=str,
        default="auto",
        choices=("auto", "2017", "2018"),
        help="auto=依 zeek_dir 子目錄結構判斷；2018=cap*/UCAP* 每 pcap 一資料夾",
    )
    p.add_argument(
        "--capture",
        type=str,
        default="",
        help="只處理單一擷取目錄；2018 為 capDESKTOP-... 子目錄名",
    )
    p.add_argument(
        "--duration-tolerance",
        type=int,
        default=1,
        help="Flow Duration 微秒容差（flow_id_only 不使用）",
    )
    p.add_argument(
        "--match-mode",
        type=str,
        default="flow_id_only",
        choices=sorted(MATCH_MODES),
        help="2018 含 Flow ID 時建議 flow_id_only",
    )
    p.add_argument(
        "--csv-ts-offset-hours",
        type=float,
        default=3.0,
        help="stats_ts / flow_id_ts / port_ts：CSV 時間解析偏移（小時，預設 3）",
    )
    p.add_argument(
        "--minute-tolerance",
        type=int,
        default=1,
        help="flow_id_ts / port_ts：Zeek 分鐘 ±N 內合併 CSV 列（預設 1）",
    )
    return p.parse_args()


def _resolve_layout(zeek_dir: Path, layout: str) -> str:
    if layout != "auto":
        return layout
    return "2018" if is_2018_zeek_layout(zeek_dir) else "2017"


def _csv_paths_for_run(args: argparse.Namespace) -> list[Path]:
    return resolve_label_csv_paths(args.cic_dir, args.cic_csv_files or None)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    layout = _resolve_layout(args.zeek_dir, args.layout)

    try:
        csv_paths = _csv_paths_for_run(args)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    if args.capture:
        if layout == "2018":
            if not csv_paths:
                logger.error("請用 --cic-csv 或 --cic-dir 指定 CIC CSV")
                return 1
            schema = detect_cic_2018_schema(csv_paths)
            effective_mode = resolve_2018_match_mode(args.match_mode, schema)
            if effective_mode != "flow_id_only" and args.match_mode == "flow_id_only":
                logger.warning("已改用 %s（CSV 欄位限制）", effective_mode)
            host_ip = extract_capture_host_ip(args.capture) if schema["has_ip"] else None
            preprocess = make_2018_chunk_preprocess(
                host_ip,
                filter_by_host=schema["has_ip"],
            )
            label_zeek_capture(
                args.capture,
                args.zeek_dir,
                args.cic_dir,
                args.output_dir,
                duration_tolerance_us=args.duration_tolerance,
                match_mode=effective_mode,
                csv_ts_offset_hours=args.csv_ts_offset_hours,
                minute_tolerance=args.minute_tolerance,
                csv_paths=csv_paths,
                preprocess_chunk=preprocess,
            )
        else:
            if args.capture not in CAPTURE_TO_CSV:
                logger.error("未知 capture：%s，可選 %s", args.capture, list(CAPTURE_TO_CSV))
                return 1
            label_zeek_capture(
                args.capture,
                args.zeek_dir,
                args.cic_dir,
                args.output_dir,
                duration_tolerance_us=args.duration_tolerance,
                match_mode=args.match_mode,
                csv_ts_offset_hours=args.csv_ts_offset_hours,
                minute_tolerance=args.minute_tolerance,
            )
    else:
        if layout == "2018":
            caps = discover_zeek_captures(args.zeek_dir)
            logger.info(
                "2018 layout：%d 個擷取、%d 個 CSV 檔、match_mode=%s",
                len(caps),
                len(csv_paths),
                args.match_mode,
            )
        summary = label_all_captures(
            args.zeek_dir,
            args.cic_dir,
            args.output_dir,
            duration_tolerance_us=args.duration_tolerance,
            match_mode=args.match_mode,
            csv_ts_offset_hours=args.csv_ts_offset_hours,
            minute_tolerance=args.minute_tolerance,
            layout=layout,
            csv_paths=csv_paths if layout == "2018" else None,
        )
        out = args.output_dir / "alignment_summary.csv"
        summary.to_csv(out, index=False)
        logger.info("摘要寫入 %s\n%s", out, summary.to_string(index=False))

    logger.info(
        "完成。訓練請將 config_zeek.yaml 的 zeek_labeled_dir 指到 --output-dir"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
