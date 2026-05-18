"""以 CIC CSV 訓練的模型，對 Zeek conn.log 推論並輸出各擷取日預測攻擊數。

建議流程（優於在 Zeek 上重新訓練）：
  1. python -m scripts.train --config config/config.yaml --model autoencoder
  2. python -m scripts.predict_zeek --config config/config.yaml --model autoencoder

用法：
    python -m scripts.predict_zeek --config config/config.yaml --model iforest
    python -m scripts.predict_zeek --config config/config.yaml --model autoencoder \\
        --zeek-dir data/zeek_logs --no-ground-truth
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import SUPPORTED_MODELS, predict_zeek_by_capture  # noqa: E402
from src.utils import get_logger, load_config  # noqa: E402

logger = get_logger("scripts.predict_zeek")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Score Zeek conn.log with a model trained on CIC CSV."
    )
    p.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="CSV 訓練時使用的設定檔（需含已保存的 model 與 preprocess）",
    )
    p.add_argument(
        "--model",
        type=str,
        required=True,
        choices=sorted(SUPPORTED_MODELS),
        help="已訓練的模型名稱",
    )
    p.add_argument(
        "--zeek-dir",
        type=Path,
        default=ROOT / "data" / "zeek_logs",
        help="Zeek 擷取目錄（子資料夾為各星期 PCAP 對應日）",
    )
    p.add_argument(
        "--log-name",
        type=str,
        default="conn.log",
        help="每個擷取目錄內的 log 檔名",
    )
    p.add_argument(
        "--labeled-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "zeek_labeled",
        help="conn_labeled.csv 根目錄：供對照與逐 Label 正判率（需列數與 conn.log 一致）",
    )
    p.add_argument(
        "--no-ground-truth",
        action="store_true",
        help="不讀取 conn_labeled.csv，僅輸出模型預測攻擊數",
    )
    p.add_argument(
        "--no-per-label-metrics",
        action="store_true",
        help="不計算逐 Label 準確率與二元 precision/recall/F1（僅預測彙總）",
    )
    p.add_argument(
        "--threshold-mode",
        type=str,
        default="labeled_benign",
        choices=sorted(["train", "labeled_benign"]),
        help=(
            "labeled_benign=以 conn_labeled 中 BENIGN 分數取 config 的 percentile 重校（預設）；"
            "train=使用 CIC 訓練門檻（Zeek 上常全判攻擊）"
        ),
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    summary = predict_zeek_by_capture(
        cfg,
        args.model,
        zeek_dir=args.zeek_dir,
        log_name=args.log_name,
        labeled_dir=None if args.no_ground_truth else args.labeled_dir,
        benign_value=str(cfg.data.benign_value),
        with_ground_truth=not args.no_ground_truth,
        per_label_metrics=not args.no_per_label_metrics,
        threshold_mode=args.threshold_mode,
    )

    cols = [
        "capture",
        "total_conn_rows",
        "scored_flows",
        "predicted_attack",
        "predicted_attack_rate",
    ]
    if "cic_labeled_attack" in summary.columns:
        cols.extend(["cic_labeled_flows", "cic_labeled_attack", "cic_labeled_attack_rate"])
    for c in (
        "threshold_source",
        "train_threshold",
        "score_p50",
        "score_p95",
        "n_labeled_eval",
        "binary_accuracy",
        "precision",
        "recall",
        "f1",
    ):
        if c in summary.columns:
            cols.append(c)

    print("\n=== 各擷取日攻擊數量（模型預測）===\n")
    print(summary[cols].to_string(index=False))
    print()

    pl_path = Path(cfg.paths.metrics_dir) / f"zeek_predict_{args.model}_per_label.csv"
    if pl_path.is_file() and not args.no_per_label_metrics:
        print("=== 逐 Label 正判率（accuracy，僅已對齊樣本）===\n")
        print(pd.read_csv(pl_path).to_string(index=False))
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
