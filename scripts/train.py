"""訓練單一模型並輸出評估結果。

用法：
    python -m scripts.train --config config/config.yaml --model autoencoder
    python -m scripts.train --config config/config.yaml --model iforest
    python -m scripts.train --config config/config.yaml --model ocsvm
    python -m scripts.train --config config/config.yaml --model transformer_ae
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 讓 `python scripts/train.py` 直接執行時也能找到專案根目錄
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import SUPPORTED_MODELS, evaluate_result, train_model  # noqa: E402
from src.utils import get_logger, load_config  # noqa: E402

logger = get_logger("scripts.train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AnomalyEye model.")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="設定檔路徑",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=sorted(SUPPORTED_MODELS),
        help="要訓練的模型名稱",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    result = train_model(cfg, args.model)
    metrics = evaluate_result(cfg, result)

    logger.info("Done. AUC-ROC=%s AUC-PR=%s", metrics.get("auc_roc"), metrics.get("auc_pr"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
