"""一次性訓練所有模型並產生對照表。

用法：
    python -m scripts.evaluate --config config/config.yaml
    python -m scripts.evaluate --config config/config.yaml --models autoencoder iforest
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import (  # noqa: E402
    SUPPORTED_MODELS,
    evaluate_result,
    summarize_models,
    train_model,
)
from src.utils import get_logger, load_config  # noqa: E402

logger = get_logger("scripts.evaluate")

DEFAULT_MODELS = ["iforest", "ocsvm", "autoencoder", "transformer_ae"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AnomalyEye end-to-end evaluation for one or more models."
    )
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        choices=sorted(SUPPORTED_MODELS),
        help="要評估的模型清單（預設：%s）" % DEFAULT_MODELS,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    all_metrics: dict[str, dict] = {}
    for name in args.models:
        try:
            result = train_model(cfg, name)
            metrics = evaluate_result(cfg, result)
            all_metrics[name] = metrics
        except Exception as exc:  # noqa: BLE001
            logger.exception("[%s] 訓練/評估失敗：%s", name, exc)

    if all_metrics:
        df = summarize_models(cfg, all_metrics)
        logger.info("\n%s", df.to_string(index=False))
    else:
        logger.warning("沒有任何模型成功完成。")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
