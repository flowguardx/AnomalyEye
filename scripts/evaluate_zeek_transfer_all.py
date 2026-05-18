"""一次評估四種模型在 2018 Zeek holdout 上的無監督 vs Hybrid 指標並彙總對照。

用法（2017 CSV 訓練、四模型皆已保存 preprocess + hybrid）：
  python -m scripts.evaluate_zeek_transfer_all \\
      --train-config config/config.yaml \\
      --zeek-dir data/zeek_logs/cse-cic-ids2018/Tuesday-20-02-2018 \\
      --labeled-dir data/processed/zeek_labeled/cse-cic-ids2018/Tuesday-20-02-2018

輸出：
  results/metrics/zeek_holdout_all_<tag>_summary_long.csv
  results/metrics/zeek_holdout_all_<tag>_pivot_<metric>.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts.evaluate_zeek_transfer import (  # noqa: E402
    HOLDOUT_METRICS,
    build_all_models_summary,
    pivot_metric_by_mode,
)
from scripts.evaluate_zeek_transfer import (  # noqa: E402
    _plot_max_samples_from_args,
    add_plot_subsample_arguments,
)
from src.pipeline import SUPPORTED_MODELS, evaluate_zeek_holdout  # noqa: E402
from src.utils import get_logger, load_config  # noqa: E402

logger = get_logger("scripts.evaluate_zeek_transfer_all")

DEFAULT_MODELS = sorted(SUPPORTED_MODELS)
PIVOT_METRICS = ("binary_accuracy", "f1", "auc_roc", "auc_pr")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate all trained models on labeled Zeek holdout (unsupervised + hybrid)."
    )
    p.add_argument(
        "--train-config",
        type=str,
        default="config/config.yaml",
        help="訓練時使用的設定檔",
    )
    p.add_argument("--zeek-dir", type=Path, required=True)
    p.add_argument("--labeled-dir", type=Path, required=True)
    p.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        choices=sorted(SUPPORTED_MODELS),
        metavar="MODEL",
        help=f"要評估的模型（預設全部：{', '.join(DEFAULT_MODELS)}）",
    )
    p.add_argument(
        "--skip-missing",
        action="store_true",
        default=True,
        help="缺少 preprocess/模型檔時跳過（預設開啟）",
    )
    p.add_argument(
        "--fail-on-missing",
        action="store_true",
        help="任一模型未訓練則整批失敗（覆寫 --skip-missing）",
    )
    p.add_argument(
        "--threshold-mode",
        type=str,
        default="labeled_benign",
        choices=["train", "labeled_benign"],
    )
    add_plot_subsample_arguments(p)
    return p.parse_args()


def _preprocess_exists(cfg, model_name: str) -> bool:
    path = Path(cfg.paths.models_dir) / f"{model_name}_preprocess.joblib"
    return path.is_file()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.train_config)
    skip_missing = args.skip_missing and not args.fail_on_missing
    metrics_dir = Path(cfg.paths.metrics_dir)
    tag = args.zeek_dir.name
    plot_cap = _plot_max_samples_from_args(args)

    results: dict[str, dict] = {}
    skipped: list[str] = []
    errors: list[str] = []

    for model_name in args.models:
        if not _preprocess_exists(cfg, model_name):
            msg = f"{model_name}: 缺少 {model_name}_preprocess.joblib"
            if skip_missing:
                logger.warning("跳過 — %s", msg)
                skipped.append(model_name)
                continue
            errors.append(msg)
            continue

        logger.info("評估模型 %s …", model_name)
        try:
            results[model_name] = evaluate_zeek_holdout(
                cfg,
                model_name,
                zeek_dir=args.zeek_dir,
                labeled_dir=args.labeled_dir,
                use_hybrid=True,
                threshold_mode=args.threshold_mode,
                plot_max_samples=plot_cap,
            )
        except FileNotFoundError as exc:
            if skip_missing:
                logger.warning("跳過 %s — %s", model_name, exc)
                skipped.append(model_name)
                continue
            errors.append(f"{model_name}: {exc}")

    if errors:
        for e in errors:
            logger.error("%s", e)
        return 1

    if not results:
        logger.error("沒有任何模型完成評估（請先 train 四種模型）")
        return 1

    summary = build_all_models_summary(results)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    long_path = metrics_dir / f"zeek_holdout_all_{tag}_summary_long.csv"
    summary.to_csv(long_path, index=False, encoding="utf-8-sig")

    print(f"\n=== 全模型 Holdout | tag={tag} ===")
    print(f"zeek_dir:    {args.zeek_dir}")
    print(f"labeled_dir: {args.labeled_dir}")
    print(f"評估模型:    {', '.join(sorted(results))}")
    if skipped:
        print(f"已跳過:      {', '.join(skipped)}")
    if results:
        r0 = next(iter(results.values()))
        print(
            f"n_scored:    {r0.get('n_scored')} "
            f"(normal={r0.get('n_normal')}, attack={r0.get('n_attack')})"
        )

    for metric in PIVOT_METRICS:
        wide = pivot_metric_by_mode(summary, metric)
        if wide.empty:
            continue
        pivot_path = metrics_dir / f"zeek_holdout_all_{tag}_pivot_{metric}.csv"
        wide.to_csv(pivot_path, index=False, encoding="utf-8-sig")
        print(f"\n--- {metric} (unsupervised vs hybrid) ---\n")
        print(wide.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\n長表已寫入: {long_path}")

    missing_hybrid = [
        m
        for m in sorted(results)
        if not (
            results[m].get("hybrid_fused") is not None
            or results[m].get("hybrid_per_label")
        )
    ]
    if missing_hybrid:
        print(
            "\n⚠ 以下模型無 Hybrid 指標（訓練時請設 hybrid.enabled=true 並確認 "
            f"*_hybrid.joblib 存在）：{', '.join(missing_hybrid)}"
        )

    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
