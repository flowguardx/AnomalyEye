"""以 2017（或其它來源）訓練的模型，在 2018 Zeek 標註資料上評估 acc / AUC（含 hybrid）。

會寫入 ``results/metrics/zeek_holdout_*`` JSON，並產生與域內評估相同的
``results/figures/zeek_holdout_<model>_<tag>_{roc,pr,score_distribution}.png``
（Hybrid 檔名含 ``_hybrid`` 後綴）。

用法（2017 Zeek 訓練 → 2018 驗證）：
  python -m scripts.train --config config/config_zeek.yaml --model autoencoder
  python -m scripts.label_zeek_from_cic --layout 2018 ...
  python -m scripts.evaluate_zeek_transfer \\
      --train-config config/config_zeek.yaml \\
      --model autoencoder \\
      --zeek-dir data/zeek_logs/cse-cic-ids2018/Tuesday-20-02-2018 \\
      --labeled-dir data/processed/zeek_labeled/cse-cic-ids2018/Tuesday-20-02-2018
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.pipeline import SUPPORTED_MODELS, evaluate_zeek_holdout  # noqa: E402
from src.utils import get_logger, load_config  # noqa: E402

logger = get_logger("scripts.evaluate_zeek_transfer")

COL_UNSUP = "無監督 (不含 hybrid)"
COL_HYBRID = "Hybrid 融合"

HOLDOUT_METRICS = (
    "binary_accuracy",
    "precision",
    "recall",
    "f1",
    "auc_roc",
    "auc_pr",
)


def extract_holdout_metrics(result: dict, mode: str) -> dict[str, float | None]:
    """從 evaluate_zeek_holdout 結果抽出單一模式（unsupervised / hybrid）的指標。"""
    if mode not in ("unsupervised", "hybrid"):
        raise ValueError(f"mode 須為 unsupervised 或 hybrid，收到：{mode}")
    if mode == "hybrid":
        block = result.get("hybrid_fused")
        pl = result.get("hybrid_per_label") or {}
        threshold = result.get("hybrid_threshold")
        threshold_source = result.get("hybrid_threshold_source")
    else:
        block = result.get("unsupervised")
        pl = result.get("per_label") or {}
        threshold = result.get("threshold")
        threshold_source = result.get("threshold_source")

    out: dict[str, float | None] = {}
    for m in ("binary_accuracy", "precision", "recall", "f1"):
        val = pl.get(m)
        out[m] = float(val) if val is not None else None
    for m in ("auc_roc", "auc_pr"):
        val = (block or {}).get(m)
        out[m] = float(val) if val is not None else None
    out["threshold"] = float(threshold) if threshold is not None else None
    out["threshold_source"] = (
        str(threshold_source) if threshold_source is not None else None
    )
    return out


def hybrid_metrics_available(result: dict) -> bool:
    return result.get("hybrid_fused") is not None or result.get("hybrid_per_label") is not None


def build_all_models_summary(results: dict[str, dict]) -> pd.DataFrame:
    """多模型長表：每列為 (model, mode) 與各項指標。"""
    rows: list[dict] = []
    for model_name in sorted(results):
        result = results[model_name]
        for mode in ("unsupervised", "hybrid"):
            if mode == "hybrid" and not hybrid_metrics_available(result):
                continue
            row = extract_holdout_metrics(result, mode)
            row["model"] = model_name
            row["mode"] = mode
            row["n_scored"] = result.get("n_scored")
            row["n_normal"] = result.get("n_normal")
            row["n_attack"] = result.get("n_attack")
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    cols = ["model", "mode", "n_scored", "n_normal", "n_attack", *HOLDOUT_METRICS, "threshold", "threshold_source"]
    return pd.DataFrame(rows)[cols]


def pivot_metric_by_mode(summary: pd.DataFrame, metric: str) -> pd.DataFrame:
    """寬表：列=model，欄=unsupervised / hybrid。"""
    if summary.empty or metric not in summary.columns:
        return pd.DataFrame()
    sub = summary[["model", "mode", metric]].copy()
    wide = sub.pivot(index="model", columns="mode", values=metric)
    wide = wide.reindex(columns=["unsupervised", "hybrid"])
    if "hybrid" in wide.columns and "unsupervised" in wide.columns:
        wide["Δ (hybrid − unsupervised)"] = wide["hybrid"] - wide["unsupervised"]
    return wide.reset_index()


def _attack_metric(block: dict | None, key: str) -> float | None:
    if not block:
        return None
    report = block.get("classification_report", {})
    attack = report.get("Attack", {})
    val = attack.get(key)
    return float(val) if val is not None else None


def _row_from_blocks(
    metric: str,
    unsup_block: dict | None,
    hybrid_block: dict | None,
    *,
    per_label_unsup: dict | None = None,
    per_label_hybrid: dict | None = None,
    unsup_top: dict | None = None,
    hybrid_top: dict | None = None,
) -> dict[str, float | None]:
    """從 unsupervised / hybrid 區塊抽出同一指標以便並排。"""
    if metric == "binary_accuracy":
        u = (per_label_unsup or {}).get("binary_accuracy")
        h = (per_label_hybrid or {}).get("binary_accuracy")
    elif metric == "precision":
        u = (per_label_unsup or {}).get("precision")
        h = (per_label_hybrid or {}).get("precision")
    elif metric == "recall":
        u = (per_label_unsup or {}).get("recall")
        h = (per_label_hybrid or {}).get("recall")
    elif metric == "f1":
        u = (per_label_unsup or {}).get("f1")
        h = (per_label_hybrid or {}).get("f1")
    elif metric == "auc_roc":
        u = (unsup_block or {}).get("auc_roc")
        h = (hybrid_block or {}).get("auc_roc")
    elif metric == "auc_pr":
        u = (unsup_block or {}).get("auc_pr")
        h = (hybrid_block or {}).get("auc_pr")
    elif metric == "threshold":
        u = (unsup_top or {}).get("threshold")
        h = (hybrid_top or {}).get("hybrid_threshold")
    elif metric == "threshold_source":
        return {COL_UNSUP: None, COL_HYBRID: None}  # 字串另處理
    else:
        u = _attack_metric(unsup_block, metric)
        h = _attack_metric(hybrid_block, metric)
    return {COL_UNSUP: u, COL_HYBRID: h}


def build_comparison_table(result: dict) -> pd.DataFrame:
    """無監督 vs Hybrid 並排對照表。"""
    unsup = result.get("unsupervised")
    hybrid = result.get("hybrid_fused")
    pl_u = result.get("per_label")
    pl_h = result.get("hybrid_per_label")

    metric_rows = [
        "binary_accuracy",
        "precision",
        "recall",
        "f1",
        "auc_roc",
        "auc_pr",
        "threshold",
    ]
    rows: list[dict] = []
    for m in metric_rows:
        row = _row_from_blocks(
            m, unsup, hybrid, per_label_unsup=pl_u, per_label_hybrid=pl_h,
            unsup_top=result, hybrid_top=result,
        )
        row["metric"] = m
        rows.append(row)

    df = pd.DataFrame(rows).set_index("metric")
    if hybrid is None and pl_h is None:
        df[COL_HYBRID] = None

    # 差值欄（hybrid - 無監督）
    diff = []
    for m in metric_rows:
        u, h = df.loc[m, COL_UNSUP], df.loc[m, COL_HYBRID]
        if u is not None and h is not None and not (pd.isna(u) or pd.isna(h)):
            diff.append(float(h) - float(u))
        else:
            diff.append(None)
    df["Δ (hybrid − 無監督)"] = diff
    return df.reset_index()


def _plot_max_samples_from_args(args: argparse.Namespace) -> int | None:
    if getattr(args, "no_plot_subsample", False):
        return 0
    return getattr(args, "plot_max_samples", None)


def add_plot_subsample_arguments(parser: argparse.ArgumentParser) -> None:
    g = parser.add_mutually_exclusive_group()
    g.add_argument(
        "--plot-max-samples",
        type=int,
        default=None,
        metavar="N",
        help="繪圖最多使用 N 筆分數（分層抽樣）；未指定則用 config evaluation.plot_max_samples",
    )
    g.add_argument(
        "--no-plot-subsample",
        action="store_true",
        help="繪圖使用全量分數（大資料集可能很慢）",
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate a trained model (with optional hybrid) on labeled Zeek holdout data."
    )
    p.add_argument(
        "--train-config",
        type=str,
        default="config/config_zeek.yaml",
        help="訓練時使用的設定檔（需含已保存的 model / preprocess / hybrid）",
    )
    p.add_argument(
        "--model",
        type=str,
        required=True,
        choices=sorted(SUPPORTED_MODELS),
    )
    p.add_argument("--zeek-dir", type=Path, required=True)
    p.add_argument("--labeled-dir", type=Path, required=True)
    p.add_argument(
        "--no-hybrid",
        action="store_true",
        help="不載入 hybrid（僅輸出無監督欄；預設會同時計算兩者並對照）",
    )
    p.add_argument(
        "--threshold-mode",
        type=str,
        default="labeled_benign",
        choices=["train", "labeled_benign"],
        help="2018 上重校門檻方式（預設 labeled_benign）",
    )
    add_plot_subsample_arguments(p)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.train_config)

    result = evaluate_zeek_holdout(
        cfg,
        args.model,
        zeek_dir=args.zeek_dir,
        labeled_dir=args.labeled_dir,
        use_hybrid=not args.no_hybrid,
        threshold_mode=args.threshold_mode,
        plot_max_samples=_plot_max_samples_from_args(args),
    )

    tag = Path(result.get("zeek_dir", "holdout")).name
    metrics_dir = Path(cfg.paths.metrics_dir)

    print(f"\n=== Holdout 評估 | model={args.model} ===")
    print(f"zeek_dir:  {result.get('zeek_dir')}")
    print(
        f"n_scored:  {result.get('n_scored')} "
        f"(normal={result.get('n_normal')}, attack={result.get('n_attack')})"
    )
    print(
        f"門檻來源:  無監督={result.get('threshold_source')} "
        f"hybrid={result.get('hybrid_threshold_source', '—')}"
    )

    cmp_df = build_comparison_table(result)
    print("\n=== 無監督 vs Hybrid 對照 ===\n")
    print(cmp_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    cmp_path = metrics_dir / f"zeek_holdout_{args.model}_{tag}_comparison.csv"
    cmp_path.parent.mkdir(parents=True, exist_ok=True)
    cmp_df.to_csv(cmp_path, index=False, encoding="utf-8-sig")
    logger.info("對照表已寫入 %s", cmp_path)

    if args.no_hybrid:
        print("\n（已加 --no-hybrid，Hybrid 欄為空）")
    elif result.get("hybrid_fused") is None:
        print(
            "\n⚠ 未找到 hybrid 模型或指標；請確認訓練時 hybrid.enabled=true "
            f"且存在 results/models/{args.model}_hybrid.joblib"
        )

    w = result.get("hybrid_fusion_weight_unsupervised")
    if w is not None:
        print(f"\nHybrid 融合權重 w（無監督）= {w}")

    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
