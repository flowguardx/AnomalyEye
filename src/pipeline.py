"""統一的訓練 / 評估 pipeline，被 scripts/train.py 與 scripts/evaluate.py 共用。

設計重點：
- 將 load → preprocess → train → score → evaluate 串成可重用的函式
- 不同模型（autoencoder / transformer_ae / iforest / ocsvm）共用相同的
  「split + 異常分數」介面，方便後續對比實驗
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import json
import joblib
import numpy as np
import pandas as pd
import torch

from .data import load_cic_dataset, load_zeek_conn_dataset
from .evaluation import (
    compute_binary_metrics,
    per_attack_breakdown,
    per_attack_breakdown_to_dataframe,
    per_label_anomaly_accuracy,
    plot_pr_curve,
    plot_roc_curve,
    plot_score_distribution,
    plot_training_curve,
    save_metrics_json,
    subsample_binary_scores_for_plots,
)
from .data.zeek_parser import read_zeek_log
from .features import (
    DatasetSplit,
    PreprocessArtifacts,
    ZEEK_CONTEXT_COLUMNS,
    add_zeek_context_features,
    build_feature_matrix,
    engineer_zeek_conn_to_cic,
    prepare_one_class_split,
    resample_supervised,
    transform_feature_matrix,
)
from .models.hybrid_detector import (
    fuse_anomaly_scores,
    load_hybrid_model,
    save_hybrid_model,
    supervised_attack_probability,
    train_supervised_detector,
)
from .models import (
    AnomalyAutoencoder,
    TransformerAutoencoder,
    autoencoder_scores,
    choose_threshold,
    sklearn_anomaly_scores,
    train_autoencoder,
    train_isolation_forest,
    train_one_class_svm,
)

ZEEK_THRESHOLD_MODES = frozenset({"train", "labeled_benign"})
from .utils import Config, get_logger, resolve_device, set_seed


def resolve_plot_max_samples(
    cfg: Config,
    override: int | None = None,
) -> int | None:
    """繪圖用分數上限；``None`` 表示不抽樣。CLI 覆寫優先於 config。"""
    if override is not None:
        return int(override) if int(override) > 0 else None
    raw = cfg.evaluation.get("plot_max_samples")
    if raw is None:
        return None
    val = int(raw)
    return val if val > 0 else None

logger = get_logger(__name__)


SUPPORTED_MODELS = {"autoencoder", "transformer_ae", "iforest", "ocsvm"}

_SKLEARN_MODEL_FILES = {
    "iforest": "isolation_forest.joblib",
    "ocsvm": "one_class_svm.joblib",
}
_TORCH_MODEL_FILES = {
    "autoencoder": "autoencoder.pth",
    "transformer_ae": "transformer_ae.pth",
}


@dataclass
class TrainResult:
    model_name: str
    split: DatasetSplit
    artifacts: PreprocessArtifacts
    threshold: float
    scores_normal_test: np.ndarray
    scores_attack_test: np.ndarray
    history: dict[str, list[float]] | None = None
    # 混合偵測（可選）
    threshold_fused: float | None = None
    scores_normal_fused: np.ndarray | None = None
    scores_attack_fused: np.ndarray | None = None
    fusion_weight: float | None = None


def _load_dataset(cfg: Config) -> pd.DataFrame:
    """依 ``data.source`` 載入 CSV 或 Zeek conn.log。"""
    source = str(cfg.data.get("source", "csv")).lower()
    if source == "csv":
        return load_cic_dataset(
            Path(cfg.paths.raw_dir),
            pattern=cfg.data.csv_pattern,
            label_column=cfg.data.label_column,
            benign_value=cfg.data.benign_value,
            drop_duplicates=bool(cfg.data.drop_duplicates),
        )
    if source == "zeek":
        z = cfg.data.get("zeek", Config({}))
        max_rows = z.get("max_rows_per_capture")
        return load_zeek_conn_dataset(
            Path(cfg.paths.zeek_dir),
            log_name=str(z.get("log_name", "conn.log")),
            label_mode=str(z.get("label_mode", "coarse")),
            labeled_dir=str(
                cfg.paths.get("zeek_labeled_dir", "data/processed/zeek_labeled")
            ),
            benign_captures=list(z.get("benign_captures", ["Monday-WorkingHours"])),
            non_benign_as_attack=bool(z.get("non_benign_as_attack", True)),
            benign_value=str(cfg.data.benign_value),
            drop_duplicates=bool(cfg.data.drop_duplicates),
            drop_unlabeled=bool(z.get("drop_unlabeled", True)),
            max_rows_per_capture=int(max_rows) if max_rows else None,
        )
    raise ValueError(f"未知 data.source：{source}，請用 csv 或 zeek")


def _load_and_split(cfg: Config) -> tuple[DatasetSplit, PreprocessArtifacts]:
    set_seed(int(cfg.project.seed))

    df = _load_dataset(cfg)

    use_zeek = str(cfg.data.get("source", "csv")).lower() == "zeek"
    if use_zeek:
        df = engineer_zeek_conn_to_cic(df)
        z = cfg.data.get("zeek", Config({}))
        if bool(z.get("context_features", True)):
            df = add_zeek_context_features(df)

    feature_candidates = list(cfg.features.selected)
    if use_zeek and bool(cfg.data.get("zeek", Config({})).get("context_features", True)):
        for col in ZEEK_CONTEXT_COLUMNS:
            if col not in feature_candidates:
                feature_candidates.append(col)

    df_feat, feature_cols = build_feature_matrix(
        df,
        feature_candidates=feature_candidates,
        drop_inf=bool(cfg.features.drop_inf),
        drop_na=bool(cfg.features.drop_na),
        drop_constant=bool(cfg.features.get("drop_constant", True)),
        ignore_missing=bool(cfg.features.ignore_missing),
    )

    h = cfg.get("hybrid", Config({}))
    split, artifacts = prepare_one_class_split(
        df_feat,
        feature_cols=feature_cols,
        label_column=cfg.data.label_column,
        binary_column="is_anomaly",
        scaler_kind=str(cfg.preprocessing.scaler),
        test_size=float(cfg.preprocessing.test_size),
        val_size=float(cfg.preprocessing.val_size),
        random_state=int(cfg.project.seed),
        attack_supervised_fraction=float(h.get("attack_train_fraction", 0.0))
        if bool(h.get("enabled", False))
        else 0.0,
        max_normal_for_supervised=int(h["max_normal_samples"])
        if h.get("max_normal_samples")
        else None,
    )
    return split, artifacts


def _train_hybrid_if_enabled(
    cfg: Config,
    split: DatasetSplit,
    models_dir: Path,
    model_name: str,
) -> Any | None:
    h = cfg.get("hybrid", Config({}))
    if not bool(h.get("enabled", False)):
        return None
    if split.X_supervised is None or split.y_supervised is None:
        logger.warning("混合偵測已啟用但無監督訓練資料，略過")
        return None

    X = split.X_supervised
    y = split.y_supervised
    X, y = resample_supervised(
        X,
        y,
        str(h.get("resample", "none")),
        random_state=int(cfg.project.seed),
    )
    model = train_supervised_detector(
        X,
        y,
        kind=str(h.get("supervised_model", "random_forest")),
        class_weight=str(h.get("class_weight", "balanced")) or None,
        random_state=int(cfg.project.seed),
        max_train_samples=int(h["max_train_samples"]) if h.get("max_train_samples") else None,
    )
    save_hybrid_model(model, models_dir / f"{model_name}_hybrid.joblib")
    return model


def _train_torch_ae(
    cfg: Config,
    split: DatasetSplit,
    *,
    transformer: bool = False,
) -> tuple[torch.nn.Module, dict[str, list[float]]]:
    device = resolve_device(str(cfg.project.device))
    input_dim = split.X_train.shape[1]
    logger.info(
        "Torch device = %s | model = %s | input_dim = %d",
        device,
        "TransformerAutoencoder" if transformer else "AnomalyAutoencoder",
        input_dim,
    )

    if transformer:
        m_cfg = cfg.transformer_ae
        model = TransformerAutoencoder(
            input_dim=input_dim,
            d_model=int(m_cfg.d_model),
            nhead=int(m_cfg.nhead),
            num_layers=int(m_cfg.num_layers),
            dim_feedforward=int(m_cfg.dim_feedforward),
            dropout=float(m_cfg.dropout),
        )
        history = train_autoencoder(
            model,
            split.X_train,
            split.X_val if len(split.X_val) else None,
            epochs=int(m_cfg.epochs),
            batch_size=int(m_cfg.batch_size),
            learning_rate=float(m_cfg.learning_rate),
            grad_clip=float(m_cfg.get("grad_clip", 1.0)) if m_cfg.get("grad_clip") is not None else None,
            device=device,
        )
    else:
        m_cfg = cfg.autoencoder
        model = AnomalyAutoencoder(
            input_dim=input_dim,
            hidden_dims=list(m_cfg.hidden_dims),
            bottleneck_dim=int(m_cfg.bottleneck_dim),
            dropout=float(m_cfg.dropout),
            activation=str(m_cfg.activation),
        )
        history = train_autoencoder(
            model,
            split.X_train,
            split.X_val if len(split.X_val) else None,
            epochs=int(m_cfg.epochs),
            batch_size=int(m_cfg.batch_size),
            learning_rate=float(m_cfg.learning_rate),
            weight_decay=float(m_cfg.weight_decay),
            early_stopping_patience=int(m_cfg.early_stopping_patience)
            if m_cfg.early_stopping_patience else None,
            grad_clip=float(m_cfg.get("grad_clip", 1.0)) if m_cfg.get("grad_clip") is not None else None,
            device=device,
        )

    return model, {
        "train_loss": history.train_loss,
        "val_loss": history.val_loss,
    }


def train_model(cfg: Config, model_name: str) -> TrainResult:
    """訓練單一模型並回傳測試集分數。"""
    model_name = model_name.lower()
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"未知模型：{model_name}，可選 {sorted(SUPPORTED_MODELS)}")

    logger.info("=== Train model: %s ===", model_name)
    split, artifacts = _load_and_split(cfg)
    device = resolve_device(str(cfg.project.device))
    models_dir = Path(cfg.paths.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    history: dict[str, list[float]] | None = None

    if model_name == "autoencoder":
        model, history = _train_torch_ae(cfg, split, transformer=False)
        scores_normal = autoencoder_scores(model, split.X_test_normal, device=device)
        scores_attack = autoencoder_scores(model, split.X_test_attack, device=device)
        scores_val = autoencoder_scores(model, split.X_val, device=device) if len(split.X_val) else scores_normal
        torch.save(model.state_dict(), models_dir / "autoencoder.pth")

    elif model_name == "transformer_ae":
        model, history = _train_torch_ae(cfg, split, transformer=True)
        scores_normal = autoencoder_scores(model, split.X_test_normal, device=device)
        scores_attack = autoencoder_scores(model, split.X_test_attack, device=device)
        scores_val = autoencoder_scores(model, split.X_val, device=device) if len(split.X_val) else scores_normal
        torch.save(model.state_dict(), models_dir / "transformer_ae.pth")

    elif model_name == "iforest":
        b = cfg.baselines.isolation_forest
        model = train_isolation_forest(
            split.X_train,
            n_estimators=int(b.n_estimators),
            contamination=b.contamination,
            max_samples=b.max_samples,
            random_state=int(b.random_state),
        )
        scores_normal = sklearn_anomaly_scores(model, split.X_test_normal)
        scores_attack = sklearn_anomaly_scores(model, split.X_test_attack)
        scores_val = sklearn_anomaly_scores(model, split.X_val) if len(split.X_val) else scores_normal
        joblib.dump(model, models_dir / "isolation_forest.joblib")

    elif model_name == "ocsvm":
        b = cfg.baselines.one_class_svm
        model = train_one_class_svm(
            split.X_train,
            kernel=str(b.kernel),
            nu=float(b.nu),
            gamma=b.gamma,
            max_train_samples=int(b.max_train_samples) if b.max_train_samples else None,
            random_state=int(cfg.project.seed),
        )
        scores_normal = sklearn_anomaly_scores(model, split.X_test_normal)
        scores_attack = sklearn_anomaly_scores(model, split.X_test_attack)
        scores_val = sklearn_anomaly_scores(model, split.X_val) if len(split.X_val) else scores_normal
        joblib.dump(model, models_dir / "one_class_svm.joblib")

    else:  # pragma: no cover - defensive
        raise RuntimeError(model_name)

    artifacts.save(models_dir / f"{model_name}_preprocess.joblib")

    threshold = choose_threshold(
        scores_val,
        scores_attack if str(cfg.threshold.method) == "f1_max" else None,
        method=str(cfg.threshold.method),
        percentile=float(cfg.threshold.percentile),
    )
    logger.info("[%s] threshold = %.6f", model_name, threshold)

    hybrid_model = _train_hybrid_if_enabled(cfg, split, models_dir, model_name)
    threshold_fused: float | None = None
    scores_normal_fused: np.ndarray | None = None
    scores_attack_fused: np.ndarray | None = None
    fusion_weight: float | None = None
    if hybrid_model is not None:
        h = cfg.get("hybrid", Config({}))
        fusion_weight = float(h.get("fusion_weight_unsupervised", 0.6))
        sup_val = (
            supervised_attack_probability(hybrid_model, split.X_val)
            if len(split.X_val)
            else np.array([], dtype=np.float64)
        )
        sup_normal = supervised_attack_probability(hybrid_model, split.X_test_normal)
        sup_attack = supervised_attack_probability(hybrid_model, split.X_test_attack)
        val_fused = (
            fuse_anomaly_scores(scores_val, sup_val, weight_unsupervised=fusion_weight)
            if len(scores_val)
            else scores_normal
        )
        scores_normal_fused = fuse_anomaly_scores(
            scores_normal, sup_normal, weight_unsupervised=fusion_weight
        )
        scores_attack_fused = fuse_anomaly_scores(
            scores_attack, sup_attack, weight_unsupervised=fusion_weight
        )
        threshold_fused = choose_threshold(
            val_fused,
            scores_attack_fused if str(cfg.threshold.method) == "f1_max" else None,
            method=str(cfg.threshold.method),
            percentile=float(cfg.threshold.percentile),
        )
        logger.info(
            "[%s] hybrid fusion w=%.2f threshold_fused=%.6f",
            model_name,
            fusion_weight,
            threshold_fused,
        )

    return TrainResult(
        model_name=model_name,
        split=split,
        artifacts=artifacts,
        threshold=threshold,
        scores_normal_test=scores_normal,
        scores_attack_test=scores_attack,
        history=history,
        threshold_fused=threshold_fused,
        scores_normal_fused=scores_normal_fused,
        scores_attack_fused=scores_attack_fused,
        fusion_weight=fusion_weight,
    )


def evaluate_result(cfg: Config, result: TrainResult) -> dict[str, Any]:
    """以 TrainResult 計算指標、繪圖、寫入結果。"""
    metrics_dir = Path(cfg.paths.metrics_dir)
    figures_dir = Path(cfg.paths.figures_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics = compute_binary_metrics(
        result.scores_normal_test,
        result.scores_attack_test,
        result.threshold,
    )
    metrics["model"] = result.model_name

    min_rel = int(cfg.evaluation.get("min_reliable_attack_count", 30))
    if bool(cfg.evaluation.per_attack_breakdown):
        per_attack = per_attack_breakdown(
            result.scores_attack_test,
            result.split.labels_test_attack,
            result.threshold,
            min_reliable_count=min_rel,
        )
        metrics["per_attack"] = per_attack

        if per_attack:
            header = f"[{result.model_name}] per-attack detection rate:"
            rows = sorted(
                per_attack.items(),
                key=lambda kv: kv[1]["count"],
                reverse=True,
            )
            lines = [header]
            lines.append(
                f"  {'attack':<28} {'count':>8}  {'det':>8}  {'rate':>7}  {'ok':>4}"
            )
            for label, stats in rows:
                ok = "Y" if stats.get("reliable", True) else "N*"
                lines.append(
                    f"  {label:<28} {int(stats['count']):>8}  "
                    f"{int(stats['detected']):>8}  {stats['detection_rate']:>7.3f}  {ok:>4}"
                )
            lines.append("  (* n < %d：樣本過少，偵測率僅供參考)" % min_rel)
            logger.info("\n".join(lines))

            pa_df = per_attack_breakdown_to_dataframe(per_attack)
            pa_path = metrics_dir / f"{result.model_name}_per_attack.csv"
            pa_df.to_csv(pa_path, index=False)
            logger.info("逐攻擊類別表 -> %s", pa_path)

    if (
        result.scores_attack_fused is not None
        and result.scores_normal_fused is not None
        and result.threshold_fused is not None
    ):
        metrics_h = compute_binary_metrics(
            result.scores_normal_fused,
            result.scores_attack_fused,
            result.threshold_fused,
        )
        metrics["hybrid_fused"] = metrics_h
        metrics["hybrid_fusion_weight_unsupervised"] = result.fusion_weight
        if bool(cfg.evaluation.per_attack_breakdown):
            per_h = per_attack_breakdown(
                result.scores_attack_fused,
                result.split.labels_test_attack,
                result.threshold_fused,
                min_reliable_count=min_rel,
            )
            metrics["per_attack_hybrid_fused"] = per_h
            pa_h = per_attack_breakdown_to_dataframe(per_h)
            pa_h.to_csv(
                metrics_dir / f"{result.model_name}_per_attack_hybrid.csv",
                index=False,
            )
        logger.info(
            "[%s] hybrid AUC-ROC=%.4f AUC-PR=%.4f",
            result.model_name,
            metrics_h.get("auc_roc") or float("nan"),
            metrics_h.get("auc_pr") or float("nan"),
        )

    if bool(cfg.evaluation.save_score_arrays):
        np.savez(
            metrics_dir / f"{result.model_name}_scores.npz",
            normal=result.scores_normal_test,
            attack=result.scores_attack_test,
            attack_labels=result.split.labels_test_attack,
        )

    save_metrics_json(metrics, metrics_dir / f"{result.model_name}_metrics.json")

    plot_cap = resolve_plot_max_samples(cfg)
    labels_attack = result.split.labels_test_attack
    pn, pa, _, plot_sub = subsample_binary_scores_for_plots(
        result.scores_normal_test,
        result.scores_attack_test,
        labels_attack,
        plot_cap,
        seed=int(cfg.project.seed),
    )
    if plot_sub:
        logger.info(
            "[%s] 繪圖抽樣（指標仍用全量 test）：plot_normal=%d, plot_attack=%d, cap=%s",
            result.model_name,
            len(pn),
            len(pa),
            plot_cap,
        )
    plot_title_base = result.model_name
    if plot_sub:
        plot_title_base = f"{result.model_name} (plot n={len(pn)+len(pa):,})"

    plot_score_distribution(
        pn,
        pa,
        result.threshold,
        figures_dir / f"{result.model_name}_score_distribution.png",
        title=f"{plot_title_base} - Anomaly Score Distribution",
    )
    plot_roc_curve(
        pn,
        pa,
        figures_dir / f"{result.model_name}_roc.png",
        title=f"{plot_title_base} - ROC",
    )
    plot_pr_curve(
        pn,
        pa,
        figures_dir / f"{result.model_name}_pr.png",
        title=f"{plot_title_base} - Precision-Recall",
    )
    if result.history is not None:
        plot_training_curve(
            result.history.get("train_loss", []),
            result.history.get("val_loss", []),
            figures_dir / f"{result.model_name}_training_curve.png",
            title=f"{result.model_name} - Loss",
        )

    logger.info(
        "[%s] AUC-ROC=%.4f AUC-PR=%.4f",
        result.model_name,
        metrics.get("auc_roc") or float("nan"),
        metrics.get("auc_pr") or float("nan"),
    )
    return metrics


def summarize_models(cfg: Config, results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """彙整多模型結果為比較表，並寫入 metrics_dir/comparison.csv。"""
    rows = []
    for name, m in results.items():
        report = m.get("classification_report", {})
        attack = report.get("Attack", {})
        rows.append(
            {
                "model": name,
                "auc_roc": m.get("auc_roc"),
                "auc_pr": m.get("auc_pr"),
                "threshold": m.get("threshold"),
                "precision_attack": attack.get("precision"),
                "recall_attack": attack.get("recall"),
                "f1_attack": attack.get("f1-score"),
                "support_attack": attack.get("support"),
            }
        )
    df = pd.DataFrame(rows).sort_values(
        by="auc_roc", ascending=False, na_position="last"
    )
    out = Path(cfg.paths.metrics_dir) / "comparison.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    logger.info("Saved comparison -> %s", out)
    return df


def load_training_threshold(cfg: Config, model_name: str) -> float:
    """從訓練後寫入的 metrics JSON 讀取無監督異常分數閾值。"""
    path = Path(cfg.paths.metrics_dir) / f"{model_name}_metrics.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到 {path}，請先訓練："
            f" python -m scripts.train --config <train.yaml> --model {model_name}"
        )
    with path.open(encoding="utf-8") as f:
        metrics = json.load(f)
    return float(metrics["threshold"])


def load_hybrid_fused_threshold(cfg: Config, model_name: str) -> float | None:
    """從 metrics JSON 讀取 hybrid 融合後的閾值；未訓練 hybrid 時回傳 None。"""
    path = Path(cfg.paths.metrics_dir) / f"{model_name}_metrics.json"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as f:
        metrics = json.load(f)
    hf = metrics.get("hybrid_fused")
    if not hf or "threshold" not in hf:
        return None
    return float(hf["threshold"])


def _engineer_zeek_for_inference(cfg: Config, df: pd.DataFrame) -> pd.DataFrame:
    """與訓練 Zeek 管線一致：conn → CIC 欄位 + 可選 context 特徵。"""
    df = engineer_zeek_conn_to_cic(df)
    z = cfg.data.get("zeek", Config({}))
    if bool(z.get("context_features", True)):
        df = add_zeek_context_features(df)
    return df


def load_trained_artifacts(cfg: Config, model_name: str) -> PreprocessArtifacts:
    """載入與指定模型一併保存的前處理產物。"""
    path = Path(cfg.paths.models_dir) / f"{model_name}_preprocess.joblib"
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到 {path}，請先以 CSV 訓練模型 {model_name}。"
        )
    return PreprocessArtifacts.load(path)


def load_trained_model(
    cfg: Config,
    model_name: str,
    *,
    artifacts: PreprocessArtifacts,
) -> Any:
    """載入已訓練模型（sklearn 或 PyTorch）。"""
    model_name = model_name.lower()
    models_dir = Path(cfg.paths.models_dir)
    input_dim = len(artifacts.feature_names)

    if model_name in _SKLEARN_MODEL_FILES:
        path = models_dir / _SKLEARN_MODEL_FILES[model_name]
        if not path.is_file():
            raise FileNotFoundError(f"找不到 {path}")
        return joblib.load(path)

    if model_name == "autoencoder":
        path = models_dir / _TORCH_MODEL_FILES[model_name]
        if not path.is_file():
            raise FileNotFoundError(f"找不到 {path}")
        m_cfg = cfg.autoencoder
        model = AnomalyAutoencoder(
            input_dim=input_dim,
            hidden_dims=list(m_cfg.hidden_dims),
            bottleneck_dim=int(m_cfg.bottleneck_dim),
            dropout=float(m_cfg.dropout),
            activation=str(m_cfg.activation),
        )
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model

    if model_name == "transformer_ae":
        path = models_dir / _TORCH_MODEL_FILES[model_name]
        if not path.is_file():
            raise FileNotFoundError(f"找不到 {path}")
        m_cfg = cfg.transformer_ae
        model = TransformerAutoencoder(
            input_dim=input_dim,
            d_model=int(m_cfg.d_model),
            nhead=int(m_cfg.nhead),
            num_layers=int(m_cfg.num_layers),
            dim_feedforward=int(m_cfg.dim_feedforward),
            dropout=float(m_cfg.dropout),
        )
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model

    raise ValueError(f"未知模型：{model_name}")


def score_feature_matrix(
    cfg: Config,
    model_name: str,
    model: Any,
    X: np.ndarray,
) -> np.ndarray:
    """對已縮放的特徵矩陣計算異常分數（越大越異常）。"""
    if len(X) == 0:
        return np.empty((0,), dtype=np.float64)
    model_name = model_name.lower()
    if model_name in _SKLEARN_MODEL_FILES:
        return sklearn_anomaly_scores(model, X)
    device = resolve_device(str(cfg.project.device))
    return autoencoder_scores(model, X, device=device)


def resolve_zeek_threshold(
    scores: np.ndarray,
    work: pd.DataFrame,
    train_threshold: float,
    *,
    threshold_mode: str,
    benign_value: str,
    percentile: float,
    min_benign_samples: int = 100,
) -> tuple[float, str]:
    """決定 Zeek 推論門檻。

    ``labeled_benign``：以已對齊樣本中 CIC 標為 BENIGN 者之分數取 percentile（建議）。
    Zeek 衍生特徵與 CIC 訓練分布差異大時，訓練門檻常導致全判攻擊。
    """
    if threshold_mode == "train":
        return train_threshold, "train"

    if "Label" not in work.columns:
        logger.warning(
            "threshold_mode=labeled_benign 但無 Label，改用訓練門檻 %.6f",
            train_threshold,
        )
        return train_threshold, "train_fallback"

    lab = work["Label"].astype(str).str.strip()
    benign_mask = (lab == benign_value) & (lab != "UNLABELED")
    n_benign = int(benign_mask.sum())
    if n_benign < min_benign_samples:
        logger.warning(
            "BENIGN 已對齊樣本僅 %d（<%d），改用訓練門檻 %.6f",
            n_benign,
            min_benign_samples,
            train_threshold,
        )
        return train_threshold, "train_fallback"

    ref_scores = scores[benign_mask.to_numpy()]
    zeek_th = float(np.percentile(ref_scores, percentile))
    return zeek_th, "labeled_benign"


def predict_zeek_by_capture(
    train_cfg: Config,
    model_name: str,
    *,
    zeek_dir: str | Path,
    log_name: str = "conn.log",
    labeled_dir: str | Path | None = None,
    benign_value: str = "BENIGN",
    with_ground_truth: bool = True,
    per_label_metrics: bool = True,
    threshold_mode: str = "labeled_benign",
) -> pd.DataFrame:
    """以 CSV 訓練的模型對各 Zeek 擷取日 conn.log 推論，彙總預測攻擊數。

    建議流程：``config.yaml`` 在 CIC CSV 上訓練 → 本函式對 ``data/zeek_logs`` 評分。
    若 ``labeled_dir`` 下有 ``conn_labeled.csv`` 且 ``with_ground_truth=True``，
    會計算逐 **Label** 的正判率（accuracy）及整體二元 precision/recall/F1，
    並寫入 ``zeek_predict_<model>_per_label.csv``（見 ``per_label_metrics``）。

    ``threshold_mode``：
    - ``labeled_benign``（預設）：各擷取日以已對齊 BENIGN 分數之 percentile 重校門檻。
    - ``train``：使用 CIC 訓練保存門檻（Zeek 特徵上常過低而全判攻擊）。
    """
    model_name = model_name.lower()
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"未知模型：{model_name}")
    if threshold_mode not in ZEEK_THRESHOLD_MODES:
        raise ValueError(f"threshold_mode 須為 {sorted(ZEEK_THRESHOLD_MODES)}")

    artifacts = load_trained_artifacts(train_cfg, model_name)
    model = load_trained_model(train_cfg, model_name, artifacts=artifacts)
    train_threshold = load_training_threshold(train_cfg, model_name)
    th_pct = float(train_cfg.threshold.get("percentile", 95.0))
    logger.info(
        "[%s] 推論 Zeek | train_threshold=%.6f | threshold_mode=%s | features=%d",
        model_name,
        train_threshold,
        threshold_mode,
        len(artifacts.feature_names),
    )

    zeek_dir = Path(zeek_dir)
    labeled_root = Path(labeled_dir) if labeled_dir else None
    rows: list[dict[str, Any]] = []
    per_label_rows: list[dict[str, Any]] = []

    for sub in sorted(zeek_dir.iterdir()):
        if not sub.is_dir():
            continue
        log_path = sub / log_name
        if not log_path.is_file():
            continue
        capture = sub.name
        logger.info("推論 %s / %s", capture, log_name)
        df = read_zeek_log(log_path)
        total = len(df)

        if with_ground_truth and labeled_root is not None:
            labeled_path = labeled_root / capture / "conn_labeled.csv"
            if labeled_path.is_file():
                gt = pd.read_csv(labeled_path, usecols=["Label"], low_memory=False)
                gt["Label"] = gt["Label"].astype(str).str.strip()
                if len(gt) == len(df):
                    df["Label"] = gt["Label"].values
                else:
                    logger.warning(
                        "%s 列數與 conn.log 不一致（%d vs %d），略過 ground truth",
                        capture,
                        len(gt),
                        len(df),
                    )

        df = _engineer_zeek_for_inference(train_cfg, df)
        X, work = transform_feature_matrix(df, artifacts, drop_na=True)
        scores = score_feature_matrix(train_cfg, model_name, model, X)

        threshold, th_source = resolve_zeek_threshold(
            scores,
            work,
            train_threshold,
            threshold_mode=threshold_mode,
            benign_value=benign_value,
            percentile=th_pct,
        )
        if th_source == "train" and len(scores) and float((scores > train_threshold).mean()) > 0.95:
            logger.warning(
                "[%s] 使用訓練門檻時 %.1f%% 流量分數超過閾值（Zeek 特徵 MSE 通常遠高於 CIC）；"
                "建議 --threshold-mode labeled_benign",
                capture,
                100.0 * (scores > train_threshold).mean(),
            )
        logger.info(
            "[%s] 門檻=%.6f（%s）| 分數 p50=%.4f p95=%.4f",
            capture,
            threshold,
            th_source,
            float(np.percentile(scores, 50)) if len(scores) else 0.0,
            float(np.percentile(scores, 95)) if len(scores) else 0.0,
        )

        preds = (scores > threshold).astype(int)

        row: dict[str, Any] = {
            "capture": capture,
            "total_conn_rows": total,
            "scored_flows": int(len(X)),
            "predicted_attack": int(preds.sum()),
            "predicted_attack_rate": float(preds.mean()) if len(preds) else 0.0,
            "threshold": threshold,
            "train_threshold": train_threshold,
            "threshold_source": th_source,
            "score_p50": float(np.percentile(scores, 50)) if len(scores) else np.nan,
            "score_p95": float(np.percentile(scores, 95)) if len(scores) else np.nan,
            "model": model_name,
        }

        if "Label" in work.columns:
            lab = work["Label"].astype(str).str.strip()
            labeled = lab != "UNLABELED"
            row["cic_labeled_flows"] = int(labeled.sum())
            row["cic_labeled_attack"] = int(
                ((lab != benign_value) & labeled).sum()
            )
            row["cic_labeled_attack_rate"] = (
                float(row["cic_labeled_attack"] / row["cic_labeled_flows"])
                if row["cic_labeled_flows"]
                else 0.0
            )

            if (
                per_label_metrics
                and with_ground_truth
                and labeled.any()
            ):
                vm = labeled.to_numpy()
                pl_df, overall = per_label_anomaly_accuracy(
                    lab.to_numpy()[vm],
                    preds[vm],
                    benign_value=benign_value,
                )
                for _, pr in pl_df.iterrows():
                    per_label_rows.append(
                        {
                            "capture": capture,
                            "label": str(pr["label"]),
                            "n": int(pr["n"]),
                            "correct": int(pr["correct"]),
                            "accuracy": float(pr["accuracy"]),
                        }
                    )
                row["n_labeled_eval"] = int(vm.sum())
                row["binary_accuracy"] = overall.get("binary_accuracy", np.nan)
                row["precision"] = overall.get("precision", np.nan)
                row["recall"] = overall.get("recall", np.nan)
                row["f1"] = overall.get("f1", np.nan)

        rows.append(row)

    if not rows:
        raise FileNotFoundError(f"在 {zeek_dir} 下找不到任何 */{log_name}")

    summary = pd.DataFrame(rows)
    out = Path(train_cfg.paths.metrics_dir) / f"zeek_predict_{model_name}_by_capture.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    logger.info("各擷取日預測攻擊數已寫入 %s", out)

    if per_label_rows:
        pl_out = (
            Path(train_cfg.paths.metrics_dir) / f"zeek_predict_{model_name}_per_label.csv"
        )
        pd.DataFrame(per_label_rows).to_csv(pl_out, index=False)
        logger.info("逐 Label 準確率已寫入 %s", pl_out)

    return summary


def _emit_holdout_figures_and_logs(
    cfg: Config,
    model_name: str,
    tag: str,
    *,
    normal_scores: np.ndarray,
    attack_scores: np.ndarray,
    threshold: float,
    metrics_block: dict[str, Any] | None,
    attack_labels: np.ndarray | None = None,
    file_suffix: str = "",
    log_label: str = "holdout",
    plot_max_samples: int | None = None,
) -> None:
    """與 ``evaluate_result`` 相同：AUC log、ROC/PR/分數分布圖、可選 per-attack 與分數 npz。"""
    if not metrics_block:
        return

    plot_cap = resolve_plot_max_samples(cfg, plot_max_samples)
    n_plot_n, n_plot_a, labels_plot, subsampled = subsample_binary_scores_for_plots(
        normal_scores,
        attack_scores,
        attack_labels,
        plot_cap,
        seed=int(cfg.project.seed),
    )
    if subsampled:
        logger.info(
            "[%s] 繪圖抽樣（指標仍用全量 n_normal=%d, n_attack=%d）："
            " plot_normal=%d, plot_attack=%d, cap=%d",
            model_name,
            len(normal_scores),
            len(attack_scores),
            len(n_plot_n),
            len(n_plot_a),
            plot_cap,
        )

    stem = f"zeek_holdout_{model_name}_{tag}{file_suffix}"
    figures_dir = Path(cfg.paths.figures_dir)
    metrics_dir = Path(cfg.paths.metrics_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    title_tag = f"{model_name}{file_suffix.replace('_', ' ')} — holdout ({tag})"

    logger.info(
        "[%s] %s AUC-ROC=%.4f AUC-PR=%.4f",
        model_name,
        log_label,
        metrics_block.get("auc_roc") or float("nan"),
        metrics_block.get("auc_pr") or float("nan"),
    )

    plot_title = title_tag
    if subsampled:
        plot_title = f"{title_tag} (plot n={len(n_plot_n)+len(n_plot_a):,})"

    plot_score_distribution(
        n_plot_n,
        n_plot_a,
        threshold,
        figures_dir / f"{stem}_score_distribution.png",
        title=f"{plot_title} — Score Distribution",
    )
    plot_roc_curve(
        n_plot_n,
        n_plot_a,
        figures_dir / f"{stem}_roc.png",
        title=f"{plot_title} — ROC",
    )
    plot_pr_curve(
        n_plot_n,
        n_plot_a,
        figures_dir / f"{stem}_pr.png",
        title=f"{plot_title} — Precision-Recall",
    )

    min_rel = int(cfg.evaluation.get("min_reliable_attack_count", 30))
    if (
        bool(cfg.evaluation.per_attack_breakdown)
        and attack_labels is not None
        and len(attack_scores) > 0
    ):
        per_attack = per_attack_breakdown(
            attack_scores,
            attack_labels,
            threshold,
            min_reliable_count=min_rel,
        )
        if per_attack:
            pa_df = per_attack_breakdown_to_dataframe(per_attack)
            pa_path = metrics_dir / f"{stem}_per_attack.csv"
            pa_df.to_csv(pa_path, index=False)
            logger.info("Holdout 逐攻擊類別表 -> %s", pa_path)

    if bool(cfg.evaluation.get("save_score_arrays", True)):
        np.savez(
            metrics_dir / f"{stem}_scores.npz",
            normal=normal_scores,
            attack=attack_scores,
            attack_labels=attack_labels if attack_labels is not None else np.array([]),
        )


def evaluate_zeek_holdout(
    train_cfg: Config,
    model_name: str,
    *,
    zeek_dir: str | Path,
    labeled_dir: str | Path,
    use_hybrid: bool = True,
    threshold_mode: str = "labeled_benign",
    benign_value: str | None = None,
    plot_max_samples: int | None = None,
) -> dict[str, Any]:
    """以已訓練模型（含可選 hybrid）對另一批 Zeek 標註資料評估二元指標。

    典型用途：2017（``config_zeek.yaml``）訓練 → 2018 ``conn_labeled.csv`` 驗證。
    """
    model_name = model_name.lower()
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"未知模型：{model_name}")
    if threshold_mode not in ZEEK_THRESHOLD_MODES:
        raise ValueError(f"threshold_mode 須為 {sorted(ZEEK_THRESHOLD_MODES)}")

    benign_value = benign_value or str(train_cfg.data.benign_value)
    z = train_cfg.data.get("zeek", Config({}))
    log_name = str(z.get("log_name", "conn.log"))

    df = load_zeek_conn_dataset(
        Path(zeek_dir),
        log_name=log_name,
        label_mode=str(z.get("label_mode", "cic_aligned")),
        labeled_dir=str(labeled_dir),
        benign_captures=list(z.get("benign_captures", ["Monday-WorkingHours"])),
        non_benign_as_attack=bool(z.get("non_benign_as_attack", True)),
        benign_value=benign_value,
        drop_duplicates=bool(train_cfg.data.drop_duplicates),
        drop_unlabeled=bool(z.get("drop_unlabeled", True)),
        max_rows_per_capture=int(z["max_rows_per_capture"])
        if z.get("max_rows_per_capture")
        else None,
    )
    if df.empty:
        raise ValueError(f"在 {zeek_dir} 未載入任何 Zeek 列")

    df = _engineer_zeek_for_inference(train_cfg, df)
    artifacts = load_trained_artifacts(train_cfg, model_name)
    model = load_trained_model(train_cfg, model_name, artifacts=artifacts)
    X, work = transform_feature_matrix(df, artifacts, drop_na=True)

    if "is_anomaly" not in work.columns:
        raise KeyError("評估資料需含 is_anomaly（請使用 cic_aligned 標註）")

    scores = score_feature_matrix(train_cfg, model_name, model, X)
    train_threshold = load_training_threshold(train_cfg, model_name)
    th_pct = float(train_cfg.threshold.get("percentile", 95.0))

    threshold, th_source = resolve_zeek_threshold(
        scores,
        work,
        train_threshold,
        threshold_mode=threshold_mode,
        benign_value=benign_value,
        percentile=th_pct,
    )
    y_anom = work["is_anomaly"].to_numpy(dtype=int)
    normal_scores = scores[y_anom == 0]
    attack_scores = scores[y_anom == 1]
    attack_mask = y_anom == 1
    attack_labels: np.ndarray | None = None
    if "Label" in work.columns and attack_mask.any():
        attack_labels = work["Label"].astype(str).to_numpy()[attack_mask]

    tag = Path(zeek_dir).name

    out: dict[str, Any] = {
        "model": model_name,
        "zeek_dir": str(zeek_dir),
        "labeled_dir": str(labeled_dir),
        "n_scored": int(len(scores)),
        "n_normal": int(len(normal_scores)),
        "n_attack": int(len(attack_scores)),
        "threshold_mode": threshold_mode,
        "threshold_source": th_source,
        "train_threshold": train_threshold,
        "threshold": threshold,
    }
    if len(normal_scores) and len(attack_scores):
        out["unsupervised"] = compute_binary_metrics(
            normal_scores, attack_scores, threshold
        )
        _emit_holdout_figures_and_logs(
            train_cfg,
            model_name,
            tag,
            normal_scores=normal_scores,
            attack_scores=attack_scores,
            threshold=threshold,
            metrics_block=out["unsupervised"],
            attack_labels=attack_labels,
            log_label="holdout",
            plot_max_samples=plot_max_samples,
        )
    else:
        logger.warning("正常或攻擊樣本為空，略過 AUC / 二元指標")

    preds = (scores > threshold).astype(int)
    lab: pd.Series | None = None
    labeled: pd.Series | None = None
    if "Label" in work.columns:
        lab = work["Label"].astype(str).str.strip()
        labeled = lab != "UNLABELED"
        if labeled.any():
            _, overall = per_label_anomaly_accuracy(
                lab.to_numpy()[labeled.to_numpy()],
                preds[labeled.to_numpy()],
                benign_value=benign_value,
            )
            out["per_label"] = overall

    hybrid_path = Path(train_cfg.paths.models_dir) / f"{model_name}_hybrid.joblib"
    train_hybrid_th = load_hybrid_fused_threshold(train_cfg, model_name)
    if use_hybrid and hybrid_path.is_file():
        h = train_cfg.get("hybrid", Config({}))
        fusion_weight = float(h.get("fusion_weight_unsupervised", 0.6))
        hybrid_model = load_hybrid_model(hybrid_path)
        sup = supervised_attack_probability(hybrid_model, X)
        fused = fuse_anomaly_scores(
            scores, sup, weight_unsupervised=fusion_weight
        )
        ref_th = train_hybrid_th if train_hybrid_th is not None else train_threshold
        h_threshold, h_source = resolve_zeek_threshold(
            fused,
            work,
            ref_th,
            threshold_mode=threshold_mode,
            benign_value=benign_value,
            percentile=th_pct,
        )
        fused_normal = fused[y_anom == 0]
        fused_attack = fused[y_anom == 1]
        out["hybrid_fusion_weight_unsupervised"] = fusion_weight
        out["hybrid_threshold_source"] = h_source
        out["hybrid_train_threshold"] = ref_th
        out["hybrid_threshold"] = h_threshold
        if len(fused_normal) and len(fused_attack):
            out["hybrid_fused"] = compute_binary_metrics(
                fused_normal, fused_attack, h_threshold
            )
            _emit_holdout_figures_and_logs(
                train_cfg,
                model_name,
                tag,
                normal_scores=fused_normal,
                attack_scores=fused_attack,
                threshold=h_threshold,
                metrics_block=out["hybrid_fused"],
                attack_labels=attack_labels,
                file_suffix="_hybrid",
                log_label="holdout hybrid",
                plot_max_samples=plot_max_samples,
            )
        h_preds = (fused > h_threshold).astype(int)
        if lab is not None and labeled is not None and labeled.any():
            _, h_overall = per_label_anomaly_accuracy(
                lab.to_numpy()[labeled.to_numpy()],
                h_preds[labeled.to_numpy()],
                benign_value=benign_value,
            )
            out["hybrid_per_label"] = h_overall
    elif use_hybrid:
        logger.warning("找不到 %s，僅輸出無監督指標", hybrid_path)

    metrics_path = (
        Path(train_cfg.paths.metrics_dir) / f"zeek_holdout_{model_name}_{tag}.json"
    )
    save_metrics_json(out, metrics_path)
    logger.info("Holdout 評估已寫入 %s", metrics_path)
    return out
