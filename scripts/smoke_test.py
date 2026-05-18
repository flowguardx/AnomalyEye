"""在沒有真實 CIC-IDS-2017 資料前，先用合成資料跑通整條 pipeline。

產生一份模擬的 CIC-IDS-2017 CSV（17 個特徵 + Label），
其中 BENIGN 取自單高斯，攻擊樣本由不同分布混合而成。

用法：
    python -m scripts.smoke_test
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import (  # noqa: E402
    evaluate_result,
    summarize_models,
    train_model,
)
from src.utils import get_logger, load_config  # noqa: E402

logger = get_logger("scripts.smoke_test")

FEATURE_NAMES = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Bwd Packet Length Max",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd IAT Mean",
    "Bwd IAT Mean",
    "SYN Flag Count",
    "RST Flag Count",
    "Average Packet Size",
    "Avg Fwd Segment Size",
]


def _synthesize(n_benign: int = 8000, n_attacks_per_class: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    d = len(FEATURE_NAMES)

    benign = rng.normal(loc=0.0, scale=1.0, size=(n_benign, d))
    attack_types = {
        "DDoS": rng.normal(loc=3.0, scale=1.0, size=(n_attacks_per_class, d)),
        "PortScan": rng.normal(loc=-3.0, scale=1.2, size=(n_attacks_per_class, d)),
        "Botnet": rng.normal(loc=0.0, scale=4.0, size=(n_attacks_per_class, d)),
        "BruteForce": rng.normal(loc=2.0, scale=2.0, size=(n_attacks_per_class, d)),
    }

    rows = []
    labels = []
    for r in benign:
        rows.append(r)
        labels.append("BENIGN")
    for name, arr in attack_types.items():
        for r in arr:
            rows.append(r)
            labels.append(name)

    df = pd.DataFrame(rows, columns=FEATURE_NAMES)
    df["Label"] = labels
    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)


def main() -> int:
    cfg = load_config("config/config.yaml")
    raw_dir = Path(cfg.paths.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    synth_path = raw_dir / "synthetic_smoke.csv"
    df = _synthesize()
    df.to_csv(synth_path, index=False)
    logger.info("Wrote synthetic dataset -> %s (n=%d)", synth_path, len(df))

    # 暫時把資料模式設成只讀 synthetic_smoke.csv
    cfg.data.csv_pattern = "synthetic_smoke.csv"
    # baseline OC-SVM 用較小 subsample 來加速 smoke test
    cfg.baselines.one_class_svm.max_train_samples = 2000

    models = ["iforest", "ocsvm", "autoencoder"]
    all_metrics = {}
    for name in models:
        result = train_model(cfg, name)
        all_metrics[name] = evaluate_result(cfg, result)

    df_cmp = summarize_models(cfg, all_metrics)
    logger.info("\n%s", df_cmp.to_string(index=False))

    try:
        synth_path.unlink()
        logger.info("Removed synthetic CSV.")
    except OSError:
        pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
