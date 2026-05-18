"""輕量級 pipeline 測試（合成資料）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cic_loader import load_cic_dataset  # noqa: E402
from src.features import build_feature_matrix, prepare_one_class_split  # noqa: E402
from src.models import (  # noqa: E402
    AnomalyAutoencoder,
    autoencoder_scores,
    choose_threshold,
    train_autoencoder,
    train_isolation_forest,
    sklearn_anomaly_scores,
)

FEATURES = [
    "Flow Duration", "Total Fwd Packets", "Flow Bytes/s", "Flow Packets/s",
    "SYN Flag Count", "RST Flag Count",
]


@pytest.fixture()
def synthetic_csv(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    n_benign, n_attack = 1500, 300
    d = len(FEATURES)
    benign = rng.normal(0, 1, size=(n_benign, d))
    attack = rng.normal(3, 1.5, size=(n_attack, d))

    df = pd.DataFrame(np.vstack([benign, attack]), columns=FEATURES)
    df["Label"] = ["BENIGN"] * n_benign + ["DDoS"] * n_attack
    df = df.sample(frac=1.0, random_state=0).reset_index(drop=True)

    path = tmp_path / "synthetic.csv"
    df.to_csv(path, index=False)
    return path


def test_load_and_split(synthetic_csv: Path) -> None:
    df = load_cic_dataset(synthetic_csv.parent, pattern=synthetic_csv.name)
    df_feat, cols = build_feature_matrix(df, FEATURES)
    split, _ = prepare_one_class_split(df_feat, cols, test_size=0.3, val_size=0.1)

    assert split.X_train.shape[1] == len(FEATURES)
    assert len(split.X_test_attack) > 0
    assert len(split.X_train) > 0


def test_autoencoder_score_separation(synthetic_csv: Path) -> None:
    df = load_cic_dataset(synthetic_csv.parent, pattern=synthetic_csv.name)
    df_feat, cols = build_feature_matrix(df, FEATURES)
    split, _ = prepare_one_class_split(df_feat, cols, test_size=0.3, val_size=0.1)

    model = AnomalyAutoencoder(input_dim=len(cols), hidden_dims=(8,), bottleneck_dim=4)
    train_autoencoder(
        model,
        split.X_train,
        split.X_val if len(split.X_val) else None,
        epochs=15,
        batch_size=64,
        learning_rate=1e-2,
    )

    s_normal = autoencoder_scores(model, split.X_test_normal)
    s_attack = autoencoder_scores(model, split.X_test_attack)
    thr = choose_threshold(s_normal, method="percentile", percentile=95.0)
    # 攻擊分數平均應高於正常分數平均
    assert float(s_attack.mean()) > float(s_normal.mean())
    assert thr > 0


def test_isolation_forest_baseline(synthetic_csv: Path) -> None:
    df = load_cic_dataset(synthetic_csv.parent, pattern=synthetic_csv.name)
    df_feat, cols = build_feature_matrix(df, FEATURES)
    split, _ = prepare_one_class_split(df_feat, cols, test_size=0.3, val_size=0.1)

    model = train_isolation_forest(split.X_train, n_estimators=50)
    s_normal = sklearn_anomaly_scores(model, split.X_test_normal)
    s_attack = sklearn_anomaly_scores(model, split.X_test_attack)
    assert float(s_attack.mean()) > float(s_normal.mean())
