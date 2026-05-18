# AnomalyEye

> 基於 CIC-IDS-2017 訓練、Zeek 特徵萃取與跨年度（2018）驗證的網路流量異常偵測系統。  
> 主模型：MLP Autoencoder；Baseline：Isolation Forest、One-Class SVM；進階：Transformer Autoencoder。  
> 支援 **Hybrid**（無監督異常分數 + 監督式 Random Forest 融合）。

[TOC]

---

## Environment

### Package

| 項目 | 版本 / 說明 |
|------|-------------|
| Python | **3.10+**（建議 3.10 或 3.11） |
| numpy | ≥ 1.24 |
| pandas | ≥ 2.0 |
| scikit-learn | ≥ 1.3 |
| torch | ≥ 2.1（`requirements.txt` 預設 CUDA 12.4 wheel，可改 CPU） |
| joblib | 模型與 scaler 序列化 |
| pyyaml | 讀取 `config/*.yaml` |
| imbalanced-learn | Hybrid 的 SMOTE（選用） |
| matplotlib / seaborn | 評估圖表 |

完整清單見專案根目錄 `requirements.txt`。

### Conda / venv

```bash
# 建議：專案根目錄
cd AnomalyEye

conda create --name anomalyeye python=3.10 -y
conda activate anomalyeye

pip install -r requirements.txt
```

> **📸 截圖提示（環境）**  
> 請截圖：`python --version`、`pip list | grep -E "torch|sklearn|pandas"` 的終端輸出，放在本節下方。

### 額外工具（Zeek 路線）

| 工具 | 用途 |
|------|------|
| [Zeek](https://docs.zeek.org/en/master/install.html) | PCAP → `conn.log` |
| tcpdump | 截斷 PCAP 修復（`run_zeek.sh` 內建） |
| WSL（Windows 可選） | 跑 `bash scripts/run_zeek.sh` |

```bash
# WSL 範例
sudo apt install -y zeek tcpdump
```

> **📸 截圖提示**  
> 請截圖：`zeek -v` 或 `zeek --version` 成功顯示版本。

---

## Related file

### 資料集下載

| 資料集 | 說明 | 連結 |
|--------|------|------|
| CIC-IDS-2017 | 訓練用（CSV / PCAP） | https://www.unb.ca/cic/datasets/ids-2017.html |
| CIC-IDS-2018 | 跨域驗證（Tuesday PCAP + CSV） | https://www.unb.ca/cic/datasets/ids-2018.html |

專案內建 Kaggle 下載腳本（2017）：

```bash
pip install kaggle
# 將 kaggle.json 放到 ~/.kaggle/
bash scripts/download_dataset.sh data/raw
```

### 目錄結構（整理後）

```
AnomalyEye/
├── config/
│   ├── config.yaml          # CIC CSV 訓練（2017）
│   └── config_zeek.yaml     # Zeek log 訓練（選用）
├── data/
│   ├── raw/                 # 官方 CSV、2018 PCAP
│   ├── zeek_logs/           # Zeek 輸出 conn.log
│   └── processed/zeek_labeled/  # conn_labeled.csv
├── zeek/site/local.zeek     # Zeek 政策檔
├── scripts/                 # 可執行腳本（見下文）
├── src/                     # 核心程式
└── results/
    ├── models/              # *.pth / *.joblib
    ├── metrics/             # JSON / CSV 指標
    └── figures/             # ROC、PR、重建誤差圖
```

### 主要程式對照

| 檔案 | 功能 |
|------|------|
| `src/pipeline.py` | 訓練、評估、Zeek 推論、跨域 holdout |
| `src/features/zeek_features.py` | Zeek conn → CIC 同名 76 維特徵 |
| `src/data/cic_zeek_align.py` | Zeek flow 與 CIC CSV 標籤對齊 |
| `src/models/hybrid_detector.py` | 監督式 Hybrid + 分數融合 |
| `scripts/train.py` | 單模型訓練 |
| `scripts/evaluate.py` | 2017 域內評估（四模型） |
| `scripts/run_zeek.sh` | 批次跑 Zeek |
| `scripts/label_zeek_from_cic.py` | 產生 `conn_labeled.csv` |
| `scripts/evaluate_zeek_transfer_all.py` | **2017→2018 四模型 × Hybrid 對照** |

> **📸 截圖提示**  
> 請截圖：VS Code / 檔案總管中的專案目錄樹（展開 `data/`、`scripts/`、`results/`）。

---

## Preprocessing

本專案 Preprocessing 分三階段：**PCAP→Zeek**、**Zeek↔CIC 標籤對齊**、**特徵工程（程式內自動）**。

### 1）PCAP → Zeek conn.log

`scripts/run_zeek.sh`（WSL / Linux）：

```bash
bash scripts/run_zeek.sh \
    "data/raw/cse-cic-ids2018/UCAP" \
    "data/zeek_logs/cse-cic-ids2018/Tuesday-20-02-2018"
```

- 每個 `.pcap` 對應一個子目錄，內含 `conn.log` 等。
- 截斷 PCAP 會自動以 `tcpdump` 修復後重試（`ZEEK_PCAP_REPAIR=auto`）。

Windows 可改用：

```powershell
.\scripts\run_zeek.ps1 -InputDir data\raw\... -OutputDir data\zeek_logs\...
```

> **📸 截圖提示**  
> 1. 終端執行 `run_zeek.sh` 出現 `[OK] conn.log (xxxx lines)`。  
> 2. 檔案總管：`data/zeek_logs/.../UCAP172.31.69.25/conn.log` 存在。

image.png

### 2）Zeek 與 CIC CSV 標籤對齊

`scripts/label_zeek_from_cic.py`（2018 範例）：

```bash
python -m scripts.label_zeek_from_cic --layout 2018 \
  --zeek-dir data/zeek_logs/cse-cic-ids2018/Tuesday-20-02-2018 \
  --cic-dir data/raw/cse-cic-ids2018/Thuesday-20-02-2018_parts \
  --output-dir data/processed/zeek_labeled/cse-cic-ids2018/Tuesday-20-02-2018 \
  --match-mode flow_id_only
```

輸出：各擷取目錄下的 `conn_labeled.csv`（含 `Label` 欄：BENIGN / 攻擊類別）。

核心對齊邏輯位於 `src/data/cic_zeek_align.py`（2018 以 Flow ID 為主）。

```python
# 概念示意（實際見 src/data/cic_zeek_align.py）
def label_zeek_capture(capture, zeek_dir, cic_dir, output_dir, match_mode="flow_id_only"):
    """讀 conn.log + CIC CSV，寫出 conn_labeled.csv"""
    ...
```

> **📸 截圖提示**  
> 1. 用 Excel / VS Code 開啟 `conn_labeled.csv` 前幾列，可見 `Label` 欄（遮罩敏感欄位亦可）。  
> 2. 終端顯示 `alignment_summary.csv` 或「完成」訊息。

### 3）特徵工程（訓練 / 推論時自動）

Zeek 路線會呼叫 `src/features/zeek_features.py`，將 `conn.log` 轉成與 CIC **相同欄位名** 的 flow 特徵，再進行標準化（`log_robust` scaler 等）。

```python
# src/pipeline.py（節錄）
def _engineer_zeek_for_inference(cfg, df):
    df = engineer_zeek_conn_to_cic(df)
    if bool(cfg.data.zeek.get("context_features", True)):
        df = add_zeek_context_features(df)
    return df
```

2017 **CSV 路線**則直接讀 `data/raw/**/*.csv`，無需 Zeek。

> **📸 截圖提示（選用）**  
> `config/config.yaml` 中 `features.selected` 列表截圖，說明使用 76 維 CIC 特徵。

---

## Training

### 設定檔：啟用 Hybrid

編輯 `config/config.yaml`（2017 CSV 訓練必做）：

```yaml
hybrid:
  enabled: true                    # 作業需比較 Hybrid 時設為 true
  supervised_model: random_forest
  fusion_weight_unsupervised: 0.6  # 最終分數 = 0.6*無監督 + 0.4*監督
```

### 訓練腳本 `scripts/train.py`

```python
"""訓練單一模型並輸出 2017 域內評估指標。"""
from src.pipeline import train_model, evaluate_result
from src.utils import load_config

def main():
    cfg = load_config("config/config.yaml")
    result = train_model(cfg, "autoencoder")   # 或 iforest / ocsvm / transformer_ae
    metrics = evaluate_result(cfg, result)
    # 輸出：results/models/autoencoder.pth
    #       results/models/autoencoder_hybrid.joblib
    #       results/models/autoencoder_preprocess.joblib
```

### 指令：四種模型（2017）

```bash
# 在專案根目錄、已 activate 虛擬環境
for m in autoencoder transformer_ae iforest ocsvm; do
  python -m scripts.train --config config/config.yaml --model "$m"
done
```

| 模型 | 類型 | 輸出檔 |
|------|------|--------|
| `autoencoder` | MLP 無監督 | `autoencoder.pth` |
| `transformer_ae` | Transformer 無監督 | `transformer_ae.pth` |
| `iforest` | Isolation Forest | `isolation_forest.joblib` |
| `ocsvm` | One-Class SVM | `one_class_svm.joblib` |
| 各模型 + Hybrid | 監督融合 | `<model>_hybrid.joblib` |
| 前處理 | Scaler + 特徵欄 | `<model>_preprocess.joblib` |

訓練策略（論述可寫）：

- **One-class**：僅以 `BENIGN` 訓練 AE / IF / OCSVM，學習正常行為基線。
- **Hybrid**：另取部分攻擊樣本訓練 Random Forest，再與無監督分數融合。

> **📸 截圖提示**  
> 1. 任一模型的訓練 log（顯示 epoch、loss 或 `AUC-ROC`）。  
> 2. `results/models/` 資料夾，可見四組 `.pth` / `.joblib` 與 `*_hybrid.joblib`。  
> 3. `results/figures/` 中重建誤差或 ROC 曲線（任選一張）。

---

## Evaluate

### A. 2017 域內評估（訓練同分布）

`scripts/evaluate.py`：

```bash
python -m scripts.evaluate --config config/config.yaml
# 或指定模型
python -m scripts.evaluate --config config/config.yaml --models autoencoder iforest ocsvm transformer_ae
```

輸出：

- `results/metrics/<model>_metrics.json`
- `results/metrics/<model>_per_attack_hybrid.csv`（若啟用 Hybrid）
- `results/figures/<model>_*.png`

> **📸 截圖提示**  
> 1. 終端 `evaluate.py` 完成後的 AUC / F1 摘要。  
> 2. `results/figures/autoencoder_roc.png`（或 PR 曲線）。

---

### B. 2017 訓練 → 2018 Zeek 跨域驗證（作業重點）

`scripts/evaluate_zeek_transfer_all.py` 一次輸出 **4 模型 ×（無監督 + Hybrid）**。

**前置**：2018 已完成「Preprocessing」兩步（Zeek + `conn_labeled.csv`）。

```bash
python -m scripts.evaluate_zeek_transfer_all \
  --train-config config/config.yaml \
  --zeek-dir data/zeek_logs/cse-cic-ids2018/Tuesday-20-02-2018 \
  --labeled-dir data/processed/zeek_labeled/cse-cic-ids2018/Tuesday-20-02-2018
```

終端會印出寬表，例如：

```
--- binary_accuracy (unsupervised vs hybrid) ---
model           unsupervised  hybrid  Δ (hybrid − unsupervised)
autoencoder     ...
iforest         ...
ocsvm           ...
transformer_ae  ...
```

輸出檔：

| 檔案 | 說明 |
|------|------|
| `results/metrics/zeek_holdout_all_Tuesday-20-02-2018_summary_long.csv` | 長表（每列一個 model + mode） |
| `results/metrics/zeek_holdout_all_*_pivot_binary_accuracy.csv` | **acc 對照寬表** |
| `results/metrics/zeek_holdout_all_*_pivot_f1.csv` | F1 對照 |
| `results/metrics/zeek_holdout_all_*_pivot_auc_roc.csv` | AUC-ROC 對照 |

單一模型詳細對照：

```bash
python -m scripts.evaluate_zeek_transfer \
  --train-config config/config.yaml \
  --model autoencoder \
  --zeek-dir data/zeek_logs/cse-cic-ids2018/Tuesday-20-02-2018 \
  --labeled-dir data/processed/zeek_labeled/cse-cic-ids2018/Tuesday-20-02-2018
```

> **📸 截圖提示（必備）**  
> 1. `evaluate_zeek_transfer_all` 終端完整輸出（含 `binary_accuracy` 寬表）。  
> 2. 用 Excel 開啟 `pivot_binary_accuracy.csv` 的截圖。  
> 3. 若論文需要：Hybrid 優於無監督的 Δ 欄位特寫。

---

### C. 評估指標說明（報告可引用）

| 指標 | 意義 |
|------|------|
| `binary_accuracy` | 有 CIC 標籤的 flow 上，二元異常判斷正確率 |
| `precision` / `recall` / `f1` | 攻擊偵測之 P/R/F1 |
| `auc_roc` / `auc_pr` | 以異常分數排序的 ROC / PR AUC |
| `unsupervised` | 僅用 AE/IF/OCSVM 異常分數 + 閾值 |
| `hybrid` | 無監督分數與監督 P(attack) 加權融合 |

閾值模式（2018）：預設 `--threshold-mode labeled_benign`（以標註正常樣本校準門檻）。

---

## 研究發現：跨域 Domain Shift（攻擊物理特徵差異）

> **核心論點**：2017→2018 的效能落差，不僅是「不同資料集」，而是 **訓練集與測試集攻擊在流量層面屬於不同機制**——CIC-IDS-2017 以 **Slowloris / SlowHTTPTest**（低速、長連線）為主，CIC-IDS-2018 Tuesday 等日則含 **LOIC-HTTP**（高速 HTTP 洪泛）。兩者在 CICFlowMeter 特徵空間中幾乎位於對角兩端，構成 **特徵分布層級的嚴重 domain shift**。

### 兩類攻擊的流量機制對比

#### CIC-IDS-2017 訓練域：低速慢速型（Slowloris / SlowHTTPTest）

核心機制：**佔住連線不放**，刻意拉長連線生命週期、降低封包速率。

```
特徵輪廓：
- Flow Duration：極長（數十秒～數分鐘）
- Packets per Flow：極少（每條 flow 僅少量封包）
- Flow Bytes/s：極低（刻意慢送）
- TCP Flag：大量不完整 HTTP header，FIN 稀少
- IAT（封包間隔）：刻意拉長，模仿慢速用戶
```

#### CIC-IDS-2018 測試域：高速洪泛型（LOIC-HTTP）

核心機制：**大量 HTTP GET 請求洪泛**，短連線、高吞吐。

```
特徵輪廓：
- Flow Duration：極短（單條 flow 快速結束）
- Packets per Flow：多（高請求率）
- Flow Bytes/s：極高
- TCP Flag：正常 SYN/ACK/FIN，連線完整
- IAT：極短，接近連續送出
```

### 特徵向量對照（CICFlowMeter 視角）

| 特徵 | Slowloris 類（2017 訓練） | LOIC-HTTP 類（2018 測試） | 對模型的意義 |
|------|---------------------------|---------------------------|--------------|
| `Flow Duration` | 極長 | 極短 | **方向相反** |
| `Flow Bytes/s` | 極低 | 極高 | **方向相反** |
| `Tot Fwd Pkts` | 極少 | 極多 | **方向相反** |
| `Flow IAT Mean` | 極大 | 極小 | **方向相反** |
| `FIN Flag Cnt` | 幾乎沒有 | 接近正常比例 | **方向相反** |
| `PSH Flag Cnt` | 偏低 | 偏高 | **方向相反** |

**小結**：兩類攻擊在特徵空間中接近「對角線兩極」。以 Slowloris 類樣本訓練出的 **監督式** 決策邊界（「慢、長、低流量 = 攻擊」），會使 LOIC-HTTP 落在 **接近正常 benign 的區域**；這與僅觀察 acc 下降、卻未區分攻擊機制的解釋不同。

### 為何無監督（尤其 OC-SVM）在 2018 上相對較穩

與 `evaluate_zeek_transfer_all` 觀察一致，可從 **學到什麼** 來理解：

```
監督式分類器 / Hybrid（RF 部分，訓練於 2017 攻擊簽章）：
  決策邊界 ≈「慢速、長連線、低 bytes/s、少 FIN」→ 攻擊
  LOIC-HTTP：短連線、高 bytes/s、正常 flag → 易被判為正常 ❌

無監督（AE / IF / OC-SVM，僅以 BENIGN 學正常分布）：
  邊界 ≈ 正常流量在特徵空間的支援集
  LOIC-HTTP 的高速洪泛偏離正常分布 → 異常分數升高 → 較有機會被標為異常 ✅
```

| 方法 | 編碼內容 | 對「攻擊機制換血」的敏感度 |
|------|----------|----------------------------|
| Hybrid / 監督 RF | 2017 攻擊特徵簽章 | 高（易失效） |
| Autoencoder / IF | 正常重建或密度 | 中 |
| One-Class SVM | 正常邊界（支援向量） | 相對低（仍受 scaler、特徵定義影響） |

> **寫作建議**：跨域實驗應同時報告 **PR-AUC、Attack recall**，勿僅用 `binary_accuracy`；並在討論中明確區分 **dataset shift** 與 **attack-mechanism shift**。

### 論文用英文表述（可直接引用）

> *"The performance degradation of supervised classifiers on CIC-IDS-2018 can be attributed to fundamental differences in attack mechanics: CIC-IDS-2017 contains low-and-slow attacks (Slowloris, SlowHTTPTest) characterized by long flow duration and low packet rates, whereas CIC-IDS-2018 introduces volumetric flooding attacks (LOIC-HTTP) with diametrically opposite flow statistics. This constitutes a severe domain shift at the feature distribution level, not merely a dataset shift. Unsupervised models trained solely on benign traffic profiles are inherently more robust to such shifts, as they do not encode attack-specific signatures."*

### 建議補充實驗：特徵空間散點圖

從 **2017 CSV（Slowloris 等標籤）** 與 **2018 CSV（LOIC-HTTP 等標籤）** 各抽樣，繪製 `Flow Duration` vs `Flow Bytes/s`（建議 log 尺度），預期：

- Benign：中間叢集  
- 2017 攻擊：長 duration、低 bytes/s（一側）  
- 2018 攻擊：短 duration、高 bytes/s（對角側）

```python
"""scripts/plot_domain_shift_attack_mechanics.py（建議新增）— 論文 Figure 素材"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 範例：依 Label 篩選後各取最多 N 點
N = 5000
cols = ["Flow Duration", "Flow Byts/s", "Label"]  # CIC 欄位名為 Flow Byts/s

def sample(df, label, n=N):
    sub = df[df["Label"].str.contains(label, case=False, na=False)]
    return sub.sample(min(n, len(sub)), random_state=42)

# df_2017 = pd.read_csv(".../Monday-WorkingHours...csv", usecols=cols)
# df_2018 = pd.read_csv(".../Tuesday-20-02-2018...csv", usecols=cols)
# benign = pd.concat([sample(df_2017, "BENIGN"), sample(df_2018, "Benign")])
# slow = sample(df_2017, "Slowloris")  # 或 Slowhttptest
# loic = sample(df_2018, "LOIC-HTTP")

fig, ax = plt.subplots(figsize=(8, 6))
for name, frame, c, a in [
    ("Benign", benign, "tab:blue", 0.08),
    ("Slowloris / SlowHTTP (2017)", slow, "tab:orange", 0.4),
    ("LOIC-HTTP (2018)", loic, "tab:red", 0.4),
]:
    x = np.log10(frame["Flow Duration"].clip(lower=1))
    y = np.log10(frame["Flow Byts/s"].clip(lower=1))
    ax.scatter(x, y, alpha=a, s=8, label=name, c=c)

ax.set_xlabel("log10(Flow Duration)")
ax.set_ylabel("log10(Flow Bytes/s)")
ax.legend(markerscale=3)
ax.set_title("Attack-mechanism domain shift: 2017 vs 2018")
fig.savefig("results/figures/domain_shift_duration_bytes_per_s.png", dpi=150)
```

> **📸 截圖提示**  
> 將輸出圖 `results/figures/domain_shift_duration_bytes_per_s.png` 貼於本節，作為「監督式跨域失敗」的直觀證據。

### 與標籤對齊、評估設定的關係

| 議題 | 說明 |
|------|------|
| Tuesday + `flow_id_only` | 有 Flow ID，標籤較可信；**適合支撐上述 domain shift 論點** |
| Thursday + `port_ts`（TrafficForML） | 無 IP / Flow ID，(port, 分鐘) 碰撞會 **膨脹攻擊列數**；勿用對齊後攻擊筆數驗證 CSV 攻擊數 |
| Zeek 76 維特徵 | 由 conn 聚合，與 CIC PCAP 特徵同源定義，但跨 PCAP/Zeek 仍有實作差異；散點圖建議 **CSV 與 Zeek 各做一版** 互證 |

### 參考文獻（攻擊機制與資料集）

| 編號 | 內容 |
|------|------|
| [1] | R. M. Lomte, *Slowloris* 等應用層 DoS 機制（低速佔用連線） |
| [2] | CIC IDS-2017 資料集說明與 SlowHTTPTest 等標籤定義 — [UNB CIC IDS 2017](https://www.unb.ca/cic/datasets/ids-2017.html) |
| [3] | CICFlowMeter 特徵定義（Flow Duration、IAT、Flag 等）— 隨 CIC 資料集文件 |
| [4] | CIC IDS-2018 與 LOIC-HTTP 等場景 — [UNB CIC IDS 2018](https://www.unb.ca/cic/datasets/ids-2018.html) |

---

## 實驗流程總覽（建議放報告開頭）

```mermaid
flowchart LR
  A[CIC-2017 CSV] --> B[train.py 四模型+Hybrid]
  B --> C[results/models]
  D[2018 PCAP] --> E[run_zeek.sh]
  E --> F[conn.log]
  F --> G[label_zeek_from_cic]
  G --> H[conn_labeled.csv]
  C --> I[evaluate_zeek_transfer_all]
  H --> I
  I --> J[pivot_binary_accuracy.csv]
```

---

## 常見問題（FAQ）

| 問題 | 處理 |
|------|------|
| Hybrid 欄空白 | 確認 `hybrid.enabled: true` 且存在 `*_hybrid.joblib` |
| Zeek 讀 PCAP 失敗 | 安裝 `tcpdump`；截斷檔會自動 repair |
| 2018 對齊率低 | 檢查 `flow_id_only` 與 CSV 是否為同一天的 CICFlowMeter 輸出 |
| GPU OOM | `config.yaml` 調小 `batch_size` 或 `device: cpu` |

---

## 參考

- CIC-IDS-2017: https://www.unb.ca/cic/datasets/ids-2017.html  
- CIC-IDS-2018: https://www.unb.ca/cic/datasets/ids-2018.html  
- Zeek Documentation: https://docs.zeek.org/  
- 專案 README: `README.md`

---

*最後更新：含跨域 Domain Shift（Slowloris vs LOIC-HTTP）研究發現；其餘依 `scripts/` 與 `config/` 現況整理，可直接複製至 HackMD 後再貼上截圖。*
