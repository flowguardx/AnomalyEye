# AnomalyEye

基於 **CIC-IDS-2017** 與 **Zeek** 的網路流量異常偵測 Pipeline。
以 Autoencoder 為主模型，搭配 Isolation Forest / One-Class SVM 作為 Baseline，
建立可重現、可擴充的端對端實驗框架。

> 核心定位：本研究以 CIC-IDS-2017 的正常流量訓練 Autoencoder，建立網路行為基線，
> 並透過重建誤差偵測 DoS、Botnet、Port Scan 等多類攻擊。相較於規則式 IDS（如 Snort），
> 本方法無需預先定義攻擊特徵，可偵測零日（zero-day）攻擊型態。

---

## 📦 資料集

[CIC-IDS-2017](https://www.unb.ca/cic/datasets/ids-2017.html) 涵蓋一週的正常與攻擊流量：

| 日期 | 攻擊類型 |
|------|----------|
| Monday | 無攻擊（純正常流量，建立基線） |
| Tuesday | Brute Force（FTP / SSH） |
| Wednesday | DoS / Heartbleed |
| Thursday | Web Attack / Infiltration |
| Friday | Botnet / DDoS / Port Scan |

兩種資料來源都支援：

1. **官方 `MachineLearningCSV`**（快速、欄位完整，建議優先採用）
2. **原始 PCAP + Zeek 重新萃取**（用於展示 Zeek 的特徵貢獻）

---

## 🏗️ Pipeline 架構

```
CIC-IDS-2017 PCAP ──► Zeek 萃取 (conn/ssl/http/dns.log)
                              │
CIC-IDS-2017 CSV ─────────────┤
                              ▼
                    特徵工程 / 對齊標籤
                              │
                              ▼
                  資料前處理（標準化、去 inf / NaN）
                              │
                ┌─────────────┴─────────────┐
                ▼                           ▼
       Autoencoder（主模型）          Baseline 模型
       Transformer-AE                 Isolation Forest
                                      One-Class SVM
                └─────────────┬─────────────┘
                              ▼
                    評估（AUC-ROC / F1 / PR）
                    視覺化（重建誤差分布）
```

---

## 📁 專案結構

```
AnomalyEye/
├── config/
│   └── config.yaml              # 全域設定（路徑、特徵、超參數）
├── data/
│   ├── raw/                     # 原始 PCAP / 官方 CSV
│   ├── zeek_logs/               # Zeek 輸出
│   └── processed/               # 前處理後的特徵
├── results/
│   ├── figures/                 # 視覺化輸出
│   ├── metrics/                 # 評估指標 (json)
│   └── models/                  # 訓練好的模型
├── scripts/
│   ├── run_zeek.ps1 / run_zeek.sh
│   ├── train.py
│   └── evaluate.py
├── src/
│   ├── data/                    # 資料載入 / Zeek 解析
│   ├── features/                # 特徵工程 / 前處理
│   ├── models/                  # Autoencoder / Baselines
│   ├── evaluation/              # 指標計算 / 視覺化
│   └── utils/                   # logger / seed / config
└── requirements.txt
```

---

## 🚀 快速開始

### 1. 環境安裝

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> Zeek 須另外安裝：請參考 [Zeek Docs](https://docs.zeek.org/en/master/install.html)。

### 2. 準備資料

將 CIC-IDS-2017 的 CSV 或 PCAP 放入 `data/raw/`：

```
data/raw/
├── Monday-WorkingHours.pcap_ISCX.csv
├── Tuesday-WorkingHours.pcap_ISCX.csv
├── Wednesday-workingHours.pcap_ISCX.csv
├── Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
├── Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
├── Friday-WorkingHours-Morning.pcap_ISCX.csv
├── Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
└── Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

> ⚠️ **下載踩坑提醒**：UNB 官方鏡像 `http://205.174.165.80/...` 與
> `cicresearch.ca` 目前都已被 302 重定向到 HTML 頁面（回 108 KB 的網頁，
> 不是真正 ~224 MB 的 ZIP）。請改用 Kaggle 鏡像：
>
> ```bash
> pip install kaggle
> # 至 https://www.kaggle.com/settings 取得 kaggle.json 並放入 ~/.kaggle/
> bash scripts/download_dataset.sh data/raw
> ```
>
> 或到 [UNB 官網](https://www.unb.ca/cic/datasets/ids-2017.html)
> 底部填表單，UNB 會 e-mail 給你帶 token 的下載連結。

### 3.（選用）以 Zeek 處理 PCAP

```powershell
# Windows PowerShell（需已安裝 Zeek 且在 PATH，或設定 ZEEK_HOME）
./scripts/run_zeek.ps1 -InputDir data/raw -OutputDir data/zeek_logs
# Zeek 不在 PATH 時，指定 zeek.exe 完整路徑：
# ./scripts/run_zeek.ps1 -ZeekExe "C:\Program Files\Zeek\bin\zeek.exe"
```

若 Windows 上未安裝 Zeek，可改在 **WSL** 執行 `bash scripts/run_zeek.sh ...`，或參考 [Zeek 安裝文件](https://docs.zeek.org/en/master/install.html)。

```bash
# Linux / macOS
bash scripts/run_zeek.sh data/raw data/zeek_logs
```

### 4. 使用 Zeek log 訓練（`data/zeek_logs`）

先確保已用 Zeek 產出各天的 `conn.log`（見上方 **§3**），目錄類似：

```
data/zeek_logs/
├── Monday-WorkingHours/conn.log
├── Tuesday-WorkingHours/conn.log
└── ...
```

**步驟 A：用 CIC CSV 為 Zeek flow 貼上逐筆 Label（推薦）**

以 Destination Port、Flow Duration、封包數、位元組數等複合鍵對齊（CIC 無 IP/時間戳，無法 100% 一對一）：

```bash
python -m scripts.label_zeek_from_cic
# 輸出：data/processed/zeek_labeled/<擷取目錄>/conn_labeled.csv
```

訓練前會自動執行 **Zeek→CIC 特徵工程**（`src/features/zeek_features.py`），從 `conn.log` 衍生與 `config.yaml` **同名的 76 個欄位**（bytes、pkts、速率、IAT 代理、從 `history` 解析 TCP 旗標等），再與 CSV 路線使用相同前處理與模型。

**步驟 B：用對齊後的標籤訓練**

`config/config_zeek.yaml` 已設 `label_mode: cic_aligned`，會讀取 `conn_labeled.csv`：

```bash
python -m scripts.train --config config/config_zeek.yaml --model autoencoder
python -m scripts.evaluate --config config/config_zeek.yaml
```

**標籤說明**：

| 模式 | 說明 |
|------|------|
| `cic_aligned` | 與 `MachineLearningCVE/*.csv` 特徵對齊後的 `Label`（BENIGN / DDoS / …） |
| `coarse` | 僅依資料夾粗標（週一=正常），易高估攻擊日內的正常 flow |

對齊率依 PCAP 與 Zeek 萃取差異而定，未命中列為 `UNLABELED` 並預設剔除。

### 5. 推薦：CSV 訓練 → Zeek 推論（部署路線）

在 CIC CSV 上訓練 one-class 模型（標籤完整），再對 **全部** Zeek `conn.log` 評分，無需逐 flow 對齊標籤：

```bash
# 1) 於 CIC CSV 訓練（會保存 model、preprocess、threshold）
python -m scripts.train --config config/config.yaml --model autoencoder

# 2) 對各星期擷取日 conn.log 推論，輸出預測攻擊數
python -m scripts.predict_zeek --config config/config.yaml --model autoencoder
# 結果：results/metrics/zeek_predict_<model>_by_capture.csv
# 若已有 conn_labeled.csv，會一併列出 CIC 對齊攻擊數供對照（不參與推論）
```

比「在 Zeek 對齊子集上重新訓練」更適合實務：訓練資料標籤可靠、Zeek 端可掃完整流量。

### 6. 訓練 + 評估（CIC CSV）

```bash
# 訓練 Autoencoder（主模型）
python -m scripts.train --config config/config.yaml --model autoencoder

# 訓練 Baselines
python -m scripts.train --config config/config.yaml --model iforest
python -m scripts.train --config config/config.yaml --model ocsvm

# 統一評估與視覺化
python -m scripts.evaluate --config config/config.yaml
```

訓練/評估完成後，輸出會出現在：

- `results/models/`：模型權重、scaler
- `results/metrics/`：classification report、AUC、PR
- `results/figures/`：重建誤差分布、ROC、PR 曲線

---

## 📊 預期實驗結果

| 模型 | 特點 | 預期 AUC-ROC |
|------|------|--------------|
| Isolation Forest | 傳統 Baseline | ~0.85 – 0.90 |
| One-Class SVM | 傳統 Baseline | ~0.80 – 0.87 |
| MLP Autoencoder | 主模型 | ~0.92 – 0.96 |
| Transformer Autoencoder | 進階對比 | ~0.94 – 0.97 |

---

## 🧪 重要設計考量

- **One-class 學習**：Autoencoder 僅以 `BENIGN` 流量訓練，避免攻擊樣本干擾基線。
- **資料不平衡**：透過閾值（95th percentile）而非分類器決策，避免類別不平衡偏差。
- **特徵清理**：CIC-IDS-2017 欄位名稱含前導空白、有 `inf` 與 `NaN`，需特別處理。
- **可重現性**：所有 random seed 集中於 `config.yaml`，可一鍵還原實驗結果。

---

## 📜 授權

僅供研究與教學用途。CIC-IDS-2017 資料集著作權歸屬 University of New Brunswick。
