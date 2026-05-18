#!/usr/bin/env bash
# =====================================================
# CIC-IDS-2017 MachineLearningCSV 下載輔助腳本
#
# 背景：UNB 官方 mirror（205.174.165.80 / cicresearch.ca）已關閉
# 直接下載，所有 GET 都會被 302 重定向到 datasets/index.html
# （回給 108,784 bytes 的 HTML，不是真正 ~224 MB 的 ZIP）。
#
# 本腳本透過 Kaggle CLI 取得授權鏡像副本。
#
# 前置：
#   pip install kaggle
#   mkdir -p ~/.kaggle
#   # 從 https://www.kaggle.com/settings 下載 kaggle.json 放入
#   chmod 600 ~/.kaggle/kaggle.json
#
# 用法：
#   bash scripts/download_dataset.sh [target_dir]
# =====================================================
set -euo pipefail

TARGET_DIR="${1:-data/raw}"
KAGGLE_SLUG="cicdataset/cicids2017"
WORK_DIR="$(mktemp -d)"

trap 'rm -rf "$WORK_DIR"' EXIT

if ! command -v kaggle >/dev/null 2>&1; then
    echo "[ERROR] 找不到 kaggle CLI，請先： pip install kaggle" >&2
    exit 1
fi

if [ ! -f "${HOME}/.kaggle/kaggle.json" ]; then
    echo "[ERROR] 找不到 ~/.kaggle/kaggle.json" >&2
    echo "        前往 https://www.kaggle.com/settings 建立 API token" >&2
    exit 1
fi

mkdir -p "$TARGET_DIR"

echo "[INFO] 從 Kaggle 下載 $KAGGLE_SLUG 到 $WORK_DIR ..."
kaggle datasets download -d "$KAGGLE_SLUG" -p "$WORK_DIR" --unzip

# Kaggle 包通常含 MachineLearningCVE/ 資料夾，或直接散落 CSV
shopt -s nullglob
mapfile -t CSVS < <(find "$WORK_DIR" -type f -iname "*.csv")

if [ "${#CSVS[@]}" -eq 0 ]; then
    echo "[ERROR] 下載完成但找不到 CSV 檔案，請手動檢查 $WORK_DIR" >&2
    exit 1
fi

echo "[INFO] 找到 ${#CSVS[@]} 個 CSV，搬移到 $TARGET_DIR"
for csv in "${CSVS[@]}"; do
    mv -v "$csv" "$TARGET_DIR/"
done

echo "[INFO] 完成。$TARGET_DIR 內容："
ls -lh "$TARGET_DIR"/*.csv

cat <<MSG

[NEXT STEP] 跑完整 pipeline：
    python -m scripts.evaluate --config config/config.yaml

MSG
