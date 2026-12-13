#!/usr/bin/env bash
# Phase 0: Linux NVMe io_uring + O_DIRECT 實盤門檻驗收腳本
# 用途：在投入開發 NVMe Engram 訓練引擎前，驗證目標 NVMe 是否達到
#       4K 隨機讀 > 120K IOPS、P99 < 300us 及緩外順序寫速門檻。

set -euo pipefail

OS_NAME="$(uname -s)"
if [[ "$OS_NAME" == "Darwin" ]]; then
  echo "[BLOCKED] 偵測到 macOS：macOS 不支援 Linux io_uring，且不建議對 Mac 焊死內建 SSD 做高強度裸盤壓測。"
  echo "建議：Apple Silicon 請直接走原生 MLX 純統一記憶體路線（見 tracks/01-from-scratch/docs/validation-sop.md 分支 A）。"
  exit 1
fi

if ! command -v fio >/dev/null 2>&1; then
  echo "[ERROR] 找不到 fio，請先安裝：sudo apt-get install -y fio"
  exit 1
fi

TARGET_FILE="${1:-./engram_phase0_test.bin}"
TEST_SIZE="${2:-80G}"
RUNTIME_SEC="${3:-600}"

echo "================================================================="
echo "Phase 0 NVMe 驗收壓測"
echo "目標檔案 : $TARGET_FILE ($TEST_SIZE)"
echo "隨機讀時長: ${RUNTIME_SEC}s"
echo "驗收門檻 : 4K 隨機讀 > 120K IOPS, P99 延遲 < 300us"
echo "================================================================="

echo "[1/3] 執行 4KiB 隨機讀壓測 (io_uring + O_DIRECT, QD=64)..."
fio \
  --name=engram_randread_4k \
  --filename="$TARGET_FILE" \
  --size="$TEST_SIZE" \
  --ioengine=io_uring \
  --direct=1 \
  --bs=4k \
  --rw=randread \
  --iodepth=64 \
  --numjobs=1 \
  --time_based \
  --runtime="$RUNTIME_SEC" \
  --lat_percentiles=1 \
  --group_reporting

echo ""
echo "[2/3] 執行 8 GB 順序寫入壓測（驗證 Append-only WAL/SSTable Flush 緩外寫速）..."
fio \
  --name=engram_seqwrite_flush \
  --filename="${TARGET_FILE}.flush" \
  --size=8G \
  --ioengine=io_uring \
  --direct=1 \
  --bs=1m \
  --rw=write \
  --iodepth=16 \
  --numjobs=1 \
  --group_reporting

echo ""
echo "[3/3] 執行 4KiB 隨機寫入壓測（60s，驗證若採原地覆寫寫回時的真實隨機寫 IOPS 與延遲）..."
fio \
  --name=engram_randwrite_4k \
  --filename="${TARGET_FILE}.flush" \
  --size=8G \
  --ioengine=io_uring \
  --direct=1 \
  --bs=4k \
  --rw=randwrite \
  --iodepth=32 \
  --numjobs=1 \
  --time_based \
  --runtime=60 \
  --lat_percentiles=1 \
  --group_reporting

rm -f "${TARGET_FILE}.flush"
echo "完成！請記得手動清理測試檔：$TARGET_FILE（若不再使用），並將結果紀錄至 experiments/。"
