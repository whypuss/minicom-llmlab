#!/usr/bin/env bash
# 將 Hugging Face / MLX / uv 快取安全導向外接硬碟
# 用法：source tracks/02-base-model-posttrain/scripts/setup_external_cache.sh /Volumes/YourExternalDrive
#
# 適用場景：內建 SSD 剩餘空間 < 15-20 GB（例如 256 GB MacBook Air），
#          防止下載模型權重與資料集塞爆系統碟並引發 macOS Swap 異常。

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "[提示] 請使用 source 執行，讓環境變數在目前終端機生效："
  echo "  source $0 /Volumes/YourExternalDrive"
  exit 1
fi

EXT_ROOT="${1:-}"
if [[ -z "$EXT_ROOT" || ! -d "$EXT_ROOT" ]]; then
  echo "[ERROR] 找不到指定的外接磁碟掛載路徑：'${EXT_ROOT}'"
  echo "目前 /Volumes 下已掛載的磁碟："
  ls -la /Volumes
  return 1
fi

CACHE_BASE="${EXT_ROOT%/}/minicom-llmlab-cache"
mkdir -p \
  "$CACHE_BASE/huggingface" \
  "$CACHE_BASE/mlx" \
  "$CACHE_BASE/uv" \
  "$CACHE_BASE/datasets" \
  "$CACHE_BASE/outputs"

export HF_HOME="$CACHE_BASE/huggingface"
export HUGGINGFACE_HUB_CACHE="$CACHE_BASE/huggingface/hub"
export HF_DATASETS_CACHE="$CACHE_BASE/datasets"
export MLX_CACHE_DIR="$CACHE_BASE/mlx"
export UV_CACHE_DIR="$CACHE_BASE/uv"
export LOW_SPEC_OUTPUT_DIR="$CACHE_BASE/outputs"

echo "[OK] 快取與輸出目錄已導向外接磁碟：$CACHE_BASE"
echo "  HF_HOME             = $HF_HOME"
echo "  HF_DATASETS_CACHE   = $HF_DATASETS_CACHE"
echo "  MLX_CACHE_DIR       = $MLX_CACHE_DIR"
echo "  UV_CACHE_DIR        = $UV_CACHE_DIR"
echo "  LOW_SPEC_OUTPUT_DIR = $LOW_SPEC_OUTPUT_DIR"
df -h "$EXT_ROOT" | tail -n 1
