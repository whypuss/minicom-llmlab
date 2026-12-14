#!/usr/bin/env bash
# 將 Hugging Face / uv 快取安全導向外接硬碟（同時相容 macOS 預設 zsh 與 bash）
# 用法：source tracks/02-base-model-posttrain/scripts/setup_external_cache.sh /Volumes/YourExternalDrive
#
# 適用場景：內建 SSD 剩餘空間 < 15-20 GB（例如 256 GB MacBook Air），
#          防止下載模型權重與資料集塞爆系統碟並引發 macOS Swap 異常。

_minicom_is_sourced=0
if [ -n "${ZSH_VERSION:-}" ]; then
  case "${ZSH_EVAL_CONTEXT:-}" in
    *:file|*:file:*) _minicom_is_sourced=1 ;;
  esac
elif [ -n "${BASH_VERSION:-}" ]; then
  if [ "${BASH_SOURCE[0]:-}" != "$0" ]; then
    _minicom_is_sourced=1
  fi
fi

if [ "$_minicom_is_sourced" -ne 1 ]; then
  echo "[提示] 請使用 source 執行，讓環境變數在目前終端機生效："
  echo "  source $0 /Volumes/YourExternalDrive"
  exit 1
fi
unset _minicom_is_sourced

EXT_ROOT="${1:-}"
if [ -z "$EXT_ROOT" ] && [ -d "/Volumes/Lexar" ]; then
  EXT_ROOT="/Volumes/Lexar/MacOffload"
  mkdir -p "$EXT_ROOT"
  echo "[自動偵測] 未指定路徑但發現 /Volumes/Lexar 已掛載，自動路由至：$EXT_ROOT"
fi

if [ -z "$EXT_ROOT" ] || [ ! -d "$EXT_ROOT" ]; then
  echo "[ERROR] 找不到指定的外接磁碟掛載路徑：'${EXT_ROOT}'"
  if [ -d "/Volumes" ]; then
    echo "目前 /Volumes 下已掛載的磁碟："
    ls -la /Volumes
  fi
  return 1
fi

CACHE_BASE="${EXT_ROOT%/}/minicom-llmlab-cache"
mkdir -p \
  "$CACHE_BASE/huggingface/hub" \
  "$CACHE_BASE/datasets" \
  "$CACHE_BASE/uv" \
  "$CACHE_BASE/outputs"

# mlx-lm / mlx-lm-lora 下載模型同樣走 HF_HOME / HF_HUB_CACHE
# 注意：ExFAT 外接碟在 macOS 會產生 ._* AppleDouble 檔破壞 uv wheel RECORD 校驗，故 UV_CACHE_DIR 保留於本機 APFS
export HF_HOME="$CACHE_BASE/huggingface"
export HF_HUB_CACHE="$CACHE_BASE/huggingface/hub"
export HUGGINGFACE_HUB_CACHE="$CACHE_BASE/huggingface/hub"
export HF_DATASETS_CACHE="$CACHE_BASE/datasets"
export MINICOM_OUTPUT_DIR="$CACHE_BASE/outputs"

echo "[OK] 大型模型與輸出目錄已導向外接磁碟：$CACHE_BASE"
echo "  HF_HOME            = $HF_HOME"
echo "  HF_HUB_CACHE       = $HF_HUB_CACHE"
echo "  HF_DATASETS_CACHE  = $HF_DATASETS_CACHE"
echo "  MINICOM_OUTPUT_DIR = $MINICOM_OUTPUT_DIR"
echo "  [提示] 若內建磁碟剩餘 < 5 GB，請將 --adapter-path 與 --output 亦指向 \$MINICOM_OUTPUT_DIR"
df -h "$EXT_ROOT" | tail -n 1
