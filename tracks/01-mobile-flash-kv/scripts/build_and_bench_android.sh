#!/usr/bin/env bash
# minicom-llmlab — Apple M1 Mac -> 天璣 9400 (Dimensity 9400) Android NDK 一鍵交叉編譯與 adb 真機壓測
#
# 功能：
#   1. 自動在 macOS 尋找 ANDROID_NDK_HOME / Android Studio NDK 的 aarch64-linux-android29-clang++
#   2. 優先啟用天璣 9400 ARMv9.2 指令集 (-march=armv9-a+dotprod+i8mm+fp16)，舊版 NDK 自動退回 armv8.2-a+dotprod
#   3. 若偵測到已連線的 adb 手機，自動推送至原生 F2FS 目錄 /data/local/tmp/（避開 /sdcard FUSE 陷阱）並執行壓測

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPP_DIR="$(cd "$SCRIPT_DIR/../cpp" && pwd)"
OUT_DIR="${MINICOM_OUTPUT_DIR:-$SCRIPT_DIR/../../../outputs}"
mkdir -p "$OUT_DIR"
BIN_OUT="$OUT_DIR/mobile_flash_bench_android_arm64"

SIZE_MB="${1:-512}"
THREADS="${2:-4}"
TOKENS="${3:-300}"

find_ndk_clang() {
  local candidates=()
  if [[ -n "${ANDROID_NDK_HOME:-}" ]]; then
    candidates+=("$ANDROID_NDK_HOME")
  fi
  if [[ -n "${ANDROID_NDK_ROOT:-}" ]]; then
    candidates+=("$ANDROID_NDK_ROOT")
  fi
  if [[ -d "$HOME/Library/Android/sdk/ndk" ]]; then
    while IFS= read -r d; do candidates+=("$d"); done < <(ls -1d "$HOME/Library/Android/sdk/ndk/"* 2>/dev/null | sort -V -r)
  fi

  for ndk in "${candidates[@]}"; do
    for host in "darwin-arm64" "darwin-aarch64" "darwin-x86_64" "linux-x86_64"; do
      local cxx="$ndk/toolchains/llvm/prebuilt/$host/bin/aarch64-linux-android29-clang++"
      if [[ -x "$cxx" ]]; then
        echo "$cxx"
        return 0
      fi
    done
  done
  return 1
}

CXX_BIN="$(find_ndk_clang || true)"
if [[ -z "$CXX_BIN" ]]; then
  echo "[ERROR] 找不到 Android NDK (aarch64-linux-android29-clang++)！"
  echo "請在這台 M1 Mac 安裝 Android NDK（例如透過 Android Studio SDK Manager 或 brew install --cask android-ndk），"
  echo "並設定環境變數：export ANDROID_NDK_HOME=\$HOME/Library/Android/sdk/ndk/<version>"
  exit 1
fi

echo "[1/3] 使用 NDK 編譯器：$CXX_BIN"
MARCH_FLAG="-march=armv9-a+dotprod+i8mm+fp16"
if ! "$CXX_BIN" -std=c++17 -O3 "$MARCH_FLAG" -x c++ - -c -o /dev/null <<<"int main(){return 0;}" 2>/dev/null; then
  MARCH_FLAG="-march=armv8.2-a+dotprod"
fi
echo "      目標架構旗標  ：$MARCH_FLAG (針對天璣 9400 全大核 NEON SDOT 最佳化)"

"$CXX_BIN" \
  -std=c++17 -O3 "$MARCH_FLAG" \
  -Wall -Wextra -static-libstdc++ -pthread \
  "$CPP_DIR/mobile_flash_bench.cpp" \
  -o "$BIN_OUT"

echo "[OK] Android ARM64 可執行檔已產出：$BIN_OUT"

if ! command -v adb >/dev/null 2>&1; then
  echo "[提示] 本機尚未安裝 adb（brew install android-platform-tools），略過自動推送。"
  exit 0
fi

DEVICE_STATE="$(adb get-state 2>/dev/null || true)"
if [[ "$DEVICE_STATE" != "device" ]]; then
  echo "[提示] 目前未偵測到已授權連線的 Android 手機（adb get-state != device）。"
  echo "接上天璣 9400 手機並開啟 USB 偵錯後，重跑本腳本即可自動推送至 /data/local/tmp 實測！"
  exit 0
fi

echo "[2/3] 推送至天璣 9400 原生 F2FS 高速區 (/data/local/tmp/，避開 /sdcard FUSE)..."
adb push "$BIN_OUT" /data/local/tmp/mobile_flash_bench
adb shell "chmod +x /data/local/tmp/mobile_flash_bench"

echo "[3/3] 啟動天璣 9400 真機 UFS 4.0 + NEON SDOT + A720 綁核壓測 (${SIZE_MB}MB)..."
adb shell "/data/local/tmp/mobile_flash_bench --file /data/local/tmp/d9400_phase0.kv4k --size-mb ${SIZE_MB} --threads ${THREADS} --tokens ${TOKENS} --cache-mb 192 && rm -f /data/local/tmp/d9400_phase0.kv4k"
