# 方向一操作 Runbook：M1 8GB 本機 MLX 訓練 → 天璣 9400 Android 512K–1M 硬碟 KV

> **雙端環境鎖定**：
> * **訓練／編譯端**：這台 **Apple M1 8 GB Mac**（全程原生 **MLX**，嚴禁安裝或使用 PyTorch，大檔導向 `/Volumes/Lexar/MacOffload/`）。
> * **部署目標端**：**聯發科天璣 9400 Android 手機**（UFS 4.0 原生 F2FS 分區，嚴禁將 `.kv4k` 放 `/sdcard` FUSE 路徑）。

---

## Step 0：M1 本機體檢、外接碟分流與天璣 9400 預算精算（必做）

```bash
# 若已插上 /Volumes/Lexar，自動將模型快取與大輸出導向外接碟（保護 M1 剩餘內建空間）
source tracks/02-base-model-posttrain/scripts/setup_external_cache.sh

python3 scripts/preflight_check.py
python3 tracks/01-mobile-flash-kv/scripts/mobile_kv_budget_calc.py --preset all
```

* **Gate**：磁碟閘門 `[PASS]`，且 `d9400-512k-2b` / `d9400-1m-4b` 皆顯示 `[可行]`（單 Token UFS 延遲 < 2 ms，完全被天璣 9400 的 22–35 ms 計算窗口隱藏）。

---

## Phase 0：M1 同構預驗 ＋ 天璣 9400 `adb` 真機 UFS 4.0 / NEON `SDOT` 壓測

### 0A. 先在 M1 本機驗證 C++17 `FlashKVPager v2` 與 1M Context NEON `SDOT` 路由
```bash
clang++ -std=c++17 -O3 -march=armv8.2-a+dotprod -Wall -Wextra -Werror -pthread \
  tracks/01-mobile-flash-kv/cpp/mobile_flash_bench.cpp -o /tmp/mobile_flash_bench
/tmp/mobile_flash_bench --file /tmp/test_phase0.kv4k --size-mb 64 --threads 4 --tokens 200
rm -f /tmp/test_phase0.kv4k /tmp/mobile_flash_bench
```
* **Gate**：輸出 `ARM64 NEON SDOT (vdotq_s32)`，1M Context 單層掃描延遲 **< 0.25 ms**。

### 0B. 用 Android NDK 一鍵交叉編譯並推送到天璣 9400 `/data/local/tmp` 壓測
```bash
chmod +x tracks/01-mobile-flash-kv/scripts/build_and_bench_android.sh
bash tracks/01-mobile-flash-kv/scripts/build_and_bench_android.sh 512 4 300
```
* **Gate（天璣 9400 真機通過條件）**：
  1. `OS 快取繞過 : 已啟用 (O_DIRECT / F_NOCACHE)`，且 `I/O 綁定叢集 : CPUs [0,1,2,3]`（精準命中 4 顆 Cortex-A720）。
  2. UFS 4.0 4KiB 無快取隨機讀 **≥ 40K IOPS**，模擬解碼每 Token I/O P50 **< 2.0 ms**。

---

## Phase 1：在這台 M1 8GB Mac 執行原生 MLX 逐層解耦串流自蒸餾

> **零雲端卡、零 PyTorch！** 利用「1K 分塊 Online-Softmax 串流抽特徵 ＋ Pre-RoPE 頁內積尺度不變性 ＋ 逐層 `Wo` Rank-4 量化補償」，在 M1 8GB 上以 **≤ 2.5 GB 記憶體** 完成訓練並零樣本外推至 512K–1M。

```bash
python3 tracks/01-mobile-flash-kv/src/msa2_mlx_distill.py
```

* **Gate**：
  * 輸出 `[M1 MLX Smoke Test PASS]`，`device=Device(gpu, 0)`。
  * Online-Softmax 分塊誤差 **< 1e-4**、5.5× 長度零樣本外推大海撈針命中率 **≥ 90%**、INT4 `Wo` Rank-4 補償後 MSE 顯著下降，且 `.msa2` 二進位權重匯出成功。

---

## Phase 2 & Phase 3：打包 `GGUF + .msa2` 並接入 Android `llama.cpp` / `MNN`

1. 若有垂直領域需求，先跑 [`../02-base-model-posttrain/RUNBOOK.md`](../02-base-model-posttrain/RUNBOOK.md) 微調 `Qwen3.5-2B-MLX-4bit` 並匯出 `Q4_K_M.gguf`（~1.3 GB）。
2. 將該基座連同 Phase 1 匯出的 `router.msa2`（~10 MB）與 `FlashKVPager v2`（`flash_kv_pager.hpp` + `neon_idx_router.hpp`）編入 Android `llama.cpp`（開啟 ARMv9 KleidiAI `i8mm` / Immortalis-G925 Vulkan）或 `MNN`（OpenCL）。
3. **卡帶入庫雙軌制**：
   * **M1 預建卡帶（最省手機電量）**：直接在 M1 將超長 PDF/代碼庫轉成 Pre-RoPE `.kv4k` + `.idx`，`adb push` 至 App 私有目錄 `/data/user/0/<pkg>/files/kv_banks/`，手機 **< 10 ms 載入 `.idx` 即開即問**。
   * **天璣 9400 本機充電入庫**：用 Chunk-Union 稀疏分塊 Prefill（每 2K tokens 僅做一次聯集預取）背景追加寫入 `.kv4k`。

---

## 天璣 9400 Android 專屬排障表

| 錯誤現象 | 原因與立刻處理動作 |
| :--- | :--- |
| **`O_DIRECT` 失敗或 4K 隨機讀掉到 < 10K IOPS** | 檔案誤放在 `/sdcard/` 或 `/storage/emulated/0/`（走 Android FUSE 虛擬層）！立刻移至 `/data/local/tmp` 或 `/data/user/0/<pkg>/files/` 原生 F2FS 分區 |
| **推論時 X925/X4 大核抖動掉速** | 確認 `FlashKVPager` 印出 `I/O 綁定叢集 : CPUs [0,1,2,3]`（將 `pread` 鎖在 4× Cortex-A720），並把 `llama.cpp` 計算執行緒數設為 `4`（專跑 1×X925 + 3×X4） |
| **Immortalis-G925 Vulkan 自訂 Shader 調試慢** | 天璣 9400 的 `1×X925 + 3×X4` 搭配 `llama.cpp` KleidiAI ARMv9 `i8mm` + 85 GB/s LPDDR5X 純 CPU 解碼 2B Q4 已達 35–50 tok/s，Phase 3 首發建議直接走 **ARMv9 KleidiAI CPU 主幹 + A720 I/O**，零 GPU 驅動坑！ |
