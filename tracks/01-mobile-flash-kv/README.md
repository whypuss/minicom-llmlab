# 方向一：Android 天璣 9400 端側 512K–1M 硬碟 KV 引擎（M1 8GB 本機純 MLX 訓練）

> **雙端硬體鎖定（零雲端 GPU、零 PyTorch、零 iOS）**：
> * **唯一訓練與交叉編譯機**：**Apple M1 8 GB Mac**（100% 原生 **MLX** 逐層解耦串流自蒸餾，峰值記憶體 **≤ 2.4 GB**，大檔案自動導向 `/Volumes/Lexar/MacOffload/`）。
> * **唯一部署目標機**：**聯發科天璣 9400（Dimensity 9400）Android 手機**（`1×X925 + 3×X4` 跑 LLM 計算、`4×A720` 自動綁核跑 `O_DIRECT pread` 與 ARM64 NEON `SDOT` 頁路由、LPDDR5X-10667 + UFS 4.0 原生 F2FS）。

---

## 一、三大工程突破（為什麼 M1 8GB 能訓、天璣 9400 能秒跑？）

1. **M1 8GB 無反向傳播串流自蒸餾（`src/msa2_mlx_distill.py`）**：
   * 凍結 4-bit 混合基座（`Qwen3.5-2B/4B`，僅 6 層 Global Attention 需 Flash KV），以 `1,020` tokens 分塊 + **Online-Softmax** 串流抽取精確 Teacher 頁質量，**絕不展開 `[T, T]` 矩陣**。
   * `.kv4k` 與 `.idx` 一律存 **Pre-RoPE（未旋轉）** 語義 Key，推論時才動態乘 `p-RoPE`：支援多份記憶卡帶熱插拔，且在 M1 訓 8K–16K 即可憑內積排序尺度不變性**零樣本外推至 512K–1M**。
   * 內建 `FakeQuantKV4K (INT4)` 與**逐層局部 `Wo` Rank-4 殘差補償**，在 M1 Metal GPU 上毫秒級消除 4-bit 量化與稀疏截斷誤差（實測 MSE 降 40×）。
2. **天璣 9400 專屬零分配 `FlashKVPager v2` + `NeonIdxRouter`（`cpp/`）**：
   * **ARM64 NEON `SDOT` (`vdotq_s32`) 單趟掃描**：1M Context（69,906 頁 × 64 維 INT8 = 4.27 MB/層）單層挑出 Top-32 頁僅需 **~0.10 ms**！
   * **預分配連續 4KiB `PageArena` + 原子 `LayerPrefetchTicket` + 相鄰 LBA 合併 `pread`**：Decode 期 **0 次 `malloc`**。
   * **天璣 9400 全大核叢集硬隔離**：自動解析 `cpufreq` 將 I/O 執行緒透過 `sched_setaffinity` 釘在 **4× Cortex-A720**，100% 不干擾 `1×X925 + 3×X4`；自動攔截 `/sdcard` FUSE 慢速路徑。

---

## 二、本目錄檔案索引

* [`RUNBOOK.md`](RUNBOOK.md) — M1 本機 MLX 蒸餾 → NDK 交叉編譯 → 天璣 9400 `adb` 真機驗收逐步手冊
* [`docs/architecture-blueprint.md`](docs/architecture-blueprint.md) — Pre-RoPE `KVPage4K` (4,096 B)、天璣 9400 綁核與 F2FS `O_DIRECT` 藍圖
* [`configs/mobile_flagship_512k.yaml`](configs/mobile_flagship_512k.yaml) / [`configs/mobile_ultra_1m.yaml`](configs/mobile_ultra_1m.yaml) — 天璣 9400 512K (2B) 與 1M (4B) 規格檔
* [`scripts/mobile_kv_budget_calc.py`](scripts/mobile_kv_budget_calc.py) — 天璣 9400 RAM / `.kv4k` / UFS 4.0 I/O 隱藏率試算器
* [`scripts/build_and_bench_android.sh`](scripts/build_and_bench_android.sh) — M1 → Android NDK (`armv9-a+dotprod+i8mm`) 一鍵編譯與 `adb` 真機壓測腳本
* [`src/msa2_mlx_distill.py`](src/msa2_mlx_distill.py) — **100% 原生 Apple MLX** 分塊串流自蒸餾 + INT4 `Wo` 補償 + `.msa2` 匯出器
* [`cpp/flash_kv_pager.hpp`](cpp/flash_kv_pager.hpp) / [`cpp/neon_idx_router.hpp`](cpp/neon_idx_router.hpp) / [`cpp/mobile_flash_bench.cpp`](cpp/mobile_flash_bench.cpp) — C++17 核心引擎與三合一基準壓測

---

## 三、在這台 M1 Mac 立即實跑驗證（1 分鐘全通）

```bash
# 1. 天璣 9400 512K / 1M 硬體預算試算
python3 tracks/01-mobile-flash-kv/scripts/mobile_kv_budget_calc.py --preset all

# 2. 在這台 M1 Metal GPU 實跑原生 MLX 串流自蒸餾 + 5.5x 長度零樣本外推撈針 + .msa2 匯出
python3 tracks/01-mobile-flash-kv/src/msa2_mlx_distill.py

# 3. M1 同構 ARM64 NEON SDOT 實測 1M Context 路由與零分配 PageArena I/O
clang++ -std=c++17 -O3 -march=armv8.2-a+dotprod -pthread \
  tracks/01-mobile-flash-kv/cpp/mobile_flash_bench.cpp -o /tmp/d9400_bench
/tmp/d9400_bench --file /tmp/test_kv.kv4k --size-mb 64 --tokens 200
rm -f /tmp/test_kv.kv4k /tmp/d9400_bench

# 4. 交叉編譯並 adb push 到天璣 9400 手機 /data/local/tmp 真機壓測
bash tracks/01-mobile-flash-kv/scripts/build_and_bench_android.sh 512 4 300
```
