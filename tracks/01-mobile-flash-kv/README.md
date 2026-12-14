# 方向一：手機端 512K–1M 硬碟 KV 引擎（Mobile Flash KV Lab）

> **核心目標**：將 **MiniMax MSA2 / MFlashKV** 的「4KiB 頁對齊稀疏 KV ＋ 跨層 Lookahead 預取」思想移植到 **智慧型手機（iOS / Android，UFS 4.0 / Apple NVMe）**，讓 2B–4B 端側小模型在 **≤ 2.5 GB App RAM** 預算內穩定運行 **512K–1M+ 超長上下文與永久個人記憶庫**。

---

## 一、核心設計公式（為什麼手機上跑得通？）

傳統 24 層全注意力模型想在手機存 1M KV，磁碟與 I/O 都會失控。本路線採用三項正交突破：

1. **只對混合注意力基座的 Global 層上硬碟 KV**：
   * 選用 **Qwen3.5（3:1 Gated DeltaNet）** 或 **Gemma 4（5:1 滑窗 + K=V）** 作為端側基座。
   * **75%–83% 的層為線性或短滑窗注意力（常數 $O(1)$ RAM，完全不碰硬碟）**，僅 **4–6 層 Global Attention** 需要 Flash KV。
   * **天然 Lookahead 窗口**：每兩層 Global 層之間天然隔著 3–5 層 Local/Linear 層，提供比 MiniMax 原論文 2-Layer 更充裕的非同步預取時間窗。
2. **外掛式 MSA2 Lookahead 索引器自蒸餾（免從頭預訓練）**：
   * 凍結 2B–4B 強基座原權重，僅在 Global 層外掛 **< 1% 參數**的 `PageSummaryProjector`（16 Tokens → 64-dim FP8 頁摘要，1M 上下文全庫索引僅佔 **~24 MB RAM**）與 `LookaheadPageRouter`。
   * 用「完整全注意力當 Teacher、Top-32 稀疏頁當 Student」做長上下文自蒸餾，單張雲端 GPU 數小時～1 天即可完成訓練。
3. **手機專屬 C++17 `FlashKVPager`（避開 `io_uring` 與 OS Page Cache 殺 App 陷阱）**：
   * iOS 無 `io_uring`、Android App 沙盒 SELinux 封鎖 `io_uring` → 改用 **多執行緒 `pread` 異步預取佇列**。
   * 強制啟用 **iOS `F_NOCACHE` / Android `O_DIRECT`** 繞過系統 Page Cache，搭配固定上限（如 **256 MB**）的 **RAM LRU Hot Page Cache ＋ Sink/Window 釘選**，嚴防觸發 iOS Jetsam / Android LMK OOM 強殺。

---

## 二、本目錄檔案索引

* **逐步執行手冊**：[`RUNBOOK.md`](RUNBOOK.md) — Phase 0（UFS 裸 I/O 壓測）→ Phase 1（PyTorch 外掛蒸餾）→ Phase 2（C++ Flash KV Pager 壓測）→ Phase 3（整合 `llama.cpp` / `MNN` 上機）
* **完整架構藍圖**：[`docs/architecture-blueprint.md`](docs/architecture-blueprint.md) — `KVPage4K` 精準 4,096 B 二進位格式、`.kv4k` + `.idx` 持久化 KV Bank 與自蒸餾 Loss 推導
* **手機端規格藍圖**：
  * [`configs/mobile_flagship_512k.yaml`](configs/mobile_flagship_512k.yaml) — 8–12 GB RAM 手機 + 2B 混合基座 + 512K Flash KV
  * [`configs/mobile_ultra_1m.yaml`](configs/mobile_ultra_1m.yaml) — 12–16 GB RAM 旗艦手機 + 4B 混合基座 + 1M Flash KV
* **可執行工具與原型**：
  * [`scripts/mobile_kv_budget_calc.py`](scripts/mobile_kv_budget_calc.py) — 手機端硬碟佔用、`.idx` RAM、App 總記憶體、UFS IOPS 隱藏率與 TBW 第一性原理試算器
  * [`src/msa2_lookahead_distill.py`](src/msa2_lookahead_distill.py) — PyTorch 外掛式 MSA2 Sparse KV Indexer + Cross-Layer Lookahead 自蒸餾最小原型
  * [`cpp/flash_kv_pager.hpp`](cpp/flash_kv_pager.hpp) — 跨平台 C++17 4KiB 頁對齊 Flash KV Pager（支援 `F_NOCACHE` / `O_DIRECT`、LRU Cache、非同步 Lookahead 預取）
  * [`cpp/mobile_flash_bench.cpp`](cpp/mobile_flash_bench.cpp) — 可編譯實跑的 Phase 0 / Phase 2 裸盤與 512K/1M 解碼模擬壓測工具

---

## 三、快速開始（先算帳、再壓測）

```bash
# 1. 手機端 512K / 1M 硬體與 I/O 第一性原理試算（零依賴）
python3 tracks/01-mobile-flash-kv/scripts/mobile_kv_budget_calc.py --preset all

# 2. 編譯並實跑 C++17 Mobile Flash KV Pager 基準壓測（macOS / Linux）
clang++ -std=c++17 -O2 -pthread tracks/01-mobile-flash-kv/cpp/mobile_flash_bench.cpp -o /tmp/mobile_flash_bench
/tmp/mobile_flash_bench --file /tmp/test_kv.kv4k --size-mb 64 --tokens 200
rm -f /tmp/test_kv.kv4k /tmp/mobile_flash_bench
```
