# 方向一操作 Runbook：手機 512K–1M Flash KV 研發（Phase 0 → Phase 3）

> **適用對象**：人類開發者與所有 AI Agent。
> **核心紀律**：先用 Phase 0 驗證目標硬體（手機或開發機 SSD/UFS）的無快取 4KiB 隨機讀與延遲，再進入 PyTorch 外掛蒸餾與 `llama.cpp` / `MNN` 整合。每一步未通過 **Gate** 禁止往下跳。
> **重要說明**：`configs/mobile_*.yaml` 為架構規格藍圖檔，供預算試算與蒸餾／Runtime 實作對照使用。

---

## Step 0：硬體體檢與手機端預算精算（必做）

```bash
python3 scripts/preflight_check.py
python3 tracks/01-mobile-flash-kv/scripts/mobile_kv_budget_calc.py --preset all
```

* **Gate（通過條件）**：
  1. `preflight_check.py` 磁碟閘門為 `[PASS]`。
  2. 目標手機情境（例如 `mobile-512k-2b` 或 `mobile-1m-4b`）顯示 `[可行]`，App 總 RAM 落在 iOS Jetsam / Android LMK 安全線內，且 Flash I/O 耗時遠小於單 Token 計算窗口。

---

## Phase 0：編譯並執行 C++17 無快取 4KiB 隨機讀與 Pager 壓測

> 本工具自動在 macOS/iOS 啟用 `F_NOCACHE`，在 Linux/Android 啟用 `O_DIRECT`，避免作業系統 Page Cache 造假吞吐或觸發手機 OOM 殺 App。

```bash
# macOS / Linux 本機驗證（Android 請改用 NDK clang++ 編譯後 adb push 至 /data/local/tmp 跑真機）
clang++ -std=c++17 -O2 -pthread \
  tracks/01-mobile-flash-kv/cpp/mobile_flash_bench.cpp \
  -o ./mobile_flash_bench

# 實測 256 MB 4KiB 頁檔（~65,536 頁）隨機讀 IOPS + 300 步 Lookahead 解碼模擬
./mobile_flash_bench --file ./test_phase0.kv4k --size-mb 256 --threads 4 --tokens 300
rm -f ./test_phase0.kv4k ./mobile_flash_bench
```

* **Gate（通過條件）**：
  * 編譯時 `static_assert(sizeof(KVPage4K) == 4096)` 通過且零錯誤。
  * 手機真機（UFS 4.0 / Apple NVMe）實測 4KiB 無快取隨機讀 **≥ 30K IOPS**、單步 64 頁批次預取延遲 **< 3 ms**。
  * RAM 佔用維持常數（不隨讀取量線性暴漲，驗證已成功繞過 OS Page Cache）。
* **未通過降檔**：若舊手機（UFS 2.2 / 3.1）隨機讀 < 15K IOPS → 將每層 Top-K 頁數從 `32` 降至 `16`，或將目標 Context 收斂至 `128K–256K` 並拉大 RAM Hot Cache 至 `384 MB`。

---

## Phase 1：PyTorch 外掛式 MSA2 Lookahead Indexer 自蒸餾驗證

> **嚴禁在 8 GB Mac 從頭預訓練模型！** 本階段採「凍結 2B–4B 混合基座 ＋ 僅訓練 < 1% 參數的外掛索引器與跨層 Lookahead 路由器」，先在原型上跑通梯度流與 Recall，再租單張雲端 GPU（24 GB+ VRAM）對真基座跑長上下文自蒸餾。

```bash
# 需在已安裝 PyTorch 的環境執行（Linux CUDA 或雲端 GPU）
python3 tracks/01-mobile-flash-kv/src/msa2_lookahead_distill.py
```

* **Gate（通過條件）**：
  * 輸出 `[Smoke Test PASS]`，確認外掛參數占比 **< 2%**、訓練 30 步後 **Attention Mass Recall** 與 **Lookahead Top-K Hit Rate** 較初始值顯著上升且無 `NaN`。
* **真實基座擴容步驟（雲端 24–80 GB GPU）**：
  1. 載入 `Qwen3.5-2B`（3:1）或 `Gemma 4 E2B`（5:1），凍結全主幹權重（`requires_grad_(False)`）。
  2. 僅在 4–6 層 Global Attention 注入 `PageSummaryProjector`（16 tokens → 64-dim）與 `LookaheadPageRouter`。
  3. 以 32K–128K 長文檔（如 FinePDFs / 長代碼庫）做自蒸餾（Teacher = 完整 Full Attention；Student = Top-32 稀疏頁 + Sink + Local Window）。
  4. **驗收**：32K–128K 驗證集上 Top-32 頁召回 > 90% Attention 權重、PPL 退化 < 3%、Lookahead 命中率 > 85%。

---

## Phase 2：匯出外掛權重與 C++ `FlashKVPager` 整合驗證

1. 將 Phase 1 訓練好的 `PageSummaryProjector` 與 `LookaheadPageRouter` 權重匯出為輕量 `.bin` / GGUF 自訂張量（通常僅 **10–30 MB**）。
2. 使用 [`cpp/flash_kv_pager.hpp`](cpp/flash_kv_pager.hpp) 的 `FlashKVPager` 實作雙檔持久化 KV Bank：
   * `session.kv4k`：Append-only 4KiB 對齊 KV 頁檔（Chunked Prefill 每次寫入 2K–4K tokens）。
   * `session.idx`：常駐 RAM 的頁摘要索引（1M 上下文 ≈ 24 MB，跨會話載入 < 10 ms）。
3. **Gate**：模擬 512K–1M KV 檔（1.5–3.0 GB）連續解碼 1,000 tokens，峰值 RAM 鎖死在 `hot_cache_mb + idx_mb` 預算內，Lookahead 預取隱藏率 > 90%。

---

## Phase 3：接入 `llama.cpp` / `MNN` 並於手機真機驗收

1. **Runtime 選型（二選一）**：
   * **`llama.cpp`（iOS Metal / Android Vulkan）**：在 `llama_kv_cache` 的 Global 層掛鉤 `FlashKVPager`，於前 3–5 層 Local/Linear 層執行期間呼叫 `pager.prefetch_async(predicted_pages)`。
   * **`MNN`（Android OpenCL/Vulkan / iOS Metal）**：在自訂 Attention Op 掛載同樣的 `FlashKVPager` 介面。
2. **真機三項終極驗收 Gate**：
   * **512K 大海撈針（NIAH）** 檢索準確率 **> 90%**。
   * **App 峰值 RAM** 嚴守 **≤ 2.5 GB（8 GB 手機） / ≤ 3.5 GB（12–16 GB 手機）**，連跑 30 分鐘不觸發 iOS Jetsam / Android LMK 強殺。
   * **端到端解碼速度** 相比純 RAM 4K 上下文掉速 **< 15%**，且無異常發熱掉頻。
3. 將實機數據填入 [`../../experiments/TEMPLATE.md`](../../experiments/TEMPLATE.md) 歸檔。

---

## 方向一故障降檔表

| 錯誤現象 | 立刻執行的處理動作 |
| :--- | :--- |
| **iOS Jetsam / Android LMK 強殺 App** | 檢查是否漏開 `F_NOCACHE` / `O_DIRECT` 導致 OS Page Cache 暴漲；若已開啟，將 `ram_hot_cache_mb` 從 `256` 降至 `128` |
| **Android `O_DIRECT` 回傳 `EINVAL`** | 檢查讀寫緩衝位址、檔案偏移量與長度是否全為 `4096` 的整數倍（`posix_memalign(&buf, 4096, 4096)`） |
| **長文檢索掉點（NIAH < 85%）** | 將 `top_k_pages` 從 `32` 調升至 `48–64`；檢查 Sink Tokens（前 16–32 tokens）與最近滑窗（1,024 tokens）是否確實釘選在 RAM |
| **解碼速度明顯變慢（等待 I/O）** | 提高 Lookahead 預取提前量（從 1 層提前至 3 層），並將背景 `pread` 執行緒數設為 `4–6` |
