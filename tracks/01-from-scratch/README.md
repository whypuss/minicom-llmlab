# 方向一：從頭訓練（From-Scratch Pretraining & Architecture Lab）

> **目標**：在受限顯存／統一記憶體與有限算力條件下，驗證並組裝 2025–2026 最前沿的「極致省算力」與「算記分離」小模型架構。

---

## 一、開始前的誠實定位

從頭預訓練吃的是**總算力（$6 \times N \times T$ FLOPs）**與**活躍工作集記憶體**。不同硬體檔位在方向一的合理目標截然不同：

| 你的硬體 | 方向一合理目標 | 推薦起步工具 | 切忌做什麼 |
| :--- | :--- | :--- | :--- |
| **Tier 0：M1/M2 8 GB Mac** | **30M–80M 迷你架構對照實驗**（或 **50M–110M ANE 玩具**），觀察同算力 Loss/BPB 曲線 | `reowens/autoresearch-mlx`<br>`matt-k-wong/autoresearch_mlx_mkw`<br>`ncdrone/autoresearch-ANE` | 嚴禁硬訓 1B+ 實用模型（需數年）；嚴禁用內建焊死 SSD 做訓練 Offload |
| **Tier 1B：Mac 16–32 GB** | **160M–400M** 省算力架構迭代（GPU Muon + 3:1 線性混合注意力） | `matt-k-wong/autoresearch_mlx_mkw`<br>`N8python/mlx-pretrain` | 嚴禁讓 Muon 正交化掉回 CPU/NumPy（慢 4.1×）；活躍記憶體勿超過 75–80% |
| **Tier 1A：Linux + 12 GB GPU + 64 GB RAM + PCIe 4.0 NVMe** | **150M A/B 驗證 → 1.5B 常駐骨幹 + 20B 4KiB NVMe Engram** 實驗 | 自建 PyTorch + Linux `io_uring` / `O_DIRECT` | 嚴禁 7B 稠密權重 + AdamW 直接放 NVMe（GPU 利用率 < 3% 且寫報廢 SSD）；嚴禁用 `mmap` |
| **Tier 2：Mac 64–128 GB (M4 Max / M5) 或 24 GB+ 雲端卡** | **0.8B–1.5B** 完整骨幹（Mac 可將 **20B 量化 Engram 直接全駐統一記憶體**，免碰 SSD） | 原生 MLX 或雲端 PyTorch + CUDA | 記得不同算力硬體的最優超參不同，勿直接照搬 H100 超參到 Mac |

---

## 二、核心整合架構（黃金組裝配方）

詳細數學推演、數據結構與預算表見 [`docs/architecture-blueprint.md`](docs/architecture-blueprint.md)。

```text
┌────────────────────────────────────────────────────────────────────┐
│ L0：高算力計算骨幹（常駐 VRAM / 統一記憶體核心區）                     │
│  • 優化器：Per-Head Muon + MuonClip（算力省 ~40-50%、優化器顯存減半）  │
│  • 深度連接：Block AttnRes 或 DeepSeek mHC（消除深層特徵稀釋）         │
│  • 注意力：KDA 3:1 線性混合（長文本）或 Gemma 4 5:1 + K=V + p-RoPE    │
│  • 二階段升級（可選）：GLM-5.4 Loop Continued Training（+10% 算力）    │
├────────────────────────────────────────────────────────────────────┤
│ L1：主機 RAM 防彈緩衝（僅 Linux NVMe 方案需要；大統一記憶體 Mac 可直融）│
│  • Hot N-gram LRU Cache（攔截 75-85% Zipf 高頻讀寫）                 │
│  • LSM-Tree Write-Back MemTable（累積稀疏梯度，反向零 SSD 寫入）      │
├────────────────────────────────────────────────────────────────────┤
│ L2：外置靜態知識庫（可選：DeepSeek Engram + MiniMax 4KiB 頁對齊）      │
│  • 4,096 B 物理頁打包（BF16 權重 + 8-bit Lazy Adam 狀態，讀放大 1.0x） │
│  • Linux io_uring + O_DIRECT 確定性第 0 層前異步預取（嚴禁 mmap）      │
│  • 每 K=256–512 步按 LBA 排序順序沖刷（TBW 降 3,000×+）               │
└────────────────────────────────────────────────────────────────────┘
```

---

## 三、本目錄檔案索引

* **一步步操作手冊（低階模型／新手直接從這裡開始）**：
  * [`RUNBOOK.md`](RUNBOOK.md) — Step 0 體檢 → Apple Silicon MLX / Linux NVMe 零歧義逐步指令、驗收 Gate 與故障降檔表
* **深度文件與資源**：
  * [`docs/architecture-blueprint.md`](docs/architecture-blueprint.md) — `Hybrid-Mem-SLM` + Kimi/GLM/Meta/ANE 完整架構與 `EngramPage4K` C 結構體規格
  * [`docs/validation-sop.md`](docs/validation-sop.md) — Phase 0（裸盤壓測）到 Phase 3（擴容）與 Mac 5 分鐘快速驗證 SOP
  * [`../../docs/datasets-registry.md`](../../docs/datasets-registry.md) — 預訓練常用數據集清單（TinyStories、FineWeb-Edu、FineWeb2、FineMath、FinePDFs、Cosmopedia）與串流防爆盤範本
* **硬體分級設定檔**：
  * [`configs/tier0_m1_8gb_toy.yaml`](configs/tier0_m1_8gb_toy.yaml) — M1 8 GB 安全 50M 玩具實驗設定
  * [`configs/tier1_linux_12gb_engram.yaml`](configs/tier1_linux_12gb_engram.yaml) — 12 GB VRAM + 64 GB RAM + 20B NVMe Engram 設定
  * [`configs/tier2_mac_64gb_unified.yaml`](configs/tier2_mac_64gb_unified.yaml) — 64–128 GB Apple Silicon 純統一記憶體設定
* **可執行工具與原型**：
  * [`scripts/hardware_budget_calc.py`](scripts/hardware_budget_calc.py) — 顯存、記憶體、IOPS、TBW 與訓練時間第一性原理試算器
  * [`scripts/benchmark_fio_phase0.sh`](scripts/benchmark_fio_phase0.sh) — Linux NVMe Phase 0 `fio` 裸盤驗收腳本
  * [`src/minimal_prototype.py`](src/minimal_prototype.py) — PyTorch 最小參考原型（Block AttnRes + Shared K=V Attention + Per-Head Muon + Toy Engram MemTable）

---

## 四、建議執行順序

1. **先跑試算器**，確認你的目標規模在預算內：
   ```bash
   python3 tracks/01-from-scratch/scripts/hardware_budget_calc.py --preset m1-8gb-toy-50m
   python3 tracks/01-from-scratch/scripts/hardware_budget_calc.py --preset linux-12gb-engram
   ```
2. **如果你在 Apple Silicon（Tier 0 / 1B / 2）**：
   * 直接按 [`docs/validation-sop.md`](docs/validation-sop.md) 中的「Mac 10 分鐘快速基準」路線，用原生 MLX 驗證 `AdamW` vs `GPU Muon + 3:1 線性注意力`。
   * 若對 M1 閒置 16 核 ANE 有興趣，可另開實驗測試 `Orion` / `autoresearch-ANE`。
3. **如果你在 Linux 12 GB VRAM + NVMe（Tier 1A）**：
   * 嚴格從 **Phase 0（`benchmark_fio_phase0.sh`）** 開始，確認實盤 4K 隨機讀 > 120K IOPS 再進入 Phase 1–3。
4. 每次跑完實驗，請將結果填入 [`../../experiments/TEMPLATE.md`](../../experiments/TEMPLATE.md)。
