# 硬體第一性原理審計與分級指南

在低階硬體上訓練小模型，最常踩的坑是「只看顯存裝不裝得下，卻不算算力（FLOPs）、帶寬與硬碟寫入壽命（TBW）」。本文件以第一性原理拆解四種常見低階硬體的真實邊界。

---

## 一、三層存儲介質的物理落差

| 硬體層級 | 典型配置 | 實際持續帶寬 | 隨機 4KiB 延遲 / IOPS | 寫入壽命限制 | 適合放什麼 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L0：獨立 VRAM** | 12 GB（RTX 3080 Ti 級） | ~912 GB/s | 納秒級 | 無限 | 100% 稠密高算術強度計算骨幹（1B–1.5B BF16 或 7B NF4 QLoRA） |
| **L0/L1：統一記憶體** | Apple Silicon 8–128 GB | 68 GB/s（M1）– 546 GB/s（M4 Max） | 納秒級（CPU/GPU 零拷貝） | 無限 | 活躍權重、激活、梯度、優化器狀態（嚴守 ≤ 75–80% 上限） |
| **L1：Host RAM** | 64 GB DDR5-6000 | ~65–80 GB/s（PCIe 4.0 x16 ~25 GB/s） | 數十納秒 | 無限 | Hot N-gram LRU Cache + LSM-Tree 稀疏梯度 Write-Back MemTable |
| **L2：NVMe SSD** | 2 TB PCIe 4.0 x4 TLC | 緩外持續寫 ~1–2 GB/s；順序讀 ~5–7 GB/s | 150K–300K IOPS（`io_uring + O_DIRECT`） | 消費級 ~600–1,200 TBW（焊死 256 GB Mac ~150 TBW） | 唯讀語料串流、低頻 Checkpoint、4KiB 對齊稀疏查表（嚴禁每步覆寫） |

---

## 二、兩條不可違背的物理紅線

### 紅線 1：為什麼「把稠密模型權重 + AdamW 放進 NVMe SSD」必然崩潰？
以 **7B 稠密模型**混合精度 + AdamW（靜態狀態 $16N \approx 112\text{ GB}$）卸載至單塊消費級 PCIe 4.0 NVMe（緩外持續混合帶寬約 $2.0\text{ GB/s}$）為例：
* **每步 I/O 量**：讀出 ~112 GB + 寫回 ~98 GB $\approx 210\text{ GB/step}$（淨寫盤 ~100 GB/step）。
* **純 I/O 耗時**：$T_{\text{IO}} = 210 / 2.0 = \mathbf{105\text{ 秒/步}}$。
* **純 GPU 計算耗時**（4,096 Tokens，RTX 3080 Ti 持續 60 TFLOPS）：
  $$T_{\text{compute}} = \frac{6 \times 7 \times 10^9 \times 4096}{60 \times 10^{12}} \approx \mathbf{2.87\text{ 秒/步}}$$
* **GPU 利用率**：$2.87 / (2.87 + 105) \approx \mathbf{2.66\%}$（算力徹底空轉）。
* **TBW 報廢算帳**：僅跑 10,000 步（相當於 3.2 億 Token 的小微調），主機寫入量已達 **1,000 TBW**，乘上 TLC 寫入放大（WAF 1.5–2.5）即達 **1,500–2,500 TBW**，直接把一塊 2 TB 消費級 SSD 寫報廢。

> **結論**：MFlashKV 之所以能用 SSD，是因為長上下文推論**極度稀疏、讀遠大於寫、90.5% 命中顯存**，與稠密訓練的物理特性完全相反。SSD 參與訓練的唯一合法方式是「**確定性稀疏查表（Engram）+ RAM 寫回緩衝 + 低頻順序沖刷**」（見方向一）。

### 紅線 2：為什麼「從頭預訓練 1B+ 實用模型」在超低階 GPU 上時間不成立？
就算把 2026 年所有省算力論文（Muon 2× + OPD/精選語料 5–8× + AttnRes）全部疊滿，從頭訓一個「真正能用」的 1B 通用模型仍至少需要 **100B–500B 精選 Tokens**：
* 以 $N = 1\text{B}$、極限下限 $T = 100\text{B}$ 計算，總算力 $\approx 6 \times 10^9 \times 10^{11} = 6 \times 10^{20}\text{ FLOPs}$。
* **Apple M1 7 核 GPU**（FP16 峰值 ~2.3 TFLOPS，持續 ~1.5 TFLOPS，無風扇會更低）：
  $$\frac{6 \times 10^{20}}{1.5 \times 10^{12}} \approx 4 \times 10^8\text{ 秒} \approx \mathbf{12.7\text{ 年}}$$
* 就算縮到 10B Tokens 領域預訓練，在 M1 上仍需 **超過 1.2 年** 全速不間斷。

> **結論**：超低階硬體（Tier 0）想練出「能用的模型」，**唯一出路是方向二（基座後訓練）**：跳過萬億 FLOPs 預訓練，用 2M–10M 高純度蒸餾資料在幾小時內微調 1B–3B 開源基座。

---

## 三、Apple Silicon 專屬物理特性（2025–2026 實證總結）

基於 UVA 論文（arXiv:2501.14925）、MLX 基準（arXiv:2510.18921）、Orion（arXiv:2603.06728）與 TB5 RDMA 論文（arXiv:2609.18066）：

1. **獨立顯卡 vs. 統一記憶體的勝負線**：
   * 顯存裝得下時，獨立顯卡（CUDA Tensor Core）算力完勝 M1–M4。
   * 一旦觸發 Offload（撐爆 VRAM 需回退 CPU/NVMe），大統一記憶體 Mac（64–128 GB）憑藉零拷貝與低功耗直接反超。
   * **Page Fault 警戒線**：絕不讓活躍訓練工作集超過實體統一記憶體的 **75%–80%**，否則觸發 macOS Memory Compressor 與 Swap 抖動，吞吐呈指數級雪崩。
2. **M1–M4 與 M5 是兩個世代的訓練機器**：
   * 訓練高度 Compute-bound。M1–M4 缺乏專用 GPU 張量單元；**M5（搭配 macOS 26.2+ Metal 4 Tensor Operations）** 在每顆 GPU 核心加入 Neural Accelerators，大矩陣乘（訓練 / Prefill）比 M4 直接提速 **3.3×–4.1×**。
3. **徹底避開 PyTorch MPS，鎖死原生 MLX**：
   * PyTorch MPS 轉換開銷大，實測 `bf16` 在部分場景甚至比 `fp32` 慢 **2.6×**；原生 **MLX** 支援統一記憶體零拷貝、`bf16` 與 `@mx.compile` 算子融合。
   * 使用 Muon 優化器時，正交化必須全程留在 Metal GPU（掉回 CPU/NumPy 會慢 **4.1×**）。
4. **M1 閒置 ANE（Neural Engine）的特殊性**：
   * M1 7 核 GPU 峰值僅 ~2.3 TFLOPS FP16，但 M1 16 核 ANE 標稱 11 TOPS（按 Orion 實測折算約 **~5.5 TFLOPS FP16**），功耗極低且不搶 GPU。
   * 但 ANE 依賴私有 API（`_ANEInMemoryModel`）、存在片上 SRAM 性能懸崖（例如 `SEQ=1024` 易掉速），且目前僅適用 **50M–600M** 極客實驗，非 1B+ 主力方案。
5. **macOS 磁碟與 `mmap` 陷阱**：
   * macOS 沒有 Linux `io_uring`，大檔 `mmap` 隨機查表會打爆 Wired Memory 甚至觸發 Watchdog Panic。
   * 內建 256 GB SSD 焊死主機板且壽命有限（~150 TBW）；當可用空間 < 15 GB 時，務必將模型權重與資料快取導向外接硬碟。

---

## 四、標準硬體分級表（本 Repo 全域統一編號）

### Tier 0：超低階筆電（基準實機：MacBook Air M1 8 GB / 7-core GPU）
* **可用資源**：8 GB 統一記憶體（安全上限 ~5.5 GB）、~1.5 TFLOPS 持續 FP16、256 GB 焊死 SSD（建議配外接硬碟放快取）。
* **方向一上限**：30M–80M（MLX GPU 5 分鐘架構實驗）或 50M–110M（ANE 實驗）。
* **方向二上限**：**0.5B–3B 4-bit QLoRA（SFT / OPD / 輕量 GRPO）**，2M–5M 高純度 Token 耗時約 2–6 小時。

### Tier 1A：單卡獨顯工作站（Linux + 12 GB VRAM + 64 GB DDR5 + 2 TB PCIe 4.0 NVMe）
* **可用資源**：~60 TFLOPS 持續 BF16、912 GB/s VRAM、65–80 GB/s RAM、150K+ IOPS NVMe（支援 `io_uring + O_DIRECT`）。
* **方向一上限**：150M–1.5B 常駐 VRAM 骨幹 + 選配 20B 4KiB 對齊 NVMe Engram（帶 8 GB Hot Cache + 16 GB RAM MemTable）。
* **方向二上限**：7B–8B 4-bit QLoRA（Unsloth / GRPO），VRAM 佔用 ~7.5 GB，GPU 利用率 75%–85%。

### Tier 1B：中階 Apple Silicon（Mac 16–32 GB，M2–M4 Pro/Max）
* **方向一上限**：16 GB 跑 ~160M、32 GB 跑 ~400M（原生 MLX + GPU Muon + 3:1 線性混合注意力）。
* **方向二上限**：3B–14B 4-bit QLoRA / DoRA / QAT / GRPO。

### Tier 2：高階統一記憶體 / 多機或雲端卡（Mac 64–128 GB M4 Max/M5 或 24 GB+ 獨顯）
* **方向一上限**：64 GB 跑 ~0.8B、128 GB 跑 ~1.5B（可將 20B 2-bit/BF16 Engram **直接常駐統一記憶體**，零 SSD 磨損）。
* **方向二上限**：14B–32B+ 全套後訓練；多台 TB5 Mac（macOS 26.2+）可用 `mlx.launch` + `JACCL` 做多鏈路 RDMA 數據並行微調。
