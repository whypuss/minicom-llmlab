# 方向一架構藍圖：極致省算力 + 算記分離小模型（Hybrid-Mem-SLM v1）

本藍圖融合 **MiniMax（MSA2 / MFlashKV）**、**DeepSeek（mHC / Engram / V4.1）**、**Google（Gemma 4 / Nested Learning / SLEEP）**、**Kimi（Per-Head Muon / Block AttnRes / KDA）**、**GLM（Muon Split / Loop Continued Training）**、**Meta FAIR（TF-IDF Sparse Memory Finetuning）** 與 **Apple Silicon（MLX / ANE Orion）** 的核心設計。

---

## 一、核心設計哲學：把「算力」「知識」「更新頻率」徹底解耦

傳統低階硬體從頭訓練失敗的根源，是把**邏輯推理**與**死記硬背**塞進同一個稠密矩陣，且每一步都全量同步更新所有參數。本架構用四個正交模組拆解這個瓶頸：

### 模組 1：高智商密度計算骨幹（常駐 L0 VRAM / 統一記憶體核心區）
* **優化器換血 — Per-Head Muon + MuonClip（Kimi K2/K3 + GLM-5）**：
  * 對所有 2D 線性層採用 Muon（Newton-Schulz 正交化），且對 Attention Q/K/V **按 Head 維度切分後逐頭正交化**（Per-Head Muon / Muon Split），搭配 QK-Clip 抑制注意力 Logit 爆炸。
  * **實測收益**：收斂算力省 **40%–50%**，優化器狀態記憶體較 AdamW **直接減半**。
  * **Apple Silicon 紅線**：正交化必須 100% 留在 Metal GPU（參考 `reowens/autoresearch-mlx` 或 `matt-k-wong/autoresearch_mlx_mkw`），掉回 CPU/NumPy 會慢 **4.1×**。
* **深度殘差增強 — Block AttnRes（Kimi K3）或 mHC（DeepSeek-V4）二選一**：
  * **Block AttnRes**（推薦優先）：把網路深度視為序列，每層用輕量 Softmax Attention 動態檢索前面各層的輸出，消除 PreNorm dilution；實作僅數十行，對 24–32 層小模型額外開銷幾乎可忽略。
  * **mHC（$n=4$ 寬殘差流形）**：透過 Sinkhorn-Knopp 將 $4\times 4$ 殘差矩陣投影至雙隨機流形，僅增 ~6.7% 訓練時間即可顯著拉升小骨幹推理深度。
* **極致瘦身注意力 — 按序列長度二選一**：
  * **短至中序列（≤ 16K）→ Google Gemma 4 配方**：`5:1` 局部滑動窗口（1,024 tokens）對全局注意力 + 全局層 `K = V` 單向量複用 + `p-RoPE`（$p=0.25$），搭配 FlashAttention / Gradient Checkpointing，激活顯存再降 35%–45%。
  * **長序列訓練（32K–128K）→ Kimi Linear（KDA 3:1）**：每 3 層帶細粒度通道遺忘門的線性注意力（KDA / Gated DeltaNet）配 1 層全局注意力，長序列注意力 FLOPs 降為線性、KV 顯存砍 75%。

---

### 模組 2：外置靜態知識庫 — 4KiB 頁對齊 Engram（DeepSeek + MiniMax）

將靜態事實、專有名詞與詞彙組合從 FFN 剝離到超大 N-gram 查表（部署於第 2 層與第 14 層左右），透過上下文感知門控融合進殘差流：
$$\alpha_t = \sigma\!\left(\frac{\text{RMSNorm}(h_t)^\top \text{RMSNorm}(W_K e_t)}{\sqrt{d}}\right)$$
卷積/融合投影權重採用**零初始化**，並施加 **10%–15% Embedding Dropout** 防止小骨幹變「懶」（Shortcut Learning）。

#### 關鍵硬體適配（按平台分流）
1. **Linux + 12 GB VRAM + NVMe（Tier 1A）**：
   * 直接搬運原論文 320 B 單頭向量放 SSD 會導致 92.2% 讀放大。
   * 改採 **MiniMax 4KiB 物理頁 1:1 對齊**：將每層 Engram 收斂為 $H=2$ 個寬頭、每頭 $d_h=1024$（BF16 = 2,048 B），把「BF16 權重 + 8-bit 塊量化 Lazy Adam 動量 + 步數版本號」打包成精準 **4,096 Bytes**，讓讀放大率等於 **1.0×**：

```c
// 嚴格 4,096 Bytes（單個 NVMe 4KiB 物理頁）對齊結構
// 滿足 Linux O_DIRECT（緩衝位址、偏移量、長度皆為 4,096 B 整數倍）
// 維度與塊大小完全整除：1,024 維 ÷ 32 塊 = 每塊 32 元素；adam_v 採 4-bit 塊量化（2 值/byte）
typedef struct __attribute__((aligned(4096))) {
    uint16_t weight_bf16[1024];      // 2,048 Bytes: 前向查表向量 (BF16, 1,024 維)
    int8_t   adam_m_int8[1024];      // 1,024 Bytes: 8-bit 塊量化一階動量 (1,024 維)
    uint8_t  adam_v_uint4[512];      //   512 Bytes: 4-bit 塊量化二階動量 (1,024 維, 2 個 4-bit/byte)
    float    m_scales[32];           //   128 Bytes: 一階動量反量化縮放因子 (32 塊 × 32 維)
    float    v_scales[32];           //   128 Bytes: 二階動量反量化縮放因子 (32 塊 × 32 維)
    uint32_t step_version;           //     4 Bytes: 最後更新步數（Lazy Adam 衰減 dt 用）
    uint32_t update_count;           //     4 Bytes: 槽位累計更新次數（Adam Bias Correction 用）
    uint32_t access_freq;            //     4 Bytes: 訪問計數（L1 Hot Cache 晉升決策）
    uint32_t crc32;                  //     4 Bytes: 頁校驗和
    uint8_t  reserved[240];          //   240 Bytes: 預留擴展 / 對齊補齊
} EngramPage4K; // 2048 + 1024 + 512 + 128 + 128 + 16 + 240 = 精準 4,096 Bytes
```

   * **嚴禁 `mmap`**：必須使用 Linux `io_uring + O_DIRECT`，並預先 `fallocate` 連續空間或掛載 Raw Block Device，預留 15%–20% SSD Over-Provisioning。
2. **大統一記憶體 Apple Silicon（Tier 2：64–128 GB Mac）**：
   * **完全不需要碰 SSD！** 訓練期將活躍 Engram 表控制在統一記憶體預算內（例如 64 GB 機型放 2B–4B BF16 槽位 + 優化器狀態，約 12–24 GB）；**推論期**再壓縮為 20B 2-bit（約 5.5 GB）全量常駐統一記憶體池，零 SSD 寫入損耗（總工作集嚴守 ≤ 75–80% 實體記憶體）。
3. **超低階 8 GB Mac（Tier 0）**：
   * 僅將規模縮為純記憶體 **100M–200M 玩具表（< 400 MB）** 驗證演算法邏輯，**禁止對內建焊死 SSD 做 NVMe Offload**。

---

### 模組 3：LSM-Tree RAM 寫回緩衝與分頻沖刷（Google Nested Learning / SLEEP + Meta TF-IDF）

解決 SSD 寫穿（TBW 災難）的核心機制：
1. **確定性第 0 層前預取**：Engram 索引完全由輸入 Token ID 決定（不像 MoE 要等上一層算完），可在上一個 Batch 反向傳播時，背景非同步向 NVMe 預取下一個 Batch 缺失的長尾 4KiB 頁。
2. **L1 RAM 防彈盾**：
   * **Hot LRU Cache（8 GB）**：吸收 Zipf 長尾分佈下 75%–85% 的高頻 N-gram（Top-100K 超高頻槽位永久釘選）。
   * **Write-Back MemTable（16 GB）**：反向傳播時**全程零 SSD 寫入**！稀疏梯度回傳 RAM，以 DeepSeek 配方（$5\times$ 學習率、零權重衰減、Lazy Adam $\Delta t = t_{\text{now}} - t_{\text{last}}$ 偏差修正）在 RAM 就地更新。
3. **低頻沖刷（Periodic Flush）與存儲佈局避坑**：
   * **關鍵存儲現實**：2,000 萬頁（80 GB）中散落 200 萬個髒頁（8 GB），平均每兩個髒頁間隔 ~40 KiB。**若採原地覆寫（In-place update），僅將髒頁按 LBA 排序並不會變成 1 MiB 順序寫，本質仍是 200 萬次 4KiB 隨機寫**（會觸發消費級 TLC 高 WAF 2.5–4×）。
   * **真正取得順序寫吞吐的做法**：底層必須採 **Append-only WAL / SSTable + 記憶體頁表映射（`slot_id -> physical_page`）+ 背景低頻 Compaction**；若原型期暫用原地寫回，必須提高 Flush 間隔（如 $K = 512\text{–}1024$）並依實盤 4KiB 隨機寫 IOPS 估算停頓時間。
4. **持續學習加速補丁（Meta TF-IDF Sparse Memory Finetuning）**：在持續注入新領域知識時，僅對「當前 Batch 高頻、背景語料低頻」的 Top-$t$ 槽位放行梯度，其餘 `stop_gradient`——免 Data Replay、遺忘率從 89% 壓至 11%，且將 NVMe 寫入量再降 80%+。

---

### 模組 4：二階段深度放大 — GLM-5.4 Loop Continued Training（選配）

* **時機**：不要從頭訓 Loop Transformer（同算力常輸給標準 Transformer）。先將基礎骨幹訓至收斂，再用最後 **~10% 算力預算**把中間層（如 24 層中的第 9–18 層）改造成循環跑 2 遍的 Loop 層。
* **三大防崩潰必備設計**：
  1. **Per-token / Per-pass 動態寫入門控**：防止第二輪循環激活值爆炸。
  2. **KV 複用 + 128 Token 短滑窗**：第二輪複用第一輪 KV，避免 KV 翻倍。
  3. **稀疏索引零開銷複用**：第二輪複用第一輪已選塊索引。
* **權衡**：零新增參數即可拉高推理深度，但推論計算量會變慢（容易過度思考），須視部署延遲需求取捨。

---

### 模組 5：Apple Silicon 實驗性支線 — 閒置 ANE 零 GPU 訓練（Orion / `autoresearch-ANE`）

* 針對 **M1–M4** 平台，平時閒置的 Neural Engine（ANE）可透過私有 API（`_ANEInMemoryModel`）與 MIL 中間語言直接執行前後向訓練（例如 `ncdrone/autoresearch-ANE` 用 IOSurface 打包權重直接 `memcpy`，67.6M GPT 達 ~99 ms/step，且與 GPU 並行不互搶）。
* **特別對 M1 7 核 GPU 機種**：M1 16 核 ANE 理論 FP16（~5.5 TFLOPS）高於 7 核 GPU（~2.3 TFLOPS）且極低功耗；但受限於 SRAM 懸崖與私有 API 穩定性，僅定位於 **50M–110M 級極客實驗**。

---

## 二、12 GB VRAM 單卡工作站精算對照表（Micro-batch = 4,096 Tokens）

| 指標 | 傳統 7B 稠密 + NVMe Offload | 7B + 4-bit QLoRA（方向二基線） | 1.5B 骨幹 + 20B NVMe Engram（方向一） |
| :--- | :--- | :--- | :--- |
| **VRAM 佔用** | ~10.5 GB | ~7.5 GB | ~10.2 GB（BF16 + 梯度 + Muon + 激活） |
| **Host RAM 佔用** | 16–32 GB | ~4 GB | ~28 GB（8 GB Cache + 16 GB MemTable + 4 GB 緩衝） |
| **NVMe 磁盤佔用** | ~112 GB | 0 GB | ~80 GB（2,000 萬個 4KiB 頁） |
| **每步 NVMe 讀** | ~112 GB（40–55 秒） | 0 | ~12–16 MB（22–27 ms @ 150K IOPS） |
| **每步 GPU 計算** | ~2.87 秒 | ~2.6 秒 | ~615 ms（計算窗口 > I/O 22 倍） |
| **預估 GPU 利用率** | **< 3%（崩潰）** | 75%–85% | **80%–90%**（讀延遲 100% 隱藏） |
| **每步攤薄寫入** | ~100,000 MB/step | 0 MB/step | ~31 MB/step（每 256 步沖刷 8 GB） |
| **10 萬步累計 TBW** | **~10,000 TBW（報廢 8 塊盤）** | 0 TBW | **~3.1 TBW**（僅佔 1,200 TBW 壽命 0.26%） |
