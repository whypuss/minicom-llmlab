# 手機端 512K–1M Flash KV 架構藍圖（Mobile-MSA2 v1）

本藍圖將 **MiniMax MSA2（`arXiv:2612.07395`）**、**MFlashKV（`arXiv:2612.09588`）**、**Gemma 4（`arXiv:2607.02770`）** 與 **Qwen3.5（3:1 Gated DeltaNet）** 的系統—模型協同設計，量身定製為 **「Apple M1 8GB Mac 本機純 MLX 訓練 → 聯發科天璣 9400（Dimensity 9400）Android 旗艦（UFS 4.0 原生 F2FS ＋ LPDDR5X-10667）」** 的端到端落地架構。

---

## 一、架構總覽：為什麼必須「混合注意力基座 ＋ 外掛蒸餾 ＋ 手機 Flash Pager」？

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. 模型計算層（2B–4B 4-bit 混合注意力基座，常駐手機 RAM ~1.3–2.2 GB）     │
│   • 75%–83% Local / Linear 層（Gated DeltaNet 或 1K 滑窗）：O(1) RAM     │
│   • 17%–25% Global 層（僅 4–6 層）：啟用 512K–1M 稀疏 Flash KV           │
│   • 天然 3–5 層 Lookahead 窗口：在跑中間 Local 層時，背景預取下個 Global 頁 │
├─────────────────────────────────────────────────────────────────────────┤
│ 2. 常駐 RAM 索引與熱緩存（總計 ≤ 300 MB，嚴防觸發 iOS Jetsam / Android LMK）│
│   • 釘選區（Pinned）：Attention Sink（16–32 tok）+ Local Window（1,024） │
│   • 壓縮頁索引表（.idx）：每 16 tokens 壓成 64-dim FP8 向量              │
│     → 1M Context × 6 Global 層 = 僅 24 MB RAM，微秒級全庫 Top-K 路由     │
│   • 固定上限 RAM LRU Hot Page Cache（128–256 MB）：攔截 55%–75% 相鄰重用 │
├─────────────────────────────────────────────────────────────────────────┤
│ 3. 手機 UFS 4.0 / Apple NVMe 持久化層（Append-only .kv4k，1M ≈ 1.5 GB）  │
│   • 嚴格 4,096 B（4KiB）物理頁對齊，每頁存 16 Tokens 壓縮 KV + scales     │
│   • iOS: fcntl(F_NOCACHE) + pread；Android: O_DIRECT + pread 執行緒池    │
│   • Chunked Prefill 一次入庫，跨會話載入 .idx (< 10 ms) 免重複 Prefill   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 二、精準 4KiB 物理頁二進位格式（`KVPage4K`）

以單一 Global Attention 層、`n_kv_heads = 2`、`head_dim = 128`（單 Token 維度 `2 × 128 = 256`）、採 **4-bit 塊量化（K 與 V 分存，每 Token 128 B K + 128 B V = 256 B；或 K=V 採 FP8 單向量 = 256 B）** 為例，**每 15–16 Tokens 精準塞進 1 個 4,096 Bytes 物理頁**：

```c
// 嚴格 4,096 Bytes（單個 Flash 4KiB 物理頁）對齊結構
// 滿足 Android/Linux O_DIRECT 與 iOS F_NOCACHE 的 4KiB 對齊要求
// 規格：每頁容納 15 Tokens（256-dim INT4 K + 256-dim INT4 V = 256 B/token）
//      外加每 Token FP16 量化 scales、頁內 64-dim INT8 摘要與校驗元數據
typedef struct __attribute__((aligned(4096))) {
    uint8_t  k_int4[15][128];   // 1,920 Bytes: 15 tokens × 256 dims × 4-bit (K)
    uint8_t  v_int4[15][128];   // 1,920 Bytes: 15 tokens × 256 dims × 4-bit (V)
    uint16_t k_scales[15][2];   //    60 Bytes: 每 token 2 個 KV head 的 FP16 scale
    uint16_t v_scales[15][2];   //    60 Bytes: 每 token 2 個 KV head 的 FP16 scale
    int8_t   page_summary[64];  //    64 Bytes: 供重載 .idx 用的 64-dim INT8 頁摘要
    float    summary_scale;     //     4 Bytes: 頁摘要反量化因子
    uint32_t page_id;           //     4 Bytes: 頁編號（單調遞增）
    uint32_t layer_id;          //     4 Bytes: 所屬 Global 層編號
    uint32_t token_start;       //     4 Bytes: 起始 Token 位置
    uint16_t valid_tokens;      //     2 Bytes: 實際有效 Token 數（1..15）
    uint16_t flags;             //     2 Bytes: 標記（如是否為 Sink 頁）
    uint32_t crc32;             //     4 Bytes: 頁完整性校驗
    uint8_t  reserved[48];      //    48 Bytes: 預留對齊補齊
} KVPage4K; // 1920 + 1920 + 60 + 60 + 64 + 4 + 4 + 4 + 4 + 2 + 2 + 4 + 48 = 精準 4,096 Bytes
```

> 若目標基座採 **Gemma 4 風格 `K = V` 共享向量**，同樣 4,096 B 頁可改存 **FP8 滿精度 15 Tokens**（零 4-bit 量化損失）或 **INT4 30 Tokens**（1M Context 硬碟佔用再砍半至 ~0.8 GB）。

---

## 三、外掛式 MSA2 Lookahead 自蒸餾數學（Phase 1 核心）

不需要從頭預訓練整個模型！凍結 2B–4B 混合基座的原始權重 $\theta_{\text{base}}$，僅在每個 Global 層 $g \in \{1, \dots, G\}$ 新增兩個超輕量模組（總參數量 **< 1%**）：

1. **頁摘要投影器（Page Summary Projector）**：
   對頁 $p$ 內的 15–16 個 Key 向量取均值池化並線性壓縮至 $d_{\text{idx}} = 64$ 維（存入 `.idx` 常駐 RAM）：
   $$s_{g,p} = \text{RMSNorm}\!\left(W_{\text{pool}}^{(g)} \cdot \frac{1}{|p|}\sum_{t \in p} K_{g,t}\right) \in \mathbb{R}^{64}$$

2. **跨層 Lookahead 路由器（Cross-Layer Lookahead Router）**：
   在第 $g$ 個 Global 層之前的第 $m$ 層（距離 2–4 層，預留給 UFS `pread` 預取）就用當時的隱狀態 $h_{m, t}$ 預測第 $g$ 層對各頁的相關分數：
   $$\hat{r}_{g,p}(t) = \frac{\left(W_{\text{look}}^{(g)} h_{m,t}\right)^\top s_{g,p}}{\sqrt{d_{\text{idx}}}}$$
   取分數最高的 $\text{Top-}K$ 頁（如 $K=32$）提交給背景執行緒池非同步 `pread`。

3. **三項聯合自蒸餾損失（Self-Distillation Loss）**：
   $$\mathcal{L} = \mathcal{L}_{\text{output}} + \lambda_1 \mathcal{L}_{\text{recall}} + \lambda_2 \mathcal{L}_{\text{lookahead}}$$
   * **$\mathcal{L}_{\text{output}}$**：稀疏 Top-K 頁 Attention 輸出與完整 Full Attention Teacher 輸出的 MSE / KL 散度。
   * **$\mathcal{L}_{\text{recall}}$**：最大化 Top-K 所選頁覆蓋的 Teacher 真實 Attention Mass（總機率質量目標 ≥ 90%）。
   * **$\mathcal{L}_{\text{lookahead}}$**：以 Teacher 計算出的「真實頁級 Attention 權重總和」當軟標籤，對 $\hat{r}_{g,p}(t)$ 算 KL 散度，教會提早 2–4 層的 Lookahead 頭精準命中。

---

## 四、天璣 9400 Android 端底層避坑紅線

| 面向 | 嚴禁做法 | 天璣 9400 正確做法 |
| :--- | :--- | :--- |
| **檔案落盤路徑** | 放在 `/sdcard/` 或 `/storage/emulated/0/`（走 Android FUSE，直接廢掉 `O_DIRECT` 且隨機讀慢 3–5 倍） | `adb` 壓測一律放 `/data/local/tmp`；App 一律放 `/data/user/0/<pkg>/files/kv_banks/`（直通 UFS 4.0 原生 F2FS），搭配 `O_DIRECT` + `fallocate` + `POSIX_FADV_DONTNEED` |
| **全大核 CPU 調度** | 讓 I/O 執行緒亂飄搶佔 `Cortex-X925 / X4` 大核快取 | 自動解析 `cpufreq`，用 `sched_setaffinity` 將 4 條 `pread` 執行緒鎖在 **4× Cortex-A720 (`cpu0..3`)**，把 `1×X925 + 3×X4` 100% 留給 KleidiAI `i8mm` / GPU 推論 |
| **KV 旋轉與索引** | 將 Post-RoPE $K$ 寫死進 `.kv4k`（導致多份記憶包無法拼接） | **Pre-RoPE 儲存 ＋ 推論期即時乘 `p-RoPE`**，並以 ARM64 NEON `SDOT` (`vdotq_s32`) 單趟掃描 64d INT8 `.idx`（1M Context 單層 ~0.10 ms） |
