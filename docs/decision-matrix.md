# 全技術 ROI 排序與決策矩陣

本表將 2025–2026 年整合自 **MiniMax、DeepSeek、Google、Kimi、GLM、Meta FAIR、Anthropic 與 Apple Silicon 生態** 的全部核心技術，依「省算力幅度 ÷ 工程實作難度」與適用路線整理，作為選型與避坑的唯一準則。

---

## 一、優先級 ROI 總表

| 優先級 | 技術模組 | 來源機構 | 適用方向 | 核心收益 | 在 Tier 0 (M1 8 GB) | 在 Tier 1/2 (12 GB GPU / 32–128 GB Mac) |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **P0（必做）** | **源頭資料清洗（濾除 1–3% 垃圾/毒數據）** | Anthropic (2026.12) | 方向一 / 二 | 零額外 GPU 算力，避免後期花 10× 算力洗不乾淨的頑固偏差 | **直接落地** | **直接落地** |
| **P0（必做）** | **放棄從頭預訓練 → 精選語料 + OPD 線上蒸餾** | Meta MobileLLM-R1/R2 + GLM-5 + Anthropic | 方向二（核心） | 所需 Token 數縮減 **5×–8×**；後訓練與可驗證 RL 才是能力躍升主力 | **直接落地**（搭配 1B–3B 4-bit QLoRA） | **直接落地**（7B–14B） |
| **P0（必做）** | **原生 MLX 訓練棧（徹底棄用 PyTorch MPS）** | Apple / MLX 社區 | 方向一 / 二（Mac） | 避開 MPS `bf16` 慢 2.6× 陷阱，吃滿統一記憶體零拷貝與 `@mx.compile` | **強制採用**（`mlx-lm-lora` / `mlx-tune`） | **強制採用** |
| **P0（必做）** | **Per-Head Muon + MuonClip / Muon Split** | Kimi K2/K3 + GLM-5 | 方向一（+ 方向二小全參） | 同精度收斂算力省 **~40%–50%**，優化器記憶體**減半** | 僅限 30M–80M 預訓練或 0.5B–1B 微調（須全跑 Metal GPU） | **直接替換 AdamW** |
| **P1（高性價比）** | **Block AttnRes 或 DeepSeek mHC（二選一）** | Kimi K3 / DeepSeek-V4 | 方向一 | 幾乎零額外 FLOPs/參數，消除深層特徵稀釋、拉升小骨幹上限 | 30M–80M A/B 實驗 | 150M–1.5B 骨幹標配 |
| **P1（長文本）** | **KDA 3:1 線性混合注意力 或 Gemma 4 5:1 + K=V** | Kimi Linear / Google Gemma 4 | 方向一 | 長序列訓練算力降為線性、KV 砍 37.5%–75% | 30M–80M 實驗（MLX 版 `Gated DeltaNet`） | 150M–1.5B 長文本骨幹標配 |
| **P1（推論/微調）** | **4-bit QLoRA / QAT + 可驗證 RL（GRPO/Dr.GRPO）** | `mlx-lm-lora` / Anthropic / Gemma 4 | 方向二 | 8 GB 統一記憶體可微調 1B–3B；可驗證代碼/數學沙盒低成本拉高推理力 | **主力實戰方案** | **主力實戰方案** |
| **P2（知識擴容）** | **Engram（4KiB 頁對齊）+ RAM 寫回緩衝 + TF-IDF 稀疏微調** | DeepSeek + MiniMax + Meta FAIR | 方向一 + 持續學習 | 算記分離；持續學習遺忘率從 89% → 11%，NVMe 寫入降 3,000×+（加 TF-IDF 再降 80%+） | **不建議碰 SSD**（僅做 100M 純 RAM 玩具） | **Linux 12 GB GPU + NVMe** 走 `io_uring + O_DIRECT`；**64–128 GB Mac** 直接全駐統一記憶體 |
| **P2（進階二階段）** | **Loop Continued Training（+10% 算力）** | GLM-5.4 | 方向一 / 二 | 標準模型收斂後，中間層加門控循環跑 2 遍，零新增參數提推理深度 | 僅限 0.5B 以下實驗（推論變慢 2×） | 1.5B–3B 二階段提分實驗 |
| **P2（長文推論）** | **TurboQuant（免重訓 3-bit KV 壓縮）** | Google (ICLR 2026) | 方向二推論 | 免重訓將 KV Cache 壓縮約 6 倍（依賴底層 Kernel 品質） | 視開源 MLX/CUDA Kernel 成熟度引入 | 128K–256K 端側推論 |
| **P3（極客研究）** | **ANE 逆向訓練（Orion / `autoresearch-ANE`）** | 社區逆向研究 | 方向一（Mac 專用） | 壓榨閒置 NPU、極低功耗（M1 ANE 理論 FP16 反而高於 7 核 GPU） | **可玩 50M–110M 玩具**（非實用工具） | 僅作底層研究；主力留 MLX GPU |
| **明確淘汰** | **稠密全參 NVMe Offload（ZeRO-Infinity 單機小模型）** | 傳統方案 | 兩者皆否 | GPU 利用率 < 3%，一萬步寫穿消費級 SSD | **嚴禁** | **嚴禁** |
| **暫不建議** | **MFlashKV RDMA 內核模組 / Fast BLT / 完整 SLEEP 做夢 RL** | MiniMax / Meta / Google | 暫緩 | 高度綁定企業級集群、無開源實作或生態難複用 | **僅吸收思想**（4KiB 對齊、定期 LoRA Merge 複習） | **僅吸收思想** |

---

## 二、快速決策樹：我該選哪條路？

```text
你的目標是什麼？
│
├─▶ 「我想在本地練出一個真正能用的專屬小模型（對話 / 代碼 / 領域問答）」
│      └─▶ 走【方向二：tracks/02-base-model-posttrain/】
│            ├─ 8 GB Mac      → 1B–3B 4-bit + MLX (mlx-lm-lora / mlx-tune) + OPD 蒸餾 + 洗資料
│            ├─ 12 GB GPU PC  → 7B–8B 4-bit QLoRA + Unsloth + OPD / GRPO
│            └─ 32–128 GB Mac → 7B–32B MLX QLoRA / QAT / GRPO（多機 M5 可加 TB5 JACCL）
│
└─▶ 「我想從頭訓模型、驗證前沿省算力論文（Muon / AttnRes / KDA / Engram / Loop / ANE）」
       └─▶ 走【方向一：tracks/01-from-scratch/】
             ├─ 8 GB Mac      → 30M–80M MLX GPU 對照實驗（或 50M–110M ANE 玩具），切勿硬訓 1B+
             ├─ 12 GB GPU PC  → Phase 0 fio 壓測 → 150M A/B → 1.5B 骨幹 + 20B NVMe Engram
             └─ 64–128 GB Mac → 0.8B–1.5B 純統一記憶體訓練（Engram 免碰 SSD）
```
