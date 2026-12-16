# 方向二：用基座訓練（Base-Model Post-Training, OPD & Continual Learning）

> **核心定位**：如果你在 **M1 8 GB MacBook Air**、**16–32 GB Mac** 或 **12 GB 單卡 PC** 上的目標是練出一個**「真正能用在日常/代碼/專屬領域的小模型」**，這是**唯一務實且高 ROI 的主線**。

---

## 一、為什麼低階硬體必須走方向二？（三大論文共識）

1. **Anthropic (2026.12)**：2026 年以來預訓練 Loss 與真實任務能力（ECI/AECI）的對應已明顯鬆動，能力飛躍幾乎全部來自**高質量後訓練與可驗證獎勵 RL**；且在源頭洗掉 **0.15%–3%** 的低質/高風險數據，比事後花 10× 算力做對齊划算得多。
2. **Meta FAIR MobileLLM-R1/R2 & GLM-5**：與其硬嗑萬億預訓練 Token，不如拿**高密度精選語料 + 強教師模型做 On-Policy 知識蒸餾（OPD）**，所需總 Token 數直接砍 **5×–8×**。
3. **Apple Silicon MLX 生態（2026）**：`mlx-lm-lora` 與 `mlx-tune` 已經能讓 **1B–3B 4-bit 基座** 在 **8 GB 統一記憶體** 內於 **2–6 小時** 完成高品質 QLoRA / OPD / GRPO 微調，全程零 SSD 磨損。

---

## 二、按硬體分級的建議基座與方法

| 硬體檔位 | 建議基座規模 | 推薦框架 | 推薦方法組合 | 預估時間（2M–5M 精選 Token） |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0：M1/M2 8 GB Mac** | **0.5B–3B**（4-bit 量化基座，優先 1B–1.5B） | `mlx-lm-lora` 或 `mlx-tune`（**純 MLX，禁用 MPS**） | 源頭洗資料 + 教師模型 OPD 採樣 + 4-bit QLoRA（SFT / DPO / 輕量 GRPO） | **2–6 小時**（工作集嚴控 ≤ 5.5 GB） |
| **Tier 1A：12 GB VRAM PC** | **7B–8B**（NF4 量化基座） | Unsloth / PyTorch CUDA | 4-bit QLoRA / DoRA + Gradient Checkpointing + OPD / GRPO | **30–90 分鐘**（VRAM ~7.5 GB） |
| **Tier 1B：Mac 16–32 GB** | **3B–14B**（4-bit / 6-bit 基座） | `mlx-lm-lora` | QLoRA / DoRA + QAT（量化感知訓練）+ GRPO / Dr.GRPO | **1–4 小時** |
| **Tier 2：Mac 64–128 GB / 多機 M5** | **14B–32B+** | `mlx-lm-lora` + `mlx.launch` (TB5 `JACCL` RDMA) | 完整多階段 OPD + On-Policy 跨階段蒸餾 + GRPO + QAT | 依規模而定 |

---

## 三、本目錄檔案索引

* **一步步操作手冊（低階模型／新手直接從這裡開始）**：
  * [`RUNBOOK.md`](RUNBOOK.md) — Step 0 體檢 → 抽樣 → 清洗 → 20 步煙霧測試 → QLoRA/GRPO → 前後評測零歧義手冊（含 OOM/NaN 自動降檔表）
* **實戰文件與資源**：
  * [`docs/opd-and-data-pipeline.md`](docs/opd-and-data-pipeline.md) — Anthropic 資料清洗規則 + Meta/GLM OPD 線上蒸餾 + 可驗證 RL（GRPO）管線
  * [`docs/apple-silicon-mlx-guide.md`](docs/apple-silicon-mlx-guide.md) — Apple Silicon 原生 MLX 安裝、避坑、`mlx-lm-lora` / `mlx-tune` 命令模板與 TB5 RDMA 說明
  * [`docs/continual-learning-and-inference.md`](docs/continual-learning-and-inference.md) — Meta TF-IDF 稀疏記憶微調、簡化版 SLEEP 離線鞏固、GLM-5.4 Loop 二階段微調與 TurboQuant 長上下文推論
  * [`docs/vlm-posttrain-and-autoresearch.md`](docs/vlm-posttrain-and-autoresearch.md) — M1 8 GB `mlx-vlm` 4-bit VLM 訓練、抗遺忘紅線與 `autoresearch` 雙軌 Keep/Revert 閘門實戰
  * [`docs/mobile-export-and-deploy.md`](docs/mobile-export-and-deploy.md) — 手機端 FP16 融合 → GGUF (`Q4_K_M`) / MNN 匯出與 Android 天璣 9400 `llama.cpp + libmtmd` 真機部署避坑指南
  * [`../../docs/datasets-registry.md`](../../docs/datasets-registry.md) — 後訓練常用數據集清單（SmolTalk / SmolTalk2、OpenR1-Math、Mixture-of-Thoughts、UltraFeedback、GSM8K / CodeForces、FineVision）
* **預設安全設定檔**：
  * [`configs/mlx_m1_8gb_qlora.yaml`](configs/mlx_m1_8gb_qlora.yaml) — 專為 M1 8 GB 調優的 4-bit QLoRA 安全設定
  * [`configs/mlx_m1_8gb_grpo.yaml`](configs/mlx_m1_8gb_grpo.yaml) — 專為 0.5B–1.5B 可驗證推理任務設計的輕量 GRPO 設定
* **開箱即用工具**：
  * [`scripts/setup_external_cache.sh`](scripts/setup_external_cache.sh) — 將 `HF_HOME` / MLX 快取安全導向外接硬碟（解決內建磁碟不足 < 10 GiB 問題）
  * [`scripts/filter_dataset.py`](scripts/filter_dataset.py) — JSONL 訓練資料去重、長度檢查、垃圾/拒答過濾與品質統計腳本
  * [`scripts/autoresearch_gate.py`](scripts/autoresearch_gate.py) — 雙軌防遺忘自動 Keep / Revert 實驗閘門（Before 盲測 → 限時微調 → After 驗收與自動回退）

---

## 四、標準 4 步出成品工作流（以 M1 8 GB 為例）

1. **步驟 1 — 確保磁碟空間與快取路由**：
   內建磁碟若低於 15–20 GB，先掛載外接硬碟並載入環境變數：
   ```bash
   source tracks/02-base-model-posttrain/scripts/setup_external_cache.sh /Volumes/YourExternalSSD
   ```
2. **步驟 2 — 準備並清洗高密度資料（最重要的一步）**：
   用強教師模型（雲端 API 或大模型）針對目標領域產出 2,000–10,000 筆高品質樣本，執行清洗與去重：
   ```bash
   python3 tracks/02-base-model-posttrain/scripts/filter_dataset.py \
     --input raw_data.jsonl \
     --output-dir ./data/clean_sft
   ```
3. **步驟 3 — 原生 MLX 4-bit QLoRA / OPD / GRPO 訓練**：
   依 [`docs/apple-silicon-mlx-guide.md`](docs/apple-silicon-mlx-guide.md) 執行 `mlx-lm-lora` 或 `mlx-tune`，全程監控 `Activity Monitor` 記憶體壓力保持綠燈（≤ 5.5–6 GB）。
4. **步驟 4 — 合併 / QAT 匯出與評測記錄**：
   匯出為 MLX 4-bit 或 GGUF 格式，在保留測試集驗證效果，並將結果記進 [`../../experiments/TEMPLATE.md`](../../experiments/TEMPLATE.md)。
