# MiniCom LLM Lab (`minicom-llmlab`)

> **低階／受限硬體小型語言模型訓練知識庫、架構藍圖與實戰腳手架（持續更新）**
>
> 整合 2025–2026 前沿模型—存儲協同設計與極致省算力論文（MiniMax、DeepSeek、Google、Kimi、GLM、Meta FAIR、Anthropic、Hugging Face 及 Apple Silicon / MLX / ANE 生態），用**第一性原理算帳**過濾不切實際的方案，拆分為兩條清晰可落地的技術路線。

---

## 一鍵開工（不懂細節？直接複製貼給任何 AI／低階模型）

只要克隆本倉庫，把下面其中一段**直接複製貼給任何 AI Agent（哪怕是小參數／低階模型）**，它就會自動體檢硬體、檢查硬碟防爆盤，並按步驟完成操作：

### 想要「練出一個真正能用的小模型」（方向二：基座微調／蒸餾）
```text
請先閱讀本倉庫的 AGENTS.md，接著執行 python3 scripts/preflight_check.py 檢查這台機器的硬體與磁碟空間。
確認通過磁碟閘門後，嚴格依照 tracks/02-base-model-posttrain/RUNBOOK.md 從 Step 0 到 Step 6 逐步執行，每完成一步先向我回報該步驟的 Gate 驗收結果再進入下一步。
```

### 想要「從頭預訓練／驗證前沿省算力架構」（方向一：Muon / AttnRes / KDA / Engram / ANE）
```text
請先閱讀本倉庫的 AGENTS.md，接著執行 python3 scripts/preflight_check.py 檢查這台機器的硬體檔位與磁碟空間。
確認通過後，嚴格依照 tracks/01-from-scratch/RUNBOOK.md 選擇對應硬體的支線逐步執行，每完成一步先回報 Gate 驗收結果，遇到 OOM 或報錯直接按文內降檔表處理。
```

### 本機手動第一條指令
```bash
git clone https://github.com/whypuss/minicom-llmlab.git && cd minicom-llmlab && python3 scripts/preflight_check.py
```

---

## 核心定位：兩大主線導航

低階硬體（例如 **8 GB Apple Silicon 筆電**、**12 GB VRAM 單卡工作站**、**16–64 GB Mac**）做模型訓練，必須先誠實區分**「研究架構」**與**「產出能用的模型」**，切勿混為一談：

| 路線 | 目錄 | 核心目標 | 適合硬體門檻 | 實戰產出 |
| :--- | :--- | :--- | :--- | :--- |
| **方向一：從頭訓練**<br>*(From-Scratch)* | [`tracks/01-from-scratch/`](tracks/01-from-scratch/README.md) | 驗證前沿省算力架構（Muon、AttnRes/mHC、線性混合注意力、Engram 外置知識、Loop 循環深度、ANE 實驗） | **8 GB Mac**：30M–80M 玩具驗證<br>**12 GB GPU + 64 GB RAM + NVMe**：150M–1.5B + 20B Engram 實驗<br>**64–128 GB Mac**：0.8B–1.5B 純統一記憶體訓練 | 架構消融數據、Loss/BPB 曲線、自有迷你骨幹 |
| **方向二：用基座訓練**<br>*(Base-Model Post-Training)* | [`tracks/02-base-model-posttrain/`](tracks/02-base-model-posttrain/README.md) | **跳過昂貴預訓練**，把全部算力砸在源頭資料清洗、OPD 線上蒸餾、4-bit QLoRA、可驗證 RL（GRPO）與低遺忘持續學習 | **8 GB Mac（最低門檻即可！）**：0.5B–3B 4-bit MLX 微調<br>**12 GB GPU / 16–32 GB Mac**：7B–9B QLoRA / GRPO / QAT | **真正能用的專屬小模型**（幾小時內可出成品） |

> **一句話黃金法則**：
> * 如果你想在 **M1 8 GB 這類超低階硬體上練出「真正能用」的小模型** → 直接走 **[方向二：基座訓練](tracks/02-base-model-posttrain/README.md)**（Native MLX + 洗資料 + OPD 蒸餾 + 4-bit QLoRA）。
> * 如果你想驗證 **Muon / AttnRes / KDA / Engram / Loop / ANE** 等前沿省算力架構 → 走 **[方向一：從頭訓練](tracks/01-from-scratch/README.md)**，並嚴格按硬體分級縮放參數量（切忌在低階硬體硬扛 1B+ 預訓練或稠密 SSD Offload）。

---

## 硬體分級速查（先看你在哪一檔）

詳見 [`docs/hardware-audit-and-tiers.md`](docs/hardware-audit-and-tiers.md)。

| 硬體檔位 | 代表機型 | 方向一（從頭訓練安全上限） | 方向二（基座後訓練實用上限） | 關鍵避坑紅線 |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0**<br>超低階端側 | **M1/M2 MacBook Air 8 GB**（7–8 核 GPU，剩餘硬碟緊繃） | **30M–80M**（MLX GPU）<br>或 **50M–110M**（ANE 玩具實驗） | **0.5B–3B**（`mlx-lm-lora` / `mlx-tune` 4-bit QLoRA + OPD / GRPO） | 禁用 PyTorch MPS；工作集 ≤ 6 GB；嚴禁 SSD 訓練（會寫穿焊死 SSD）；快取導向外接碟 |
| **Tier 1A**<br>主流單卡 PC | **Linux + 12 GB VRAM**（RTX 3080 Ti/4070）+ 64 GB RAM + PCIe 4.0 NVMe | **150M–1.5B** 骨幹（+ 選配 **20B 4KiB NVMe Engram** 與 RAM 寫回緩衝） | **7B–8B**（QLoRA + Unsloth / GRPO）；全參需 CPU Offload | 嚴禁 7B 稠密權重直接放 SSD（GPU 利用率 < 3% 且寫報廢 SSD）；NVMe 查表必須 `O_DIRECT + io_uring` 避開 `mmap` |
| **Tier 1B**<br>中階統一記憶體 | **Mac 16–32 GB**（M2–M4 Pro/Max） | **160M–400M**（原生 MLX + GPU Muon） | **3B–14B**（4-bit QLoRA / QAT / GRPO） | Muon 正交化必須全留 Metal GPU（掉回 CPU 慢 4.1×）；活躍記憶體 ≤ 75–80% |
| **Tier 2**<br>高階統一記憶體 / 工作站 | **Mac 64–128 GB（M4 Max / M5）** 或 **24 GB+ VRAM / 雲端租卡** | **0.8B–1.5B**（+ 20B 量化 Engram **直接常駐統一記憶體**，免碰 SSD） | **14B–32B+** 全套 SFT / OPD / GRPO / QAT；多機 M5 可走 TB5 JACCL RDMA | M5（Metal 4 Tensor）計算受限階段比 M4 快 3.3–4.1×，性價比最高 |

---

## 倉庫結構

```text
minicom-llmlab/
├── AGENTS.md                              # 【AI Agent / 低階模型唯一入口】強制體檢、路由與硬性安全護欄
├── README.md                              # 總覽與兩大主線導航
├── CHANGELOG.md                           # 持續更新日誌
├── CONTRIBUTING.md                        # 如何持續維護與新增論文/實驗的 SOP
├── scripts/
│   └── preflight_check.py                 # Step 0 自動硬體分級與磁碟安全閘門體檢腳本
├── docs/
│   ├── hardware-audit-and-tiers.md        # 硬體第一性原理審計（VRAM/統一記憶體/NVMe/M1-M5/ANE）
│   ├── papers-and-repos-registry.md       # 2025–2026 前沿論文與開源項目總表（含 Hugging Face 優化手冊）
│   ├── datasets-registry.md               # 常用開源數據集總表（按雙主線與硬體檔位分級，附串流範本）
│   └── decision-matrix.md                 # 全技術 ROI 排序與「該不該用」紅線表
├── tracks/
│   ├── 01-from-scratch/                   # 【方向一】從頭預訓練 & 架構實驗室
│   │   ├── RUNBOOK.md                     # 【零歧義逐步操作手冊】每步含指令、Gate 與故障降檔表
│   │   ├── README.md                      # 從頭訓練路線圖與分級指南
│   │   ├── docs/
│   │   │   ├── architecture-blueprint.md  # Hybrid-Mem-SLM + Kimi/GLM/Meta/ANE 架構整合藍圖
│   │   │   └── validation-sop.md          # Phase 0–3 漸進式驗證 SOP
│   │   ├── configs/                       # Tier 0 / Tier 1 / Tier 2 預設規格檔
│   │   ├── scripts/
│   │   │   ├── hardware_budget_calc.py    # 顯存/記憶體/IOPS/TBW/訓練時間第一性原理試算器
│   │   │   └── benchmark_fio_phase0.sh    # Linux NVMe Phase 0 裸盤壓測腳本
│   │   └── src/
│   │       └── minimal_prototype.py       # 輕量參考原型（Block AttnRes + K=V + Per-Head Muon + Toy Engram）
│   └── 02-base-model-posttrain/           # 【方向二】基於開源基座的實用後訓練
│       ├── RUNBOOK.md                     # 【零歧義逐步操作手冊】Step 0 -> Step 6 含 Gate 與 OOM 降檔表
│       ├── README.md                      # 基座後訓練全流程手冊（8 GB Mac 即可出成品）
│       ├── docs/
│       │   ├── opd-and-data-pipeline.md   # Anthropic 洗資料原則 + Meta/GLM OPD 線上蒸餾 + GRPO
│       │   ├── apple-silicon-mlx-guide.md # Apple Silicon 原生 MLX / mlx-lm-lora / mlx-tune 實戰指南
│       │   └── continual-learning-and-inference.md # TF-IDF 稀疏記憶微調、簡化 SLEEP 與 TurboQuant 推論
│       ├── configs/                       # M1 8 GB 安全 QLoRA 與 GRPO 設定檔
│       └── scripts/
│           ├── setup_external_cache.sh    # 外接硬碟 HF/MLX 快取導向工具（解決內建空間不足）
│           ├── prepare_hf_dataset.py      # 安全串流抽樣並轉成 MLX Chat JSONL 膠水腳本
│           ├── filter_dataset.py          # JSONL 資料清洗、去重與低質過濾腳本
│           └── eval_before_after.py       # 訓練前後並排盲測評測腳本
└── experiments/
    ├── README.md                          # 實驗紀錄索引
    └── TEMPLATE.md                        # 標準實驗紀錄模板（硬體、記憶體、tok/s、Loss/BPB）
```

---

## 快速開始（人類與低階 AI 模型通用）

0. **第一步（強制自動體檢）**：自動偵測硬體檔位（Tier）、磁碟空間與安全上限：
   ```bash
   python3 scripts/preflight_check.py
   ```
   > **交給 AI Agent／低階模型操作時**：請直接讓它先讀 [`AGENTS.md`](AGENTS.md)，再依體檢結果進入對應的 `RUNBOOK.md` 逐步執行。
1. **想練出「真正能用」的小模型（方向二）**：直接照 [`tracks/02-base-model-posttrain/RUNBOOK.md`](tracks/02-base-model-posttrain/RUNBOOK.md) 跑 Step 0 → Step 6（串流抽樣 → 清洗 → 20 步煙霧測試 → 4-bit QLoRA → 前後盲測評測）。
2. **想做從頭預訓練／架構對照（方向一）**：直接照 [`tracks/01-from-scratch/RUNBOOK.md`](tracks/01-from-scratch/RUNBOOK.md) 選擇 Apple Silicon MLX 或 Linux NVMe 支線。
3. **預算試算（不需任何第三方套件）**：
   ```bash
   python3 tracks/01-from-scratch/scripts/hardware_budget_calc.py --preset all
   ```
4. **持續更新本倉庫**：見 [`CONTRIBUTING.md`](CONTRIBUTING.md)。
