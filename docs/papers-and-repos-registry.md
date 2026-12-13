# 前沿論文與開源項目總表（2025–2026，持續更新）

> 本表彙整本倉庫所有引用之論文與開源實作，按機構與生態分類。未來每當有新論文或新工具發布，依 [`../CONTRIBUTING.md`](../CONTRIBUTING.md) 直接追加於此並標註適用路線（`方向一` / `方向二`）。

---

## 一、核心論文庫

### 1. MiniMax（模型—存儲協同設計）
| 論文 / 專案 | ID / 日期 | 核心突破 | 適用方向 | 工程審計與限制 |
| :--- | :--- | :--- | :---: | :--- |
| **MiniMax-M4** | `arXiv:2612.11484` (2026.12) | 2.74T/66B 原生多模態 MoE，受限算力硬體感知設計，「先擴展再收斂」多集群專家 RL | 參考架構 | 旗艦級規模；主要借鑑系統協同設計思想 |
| **MSA2** | `arXiv:2612.07395` (2026.12) | 128Q 共享 1KV（256 維 FP8）、16 Token = **4KiB** 物理頁對齊、2-Layer Lookahead + Softmax Pool/FP4 14× 索引壓縮 | 方向一 | 未經協同訓練直接套用 2-Layer Lookahead 會掉點；4KiB 頁對齊思想極具通用性 |
| **MFlashKV** | `arXiv:2612.09588` (2026.12, MIT) | 繞過 CPU 的 GPU 直連遠端 NVMe I/O（`mflashkv_target.ko`），高併發推論逼近全 HBM | 方向一（思想） | 綁定企業 RDMA；單機改用 Linux `io_uring + O_DIRECT`；未披露長期 SSD DWPD 壽命 |

### 2. DeepSeek（算記分離與寬殘差流形）
| 論文 / 專案 | ID / 日期 | 核心突破 | 適用方向 | 工程審計與限制 |
| :--- | :--- | :--- | :---: | :--- |
| **mHC** | `arXiv:2512.24880` (2025.12) | $n=4$ 寬殘差流 + Sinkhorn-Knopp 雙隨機流形投影，+6.7% 開銷大幅提深層表現 | 方向一 | 已實裝於 DeepSeek-V4；可與 Kimi Block AttnRes 做 A/B 對照 |
| **Engram** | `arXiv:2601.07372` (2026.01, ACL 2026) | 確定性 Token ID N-gram 條件記憶查表（$O(1)$），0 層前預取，支持 RAM/NVMe 外置與 2-bit 量化 | 方向一 / 二 | 實裝於 DeepSeek-V4.1-Flash；原生 320 B 放 NVMe 會讀放大，須打包至 4KiB；禁用 `mmap` |
| **Engram 社區量化與 NVMe 引擎** | `arXiv:2610.21810` / `arXiv:2612.13575` (2026.10–12) | 2-bit N-gram 查表量化 + `O_DIRECT` / `io_uring` 串流讀取（vLLM RFC #66467 達 Pinned RAM 85–89%） | 方向一 | 驗證了單機 NVMe 稀疏查表可行性，同時暴露統一記憶體 `mmap` 觸發 Panic 陷阱 |

### 3. Google（端側極致瘦身、免重訓壓縮與分頻學習）
| 論文 / 專案 | ID / 日期 | 核心突破 | 適用方向 | 工程審計與限制 |
| :--- | :--- | :--- | :---: | :--- |
| **Gemma 4** | `arXiv:2607.02770` (2026.07, Apache 2.0) | PLE 每層嵌入表、5:1 局部/全局注意力、全局層 `K=V` 複用、`p-RoPE` ($p=0.25$)、跨層 KV 共享與原生 QAT | 方向一 / 二 | 端側最強開源設計範本之一，直接壓低激活與 KV 記憶體 37.5%+ |
| **TurboQuant** | `arXiv:2504.19874` (ICLR 2026) | PolarQuant + 1-bit QJL 殘差校正，**免重訓**將 KV Cache 線上壓縮至 ~3-bit（~6×） | 方向二（推論） | 實際加速高度依賴自訂 CUDA/MLX Kernel 品質 |
| **Nested Learning / HOPE & Titans** | `arXiv:2512.24695` (NeurIPS 2025) | 連續記憶系統（CMS）多頻率嵌套更新；Titans 於 760M–1.3B 驗證有效 | 方向一 / 二（思想） | 啟發「RAM 高頻更新 + 低頻順序沖刷」防寫穿調度 |
| **SLEEP** | `arXiv:2606.03979` (2026.06 / 10) | 清醒期短期快記憶 + 睡眠期離線鞏固與做夢 RL，於 Qwen3-8B 抑遺忘 | 方向二（簡化版） | 未開源官方代碼且單步做夢 4× 算力；本地簡化為「週期性 LoRA 鞏固」 |

### 4. Kimi（月之暗面）與 GLM（智譜 / Z.ai）
| 論文 / 專案 | ID / 日期 | 核心突破 | 適用方向 | 工程審計與限制 |
| :--- | :--- | :--- | :---: | :--- |
| **Kimi K2 & K3（Per-Head Muon + MuonClip）** | `arXiv:2507.20534` / `arXiv:2607.24653` (2026.07) | 逐注意力頭正交化 Muon + QK-Clip，綜合擴展效率提 ~2.5×，優化器顯存減半 | 方向一（P0） | 單位算力 ROI 第一名；Mac 端須全程跑 Metal GPU |
| **Attention Residuals (AttnRes / Block AttnRes)** | `arXiv:2603.15031` (2026.03, 開源) | 網路深度維度 Softmax 注意力殘差，消除 PreNorm 稀釋 | 方向一（P1） | 實作比 mHC 更簡潔，小模型額外開銷幾乎為零 |
| **Kimi Linear (KDA 3:1)** | `arXiv:2510.26692` (2025.10, 開源 Kernel) | 3 層 KDA 線性注意力 + 1 層全局 MLA，同等 1.4T 條件全面擊敗純全注意力、KV 降 75% | 方向一（長文本） | 長序列預訓練與 SFT 必備 |
| **GLM-5（Muon Split & 跨階段 OPD）** | `arXiv:2602.15763` (2026.02) | 雙重印證分頭 Muon 有效；提出 On-Policy 跨階段蒸餾防多階段微調退化 | 方向一 / 二 | 跨階段蒸餾大幅節省舊數據回放算力 |
| **GLM-5.4（Loop Continued Training）** | 官方技術報告 (2026.11.23) | 先訓標準模型，再用 +10% 算力將中間層改循環 2 遍（動態門控 + KV 複用 + 128 滑窗） | 方向一 / 二（P2） | 尚缺完整 arXiv 消融與獨立複現；易出現過度思考 |

### 5. Meta FAIR 與 Anthropic（少算力實戰與止損原則）
| 論文 / 專案 | ID / 日期 | 核心突破 | 適用方向 | 工程審計與限制 |
| :--- | :--- | :--- | :---: | :--- |
| **MobileLLM-R1 & R2** | `arXiv:2509.24945` (ICLR 2026) / 2026.11 | 極致精選語料（僅 1.2T–2T）+ 兩階段 Mid-training + OPD 蒸餾，總 Token 省 5×–9× | 方向一 / 二（P0） | 代碼與配比最透明的端側小模型實踐 |
| **Sparse Memory Finetuning (TF-IDF)** | `arXiv:2510.15103` (2025.10 / 2026.08) | 只更新 TF-IDF Top-$t$ 記憶槽位，舊知識遺忘從 89% 驟降至 11%，免 Replay | 方向一 / 二（P2） | NVMe Engram 持續學習絕配（寫盤再降 80%+） |
| **GaLore 2 & Fast BLT** | `arXiv:2504.20437` / `arXiv:2605.08044` | 低秩梯度投影省 50% 顯存；動態字節 Patch 取消分詞器 | 參考 | 有 Muon 時 GaLore 2 次之；BLT 生態相容性差，暫緩 |
| **Anthropic 能力評估與源頭資料清洗** | 2026.12.04 & 2026.12.09 實證報告 | 預訓練 Loss 與真實任務脫鉤（重壓後訓練/RL）；源頭濾除 0.15%–3% 低質數據事半功倍 | 方向二（P0） | 無架構代碼，但對低階硬體預算分配最具決定性 |

### 6. Apple Silicon 專屬論文（MLX / TB5 RDMA / ANE）
| 論文 / 專案 | ID / 日期 | 核心突破 | 適用方向 | 工程審計與限制 |
| :--- | :--- | :--- | :---: | :--- |
| **Profiling Apple Silicon for ML Training** | `arXiv:2501.14925` (2025.01, UVA) | 實證顯存夠時 NVIDIA 贏、觸發 Offload 時統一記憶體反殺；揭露 Page Fault 雪崩線 | 基礎審計 | 確立 75%–80% 統一記憶體紅線 |
| **Benchmarking On-Device ML with MLX** | `arXiv:2510.18921` (2025.10) | 系統對比 MLX vs PyTorch MPS，實證 MPS `bf16` 可比 `fp32` 慢 2.6× | 方向一 / 二（P0） | 確立 Mac 端徹底棄用 PyTorch MPS |
| **Orion (ANE 逆向訓練)** | `arXiv:2603.06728` (2026.03) | 繞過 CoreML/Metal 直接於 ANE 跑前後向訓練，揭露 38 TOPS 實為 19 TFLOPS FP16 與 SRAM 懸崖，權重熱替換提速 8.5× | 方向一（P3 玩具） | 私有 API；僅適用 50M–600M 極客研究 |
| **Fine-Tuning on Apple Silicon with TB5 RDMA** | `arXiv:2609.18066` (2026.09–10) | macOS 26.2 `JACCL`（TB5 RDMA）實測 Qwen3-9B 微調；多鏈路捆綁利訓練（>1 MiB 梯度）不利推論 | 方向二（Tier 2） | 需 TB5 硬體與 macOS 26.2+；CPU 通信重疊再提速 1.6× |

### 7. Hugging Face 訓練優化論文、工程手冊與 TRL 生態（2024–2026）
| 論文 / 工程手冊 | ID / 日期 | 核心突破與優化要點 | 適用方向 | 工程審計與低階硬體借鑑 |
| :--- | :--- | :--- | :---: | :--- |
| **The Smol Training Playbook（SmolLM3 幕後手冊）** | `HuggingFaceTB/smol-training-playbook` (2025–2026) | 200+ 頁實戰避坑手冊：單變量小消融法則、**WSD（Warmup-Stable-Decay）學習率排程**、**3:1 NoPE（每 4 層移除 RoPE 提長上下文）**、**APO 偏好對齊**、Loss Spike 與靜默 DataLoader 損壞排查 | 方向一 / 二（必讀） | 少見完整公開失敗經驗與排障手法的「傷疤手冊」，強烈建議動手前先讀 |
| **SmolLM2: When Smol Goes Big** | `arXiv:2502.02737` (2025.02) | 135M / 360M / 1.7B 以資料為中心的多階段課程訓練（FineWeb-Edu + FineMath + Stack-Edu + SmolTalk） | 方向一 / 二 | 證明 1B 級別小模型靠課程化高品質數據可大幅越級 |
| **The Ultra-Scale Playbook** | `HuggingFace / Nanotron` (2025) | 從單卡到千卡的 5D 並行、ZeRO 記憶體剖析、算子融合與硬體利用率（MFU）實戰書 | 基礎審計 / 方向一 | 必讀記憶體與算術強度剖析章節，幫助避開無效 Offload |
| **FineWeb & FineWeb2** | `arXiv:2406.17557` / `arXiv:2506.20920` (2024–2025) | 系統消融網頁清洗、去重與分類器篩選；FineWeb2 將自動化流程擴展至 1,000+ 語言並結合 WSD 排程 | 方向一（資料工程） | 驗證「洗資料比盲目加訓練步數省算力得多」，搭配 `datatrove` 可複用 |
| **Hugging Face TRL / OpenR1 與 GRPO 變體** | `huggingface/trl` & `open-r1` (2025–2026) | `GRPOTrainer` / `AsyncGRPOTrainer`（免 Critic 省一半顯存）、Colocated vLLM Rollout、參考模型量化降顯存，及社區改進（**LUSPO** 去長度偏差、**S-GRPO** 早退 CoT、**GDPO** 難度感知） | 方向二（P1） | Linux CUDA 用 `trl` + `vLLM`；Mac 端對等走 `mlx-lm-lora` 內建 GRPO / Dr.GRPO |

---

## 二、可直接上手的開源實戰倉庫清單

| 倉庫 | 路線 | 核心特色 |
| :--- | :---: | :--- |
| **`Goekdeniz-Guelmez/mlx-lm-lora`** | 方向二（主力） | 支援 LoRA/DoRA/QLoRA/QAT (2–16 bit) 與 12 種演算法（SFT/DPO/ORPO/GRPO/Dr.GRPO/Online DPO 等）+ `mlx.launch` |
| **`mlx-tune`** | 方向二（新手極速） | 仿 Unsloth API，實測 **1B 4-bit 微調僅需 8 GB 統一記憶體**，支援 VLM 與一鍵匯出 GGUF |
| **`reowens/autoresearch-mlx`** / **`trevin-creator/autoresearch-mlx`** | 方向一（MLX） | 純 Metal GPU `MuonAdamW` + `@mx.compile` 5 分鐘快速架構迭代 |
| **`matt-k-wong/autoresearch_mlx_mkw`** | 方向一（MLX） | 實裝 **3:1 Gated DeltaNet + 純 GPU MLX Muon**，內建 16–128 GB 統一記憶體規模基準 |
| **`N8python/mlx-pretrain`** | 方向一（MLX） | 極簡從頭預訓練腳手架（自訓 BPE + Llama 結構 + 一鍵轉 `mlx-lm` 評測） |
| **`mechramc/Orion`** / **`ncdrone/autoresearch-ANE`** / **`colonelpanichacks/neural-engine`** | 方向一（ANE 玩具） | 零 GPU 逆向 ANE 訓練（IOSurface 權重打包免重載、Qwen3-0.6B / M4 SME2 匯編） |
| **`huggingface/trl`** & **`huggingface/open-r1`** | 方向二（Linux CUDA） | 官方 SFT / DPO / GRPO / AsyncGRPO 與可驗證推理訓練框架（搭配 vLLM 加速 Rollout） |
| **`huggingface/datatrove`** & **`huggingface/nanotron`** | 方向一（資料/預訓練） | FineWeb / FineWeb2 同款清洗去重管線與輕量 5D 並行預訓練框架 |
