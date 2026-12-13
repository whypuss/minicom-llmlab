# Changelog

本倉庫採用語義化版本紀錄所有知識庫擴充、論文收錄、腳本升級與實測結論修訂。

## [0.3.0] - 2026-12-13

### Added
* 全面強化**低階模型／AI Agent 可直接操作性**：
  * 新增根目錄 [`AGENTS.md`](AGENTS.md)：精簡高信噪比執行契約、強制 Step 0 體檢閘門、單一路由表與六條硬性安全護欄。
  * 新增 [`scripts/preflight_check.py`](scripts/preflight_check.py)：零依賴自動偵測 OS、晶片、RAM/VRAM、剩餘磁碟、外接磁碟與工具鏈，自動分類 Tier 並輸出機器可讀 `--json` 與精確修復指令。
  * 新增 [`tracks/01-from-scratch/RUNBOOK.md`](tracks/01-from-scratch/RUNBOOK.md) 與 [`tracks/02-base-model-posttrain/RUNBOOK.md`](tracks/02-base-model-posttrain/RUNBOOK.md)：零歧義 `Step 0 → Step N` 逐步操作手冊，每步附明確通過判準（Gate）與 OOM / Swap / NaN / 爆盤故障自動降檔表。
  * 新增 Track 2 膠水腳本：[`prepare_hf_dataset.py`](tracks/02-base-model-posttrain/scripts/prepare_hf_dataset.py)（`streaming=True` 安全抽樣並轉標準 MLX Chat JSONL）與 [`eval_before_after.py`](tracks/02-base-model-posttrain/scripts/eval_before_after.py)（訓練前後並排對照評測報告生成器）。

## [0.2.1] - 2026-12-13

### Added
* 擴充 [`docs/datasets-registry.md`](docs/datasets-registry.md) 為完整「全球＋中文頂級優質訓練池總表」：
  * 新增三大數據樞紐與解析工具索引（Hugging Face Hub、OpenDataLab / MinerU、ModelScope）。
  * 補齊全球頂級預訓練與合規池：**DCLM-Baseline**、**Dolma / Dolma 3**、**Nemotron-CC**、**Common Corpus / Common Pile**、**BigCode The Stack v2 / OpenCoder**。
  * 新增中文與垂直行業旗艦池專區：**BAAI CCI3.0-HQ**、**BAAI IndustryCorpus / IndustryCorpus2**、**Chinese FineWeb Edu / Ultra-FineWeb-zh**、**OpenDataLab WanJuan & AICC** 與「自有 PDF + MinerU 自建微池」工作流。
  * 補齊方向二頂級後訓練與推理蒸餾池：**OpenThoughts3**、**AI2 Tulu 3 Mix** 與 **NVIDIA Nemotron Post-Training**，並新增按元數據高分過濾的串流範例。

## [0.2.0] - 2026-12-13

### Added
* 新增 [`docs/datasets-registry.md`](docs/datasets-registry.md)：系統整理 Hugging Face 生態常用小模型開源數據集，按**方向一（TinyStories、FineWeb-Edu、Cosmopedia-v2、SmolLM-Corpus、FineWeb2、FineMath、FinePDFs）**與**方向二（SmolTalk / SmolTalk2、UltraChat、OpenR1-Math-220k、Mixture-of-Thoughts、UltraFeedback、GSM8K / MATH-500 / CodeForces、FineVision）**分級，並附串流防爆盤範例。
* 擴充 [`docs/papers-and-repos-registry.md`](docs/papers-and-repos-registry.md)：新增 **Hugging Face 訓練優化論文與工程手冊專區**（*The Smol Training Playbook / SmolLM3 3:1 NoPE & WSD & APO*、*SmolLM2*、*The Ultra-Scale Playbook*、*FineWeb / FineWeb2* 及 *TRL / OpenR1 / GRPO 變體（LUSPO / S-GRPO / GDPO）*）與官方開源工具（`trl`、`open-r1`、`datatrove`、`nanotron`）。

## [0.1.0] - 2026-12-13

### Added
* 建立 **`minicom-llmlab`** 雙主線架構：
  * **方向一（`tracks/01-from-scratch/`）**：從頭訓練與前沿省算力架構實驗室（Per-Head Muon、Block AttnRes / mHC、KDA 3:1 / Gemma 4 5:1 + K=V、4KiB 頁對齊 NVMe Engram + RAM MemTable、GLM-5.4 Loop Continued Training、Apple Silicon MLX 與 ANE Orion 支線）。
  * **方向二（`tracks/02-base-model-posttrain/`）**：開源基座實用後訓練管線（Anthropic 源頭資料清洗原則、Meta/GLM OPD 線上蒸餾、原生 MLX 4-bit QLoRA / GRPO / QAT、Meta TF-IDF 稀疏記憶微調、簡化 SLEEP 與 TurboQuant 推論）。
* 新增第一性原理硬體審計文件（`docs/hardware-audit-and-tiers.md`），確立 **Tier 0（M1 8 GB）** 到 **Tier 2（64–128 GB Mac / 多機或工作站）** 物理邊界。
* 新增 2025–2026 全景論文與開源項目總表（`docs/papers-and-repos-registry.md`）與 ROI 決策矩陣（`docs/decision-matrix.md`）。
* 新增可直接執行的零依賴腳本與原型：
  * `tracks/01-from-scratch/scripts/hardware_budget_calc.py`（顯存/記憶體/IOPS/TBW/時間試算器）
  * `tracks/01-from-scratch/scripts/benchmark_fio_phase0.sh`（Linux NVMe Phase 0 壓測腳本）
  * `tracks/01-from-scratch/src/minimal_prototype.py`（Block AttnRes + Shared K=V + Per-Head Muon + Toy Engram MemTable 參考實作）
  * `tracks/02-base-model-posttrain/scripts/setup_external_cache.sh`（外接磁碟快取導向腳本）
  * `tracks/02-base-model-posttrain/scripts/filter_dataset.py`（上游 JSONL 資料清洗、去重與切分腳本）
* 建立標準化實驗紀錄本（`experiments/`）與持續維護 SOP（`CONTRIBUTING.md`）。
