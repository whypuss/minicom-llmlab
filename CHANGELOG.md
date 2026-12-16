# Changelog

本倉庫採用語義化版本紀錄所有知識庫擴充、論文收錄、腳本升級與實測結論修訂。

## [0.6.0] - 2026-12-16

### Added (M1 8GB → 天璣 9400 端到端訓練與真機部署血淚經驗沉澱)
* **補齊 [`experiments/`](experiments/README.md) 首批 3 份真實硬體實驗報告**：
  * [`2026-12-15_track2_tier0-m1-8gb_from-scratch-5m-vs-cas.md`](experiments/2026-12-15_track2_tier0-m1-8gb_from-scratch-5m-vs-cas.md)：57K / 5M 數學從頭訓練 vs. 確定性 CAS（Python vs Java 5,000/5,000 差分模糊測試零誤差），驗證「勿用小神經網路硬扛編譯器」。
  * [`2026-12-15_track2_tier0-m1-8gb_forgetting-gemma270m-vs-qwen3-1.7b.md`](experiments/2026-12-15_track2_tier0-m1-8gb_forgetting-gemma270m-vs-qwen3-1.7b.md)：`Gemma-3-270M` 800 步重度微調災難性遺忘崩潰 vs. `Qwen3-1.7B` 200 步 `lr=3e-5` 混合語料 100% 保智商對照，並紀錄自寫 ARM64 NEON 常駐 System-Prompt KV Cache 10–47× 實測加速。
  * [`2026-12-16_track2_tier0-m1-8gb_qwen3-vl-4b-autoresearch-dimensity9400.md`](experiments/2026-12-16_track2_tier0-m1-8gb_qwen3-vl-4b-autoresearch-dimensity9400.md)：`Qwen3-VL-4B-Instruct-4bit` 在 M1 8GB（`mlx-vlm 0.8.4` 訓練峰值 `5.09 GB`）執行 `autoresearch` 盲測原版即 100/100 自動 `REVERT`，以及在天璣 9400 真機透過 `llama.cpp + libmtmd` 跑通 0 硬碟截圖視覺手機代理（16.5–22.5 秒/步）。
* **Track 2 新增 VLM 後訓練指南與自動化雙軌閘門**：
  * 新增 [`tracks/02-base-model-posttrain/docs/vlm-posttrain-and-autoresearch.md`](tracks/02-base-model-posttrain/docs/vlm-posttrain-and-autoresearch.md)：系統整理 `mlx-vlm 0.8.4` 訓練指令、ExFAT 避坑紅線、小模型抗遺忘黃金超參，以及用「四層記憶＋自寫 `SKILL.md`＋真人接管示範」取代跨 App 無限補訓的策略。
  * 新增 [`tracks/02-base-model-posttrain/scripts/autoresearch_gate.py`](tracks/02-base-model-posttrain/scripts/autoresearch_gate.py)：零外部依賴的雙軌防遺忘自動 Keep / Revert 實驗閘門（內建 `--self-test`）。
  * 擴充 [`tracks/02-base-model-posttrain/docs/mobile-export-and-deploy.md`](tracks/02-base-model-posttrain/docs/mobile-export-and-deploy.md)：補上 Android NDK 29 編譯 `llama.cpp + libmtmd`（`armv8.2-a+dotprod+i8mm+fp16`）、512-token Chunked Prefill 必坑、防 vivo LMK OOM 壓降參數（`n_ctx=2048 + n_ubatch=512 + FlashAttn + Q8_0 KV + ForegroundService + WakeLock`）與混合無障礙感知實戰。
* **升級 [`docs/decision-matrix.md`](docs/decision-matrix.md) 與 [`AGENTS.md`](AGENTS.md)**：新增「何時不該訓練（Don't Train）」決策表，並將防遺忘、開訓前盲測閘門與 Android 512-token / LMK 紅線納入 `AGENTS.md` 九條硬性護欄。

## [0.5.0] - 2026-12-15

### Changed (M1 8GB 本機純 MLX 自蒸餾 → 天璣 9400 Android 定製版)
* **徹底移除 PyTorch 與雲端 GPU 依賴，改為 100% Apple M1 8GB 原生 MLX 自蒸餾（[`msa2_mlx_distill.py`](tracks/01-mobile-flash-kv/src/msa2_mlx_distill.py)）**：
  * 實作 **1K 分塊 Online-Softmax 串流 Teacher 抽取器**（零 `[T, T]` 矩陣展開，M1 Metal 實測誤差 `< 5e-6`、峰值記憶體極低）。
  * 改採 **Pre-RoPE 語義頁摘要儲存 + 推論期即時 `p-RoPE` 旋轉**，支援多份 `.kv4k` 記憶卡帶自由熱插拔與短訓長推（5.5× 長度零樣本外推大海撈針命中率 **93.8%**）。
  * 新增 `FakeQuantKV4K (INT4)` 與**逐層局部 `Wo` Rank-4 殘差補償**（免跨層 Backprop，MSE 降 40×）及 C++ 零依賴 `.msa2` 二進位匯出器。
* **升級 C++17 引擎至天璣 9400（Dimensity 9400）專屬 `FlashKVPager v2` + `NeonIdxRouter`**：
  * 新增 [`neon_idx_router.hpp`](tracks/01-mobile-flash-kv/cpp/neon_idx_router.hpp)：單趟串流 ARM64 NEON `SDOT` (`vdotq_s32`) + 內聯最小堆，掃描 1M Context（69,906 頁 × 64d INT8）單層僅需 **~0.10 ms**，零中間陣列讀寫。
  * 升級 [`flash_kv_pager.hpp`](tracks/01-mobile-flash-kv/cpp/flash_kv_pager.hpp)：預分配連續 4KiB `PageArena`（Clock 二次機會淘汰 + Sink 釘選）、零動態分配 `LayerPrefetchTicket`、相鄰 LBA 合併 `pread`、Android `/sdcard` FUSE 路徑攔截警告、`fallocate` + `POSIX_FADV_DONTNEED` 雙保險，以及自動解析 `cpufreq` 將 I/O 執行緒透過 `sched_setaffinity` 釘在天璣 9400 的 **4× Cortex-A720**。
  * 新增 [`build_and_bench_android.sh`](tracks/01-mobile-flash-kv/scripts/build_and_bench_android.sh)：M1 本機 Android NDK（`armv9-a+dotprod+i8mm+fp16`）一鍵交叉編譯與 `adb push /data/local/tmp` 真機壓測腳本；`setup_external_cache.sh` 支援自動偵測 `/Volumes/Lexar/MacOffload`。

## [0.4.0] - 2026-12-14

### Changed (Major Pivot — 100% 手機端聚焦)
* **方向一徹底重構為 [`tracks/01-mobile-flash-kv/`](tracks/01-mobile-flash-kv/README.md)（取代舊 `01-from-scratch`）**：
  * 聚焦攻克 **手機 512K–1M 硬碟 KV（仿 MiniMax MSA2 + MFlashKV）**：採用「凍結 2B–4B 混合注意力基座（Qwen3.5 3:1 / Gemma 4 5:1）＋ 外掛 `<1%` MSA2 Lookahead 頁索引器自蒸餾 ＋ 手機端 C++17 Flash KV Pager」三層架構。
  * 新增 [`tracks/01-mobile-flash-kv/docs/architecture-blueprint.md`](tracks/01-mobile-flash-kv/docs/architecture-blueprint.md)：精準 4,096 B `KVPage4K` 二進位結構體、`.kv4k`/`.idx` 持久化 KV Bank 與 iOS `F_NOCACHE` / Android `O_DIRECT` 避坑紅線。
  * 新增 [`tracks/01-mobile-flash-kv/scripts/mobile_kv_budget_calc.py`](tracks/01-mobile-flash-kv/scripts/mobile_kv_budget_calc.py)：手機端 App RAM（Jetsam/LMK 紅線）、`.kv4k`/`.idx` 佔用與 UFS 4.0 I/O 隱藏率第一性原理試算器。
  * 新增 [`tracks/01-mobile-flash-kv/src/msa2_lookahead_distill.py`](tracks/01-mobile-flash-kv/src/msa2_lookahead_distill.py)：PyTorch 外掛式 MSA2 Sparse KV Indexer + Cross-Layer Lookahead 自蒸餾原型。
  * 新增 [`tracks/01-mobile-flash-kv/cpp/`](tracks/01-mobile-flash-kv/cpp/)：可編譯實跑的 C++17 `FlashKVPager`（`static_assert(sizeof(KVPage4K) == 4096)`、自動啟用 `F_NOCACHE`/`O_DIRECT`、LRU+Sink、多執行緒 `pread`）與 `mobile_flash_bench.cpp` 壓測工具。
* **方向二升級為手機端部署閉環**：
  * 預設基座由 `Qwen2.5-1.5B` 升級為 **`mlx-community/Qwen3.5-2B-MLX-4bit`**，並開啟 `mask_prompt: true` 與 `--blind` 盲測。
  * 新增 [`tracks/02-base-model-posttrain/docs/mobile-export-and-deploy.md`](tracks/02-base-model-posttrain/docs/mobile-export-and-deploy.md)：FP16 融合 → GGUF (`Q4_K_M`) / MNN 匯出與手機真機 5 項驗收門檻。

## [0.3.1] - 2026-12-13

### Fixed
* **Track 2 設定與工作流閉環修復**：
  * 統一 `mlx_m1_8gb_qlora.yaml` 與 `mlx_m1_8gb_grpo.yaml` 的 `num_layers: 8`，修復 Step 5 `resume_adapter_file` 層數衝突；分離官方 `mlx-lm`（`fine_tune_type`）與 `mlx-lm-lora`（`train_type` / `train_mode` / `grpo_loss_type`）Schema，補上 GRPO `reward_functions` 與 `gsm8k-grpo` 資料集抽樣預設。
  * 修正 `prepare_hf_dataset.py` 的 `smoltalk2` 必填 `config`/`split` 與 `openr1-math` 驗證失敗時誤取錯解 `gens[0]` 的問題。
  * 修正 `apple-silicon-mlx-guide.md` 對 `mlx_lm.fuse --de-quantize` 輸出為 FP16 的說明，並將 `AGENTS.md` / `datasets-registry.md` 的 `split="train[:5000]"` 改為 `streaming=True` + `.take(5000)` 避免整包下載。
* **清洗、評測與環境腳本強化**：
  * `filter_dataset.py` 補上 CJK 字元級重複檢測、2.5× 等效長度估算、嚴格交替角色檢查與行首代碼圍欄正則。
  * `eval_before_after.py` 保留完整 `system` 與多輪上下文、鎖定 `temp=0.0`、新增 `--blind` 真盲測與顯式 MLX Metal Cache 清理。
  * `setup_external_cache.sh` 修復 macOS 預設 `zsh`（含 `set -u`）下的 `source` 偵測；`preflight_check.py` 新增 `< 10 GB VRAM` 檔位、修正 48 GB Mac 邊界並加入「快取碟 + 工作目錄」雙重空間閘門。
* **Track 1 原型、結構體與存儲預算修正**：
  * 重構 `minimal_prototype.py`：修復 MemTable Flush 清空優化器狀態、同 Batch 重複槽位重複跑 Adam、Lazy Adam 缺 Bias Correction、`per_head_muon_update` 缺少 `split_dim=1` 與 RMS 縮放、`BlockAttnRes` 分塊記憶體與 `SharedKVAttention` p-RoPE（僅旋轉 Q/K）。
  * 修正 `EngramPage4K` 結構體（1,024 維 + 4-bit `adam_v_uint4` + 32 塊完整 scales = 4,096 B）、NVMe Append-only Flush 說明、`benchmark_fio_phase0.sh` 4K 隨機寫壓測與 `hardware_budget_calc.py` 訓練記憶體/系統開銷模型。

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
