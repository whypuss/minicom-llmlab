# AGENTS.md — `minicom-llmlab` 執行契約（給所有 AI Agent 與低階模型）

> 本檔案為任何 AI Agent（包含小參數本地模型）操作本倉庫時的**唯一首要入口**。嚴格按步驟執行，**不要跳過體檢，不要憑印象猜測參數**。

---

## 步驟 0：強制硬體體檢（每次開工第一條指令）

任何訓練、下載或基準測試前，**必須先執行**：

```bash
python3 scripts/preflight_check.py
```

**完成判準（Gate）**：讀取輸出的 `TIER`、`DISK_STATUS` 與 `NEXT_RUNBOOK`。
* 若 `DISK_STATUS` 為 `BLOCKED`（內建剩餘 < 15 GB）：**立即停止下載任何模型或數據**，先執行輸出建議的外接碟快取指令，或請人類清理空間。
* 確認 `TIER` 後，依下方路由開啟對應的單一 `RUNBOOK.md`（不需一次讀完倉庫內所有文件）。

---

## 路由表（一次只進一條支線）

| 使用者目標 | 立即閱讀並逐條執行 | 參考資料（按需查閱） |
| :--- | :--- | :--- |
| **攻克手機 512K–1M 硬碟 KV**（MSA2 Lookahead 外掛蒸餾 ＋ C++ Flash KV Pager） | [`tracks/01-mobile-flash-kv/RUNBOOK.md`](tracks/01-mobile-flash-kv/RUNBOOK.md) | [`tracks/01-mobile-flash-kv/docs/architecture-blueprint.md`](tracks/01-mobile-flash-kv/docs/architecture-blueprint.md) |
| **練出手機可用的 2B–4B 專屬小模型 / VLM**（QLoRA / OPD / GRPO / `autoresearch` 閘門） | [`tracks/02-base-model-posttrain/RUNBOOK.md`](tracks/02-base-model-posttrain/RUNBOOK.md) | [`vlm-posttrain-and-autoresearch.md`](tracks/02-base-model-posttrain/docs/vlm-posttrain-and-autoresearch.md)、[`mobile-export-and-deploy.md`](tracks/02-base-model-posttrain/docs/mobile-export-and-deploy.md) |
| **評估手機端 512K–1M Flash KV 記憶體與 I/O 預算** | 直接執行 `python3 tracks/01-mobile-flash-kv/scripts/mobile_kv_budget_calc.py --preset all` | [`tracks/01-mobile-flash-kv/README.md`](tracks/01-mobile-flash-kv/README.md) |
| **幫本倉庫新增論文、數據集或實驗紀錄** | 閱讀 [`CONTRIBUTING.md`](CONTRIBUTING.md) | [`docs/papers-and-repos-registry.md`](docs/papers-and-repos-registry.md)、[`experiments/TEMPLATE.md`](experiments/TEMPLATE.md) |

---

## 九條鐵律（硬性安全護欄）

1. **Apple Silicon（macOS）全程使用原生 MLX**：執行訓練與微調一律選 `mlx` / `mlx-lm-lora` / `mlx-vlm`（`python -m mlx_vlm.train --task vlm --algorithm sft`），禁用 PyTorch MPS（實測 `bf16` 可慢 2.6×）。
2. **嚴守記憶體安全上限**：Apple Silicon 活躍工作集控制在實體統一記憶體 **≤ 75%**（8 GB 機型 ≤ 5.6 GB，VLM 必開 `--grad-checkpoint`）；一旦觸發 OOM 或 Swap 黃/紅燈，按 Runbook 降檔表縮減 `max_seq_length` 與 `num_layers`。
3. **保護低階機型 SSD 與 ExFAT 相容紅線**：嚴禁稠密全參 NVMe Offload；大型數據集一律開 `streaming=True`（搭配 `.take(5000)`），**切勿未開串流用 `split="train[:5000]"`**；外接 ExFAT 僅放 `HF_HOME`／權重／產出，**`.venv`、`.git` 與 `UV_CACHE_DIR` 絕不放 ExFAT**。
4. **M1 8GB 全本地 MLX 訓練 ＋ Android F2FS 儲存紅線**：Track 1 與 Track 2 在 M1 上一律走純原生 MLX；Android 端 `.kv4k` 嚴禁放在 `/sdcard` FUSE 路徑（必放 `/data/local/tmp` 或 `/data/user/0/<pkg>/files/` 原生 F2FS 並開 `O_DIRECT`）。
5. **方向二進訓練前必過清洗腳本**：所有自建或抽樣 JSONL 必經 `tracks/02-base-model-posttrain/scripts/filter_dataset.py` 去重與防截斷檢查。
6. **開訓前必先跑 Baseline 盲測 ＋ 雙軌 Keep/Revert 閘門**：嚴禁不評測就盲訓！必透過 [`autoresearch_gate.py`](tracks/02-base-model-posttrain/scripts/autoresearch_gate.py) 先測原版基座（已達標即 `SKIP`，確定性任務改用 CAS，跨 App 長尾經驗優先走記憶/Skill 而非重訓）。
7. **嚴防小模型災難性遺忘**：`0.27B–4B` 後訓練嚴禁高步數單一格式把 `val_loss` 壓到極低（反例：`Gemma-3-270M` 800 步閒聊全毀）；必混 **≥ 30% 通用對話／推理錨點**、**`lr ≤ 3e-5`**、**`150–300 iters`**，並以通用錨點回歸掉分 `≤ 2%` 作為 `KEEP` 必要條件。
8. **Android `llama.cpp / libmtmd` 真機穩定紅線**：長文本／復盤純文字一律實作 **512-token Chunked Prefill**（單批不可超過 `n_batch`）；視覺推論必設 `n_ctx=2048, n_batch=n_ubatch=512, FlashAttn=ON, KV=Q8_0`（防 LMK 背景強殺）並控制單圖 token `<= n_ubatch`（252px 長螢幕 = 180 tokens）；後台代理需搭 `ForegroundService` ＋ `WakeLock`。
9. **Git 衛生**：權重（`*.safetensors`, `*.gguf`, `*.bin`）與數據集（`*.jsonl`, `data/`）一律留在 `.gitignore` 外，只提交文字知識、設定檔、腳本與 `experiments/` 實驗報告。
