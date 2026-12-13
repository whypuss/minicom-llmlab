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
| **練出「真正能用」的小模型**（微調 / 蒸餾 / 領域問答 / GRPO） | [`tracks/02-base-model-posttrain/RUNBOOK.md`](tracks/02-base-model-posttrain/RUNBOOK.md) | [`docs/datasets-registry.md`](docs/datasets-registry.md) |
| **從頭預訓練 / 驗證前沿省算力架構**（Muon / AttnRes / KDA / Engram / ANE） | [`tracks/01-from-scratch/RUNBOOK.md`](tracks/01-from-scratch/RUNBOOK.md) | [`tracks/01-from-scratch/docs/architecture-blueprint.md`](tracks/01-from-scratch/docs/architecture-blueprint.md) |
| **評估某組硬體/參數能不能跑**（算顯存、TBW、耗時） | 直接執行 `python3 tracks/01-from-scratch/scripts/hardware_budget_calc.py --preset all` | [`docs/hardware-audit-and-tiers.md`](docs/hardware-audit-and-tiers.md) |
| **幫本倉庫新增論文、數據集或實驗紀錄** | 閱讀 [`CONTRIBUTING.md`](CONTRIBUTING.md) | [`docs/papers-and-repos-registry.md`](docs/papers-and-repos-registry.md)、[`experiments/TEMPLATE.md`](experiments/TEMPLATE.md) |

---

## 六條鐵律（硬性安全護欄）

1. **Apple Silicon（macOS）全程使用原生 MLX**：執行訓練與微調一律選 `mlx` / `mlx-lm-lora` / `mlx-tune`（避免 PyTorch MPS，實測 `bf16` 可慢 2.6×）。
2. **嚴守記憶體安全上限**：Apple Silicon 活躍工作集控制在實體統一記憶體 **≤ 75%**（8 GB 機型 ≤ 5.5 GB）；一旦觸發 OOM 或 Swap 黃/紅燈，按 Runbook 降檔表縮減 `max_seq_length` 與 `num_layers`。
3. **保護低階機型 SSD 壽命**：在 Mac 焊死內建 SSD 與單塊消費級 SSD 上，嚴禁執行稠密全參 NVMe Offload；下載大型數據集一律開 `streaming=True`（搭配 `.take(5000)` 或 `prepare_hf_dataset.py`），**切勿在未開串流時用 `split="train[:5000]"`**（仍會先下載整包 Parquet）。
4. **Tier 0（8 GB Mac）不做 1B+ 從頭預訓練**：若使用者想在 8 GB 機型練出「能用模型」，強制引導至 **方向二（基座 4-bit QLoRA）**；方向一在 Tier 0 僅限 30M–80M 玩具驗證或 50M–110M ANE 實驗。
5. **方向二進訓練前必過清洗腳本**：所有自建或抽樣 JSONL 必經 `tracks/02-base-model-posttrain/scripts/filter_dataset.py` 去重與防截斷檢查。
6. **Git 衛生**：權重（`*.safetensors`, `*.gguf`, `*.bin`）與數據集（`*.jsonl`, `data/`）一律留在 `.gitignore` 外，只提交文字知識、設定檔、腳本與 `experiments/` 實驗報告。
