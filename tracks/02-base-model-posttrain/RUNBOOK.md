# 方向二操作 Runbook：用開源基座練出「能用的小模型」（零歧義逐步手冊）

> **適用對象**：人類操作者與所有 AI Agent（含低階／小參數模型）。
> **操作紀律**：嚴格按 **Step 0 → Step 6** 順序執行；每一步必須通過 **Gate（驗收判準）** 才准進入下一步；遇錯直接查該步驟的 **故障降檔表**，禁止自行亂改未列出的參數。

---

## Step 0：硬體與磁碟安全體檢（必做）

```bash
python3 scripts/preflight_check.py
```

* **Gate（通過條件）**：退出碼為 `0`，且輸出顯示 `磁碟安全閘門 : [PASS]`。
* **若顯示 `[BLOCKED]`（磁碟剩餘 < 15 GB）**：
  1. 若已接外接碟（如 `/Volumes/MySSD`），執行：
     ```bash
     source tracks/02-base-model-posttrain/scripts/setup_external_cache.sh /Volumes/MySSD
     ```
  2. 若偵測到未掛載外接碟（例如 `/dev/disk4`），請人類先掛載該磁碟再執行上述指令。
  3. 重新執行 `python3 scripts/preflight_check.py`，直到顯示 `[PASS]` 才准繼續。

---

## Step 1：建立原生 MLX 隔離環境（Apple Silicon 專用）

> **Linux CUDA 使用者跳過此步**，改安裝 `uv pip install unsloth trl datasets` 並直接參考本手冊 Step 2–3 準備資料，Step 4 改用 Unsloth / TRL 4-bit QLoRA。

```bash
uv venv .venv-mlx --python 3.12
source .venv-mlx/bin/activate
uv pip install mlx "mlx-lm[train]" mlx-lm-lora datasets
```

**驗收指令**：
```bash
python3 -c "import mlx.core as mx; print('MLX_DEVICE=', mx.default_device())"
```

* **Gate（通過條件）**：輸出包含 `MLX_DEVICE= Device(gpu, 0)`。
* **故障處理**：
  * 若提示找不到 `uv` → 改用 `python3 -m venv .venv-mlx && source .venv-mlx/bin/activate && pip install mlx mlx-lm mlx-lm-lora datasets`。
  * 若網路下載緩慢 → 執行 `export HF_ENDPOINT=https://hf-mirror.com`。

---

## Step 2：從開源訓練池安全抽樣並轉成標準 JSONL

不要全量下載大資料集！使用內建抽樣轉換腳本（預設開啟串流，不會爆硬碟）：

```bash
# 選項 A：通用指令對話（推薦首輪測試，從 SmolTalk 串流抽 3,000 筆）
python3 tracks/02-base-model-posttrain/scripts/prepare_hf_dataset.py \
  --preset smoltalk \
  --limit 3000 \
  --output ./data/raw_sft.jsonl

# 選項 B：數學推理（從 GSM8K 抽 3,000 筆）
# python3 tracks/02-base-model-posttrain/scripts/prepare_hf_dataset.py \
#   --preset gsm8k --limit 3000 --output ./data/raw_sft.jsonl

# 選項 C：推理思維鏈蒸餾（從 OpenR1-Math 篩選短精煉題 <= 2800 字元）
# python3 tracks/02-base-model-posttrain/scripts/prepare_hf_dataset.py \
#   --preset openr1-math --limit 2000 --max-chars 2800 --output ./data/raw_sft.jsonl
```

* **Gate（通過條件）**：`wc -l ./data/raw_sft.jsonl` 行數 ≥ `500`，且 `head -n 1 ./data/raw_sft.jsonl` 包含 `"messages"` 欄位。
* **自有領域資料替代方案**：若你已有自己的問答 JSONL（每行格式 `{"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}`），直接存成 `./data/raw_sft.jsonl` 跳至 Step 3。

---

## Step 3：上游資料清洗、去重與切分（Anthropic 止損原則）

```bash
python3 tracks/02-base-model-posttrain/scripts/filter_dataset.py \
  --input ./data/raw_sft.jsonl \
  --output-dir ./data/clean_sft \
  --max-total-chars 3200 \
  --val-ratio 0.05
```

* **Gate（通過條件）**：
  * 產生 `./data/clean_sft/train.jsonl`（≥ 300 行）與 `./data/clean_sft/valid.jsonl`（≥ 15 行）。
  * 終端機顯示保留比例正常（若保留比例 < 30%，檢查原始資料是否過長並微調 `--max-total-chars`）。

---

## Step 4：啟動 4-bit QLoRA 訓練（依硬體檔位選指令）

### 4A. 先跑 20 步煙霧測試（Smoke Test，3 分鐘內確認不爆記憶體）
```bash
mlx_lm.lora \
  --model mlx-community/Qwen3.5-2B-MLX-4bit \
  --train \
  --mask-prompt \
  --data ./data/clean_sft \
  --batch-size 1 \
  --grad-accumulation-steps 4 \
  --max-seq-length 1024 \
  --num-layers 8 \
  --iters 20 \
  --steps-per-report 5 \
  --grad-checkpoint \
  --adapter-path ./adapters/smoke_test
```

* **Gate（通過條件）**：20 步跑完無 `NaN`、無 OOM 崩潰，且終端機印出 `Peak memory` **≤ 該檔位安全上限**（8 GB Mac 必須 **≤ 5.8 GB**）。

### 4B. 煙霧測試通過後，啟動正式訓練
* **Tier 0（M1/M2 8 GB Mac）**：使用預設安全設定檔 [mlx_m1_8gb_qlora.yaml](configs/mlx_m1_8gb_qlora.yaml)（官方 `mlx-lm` Schema，`num_layers: 8` 與 Step 5 GRPO 對齊）
  ```bash
  mlx_lm.lora --config tracks/02-base-model-posttrain/configs/mlx_m1_8gb_qlora.yaml
  # 若新版 mlx-lm 提示子命令變更，改用：
  # python3 -m mlx_lm lora --config tracks/02-base-model-posttrain/configs/mlx_m1_8gb_qlora.yaml
  ```
* **Tier 1B / Tier 2（16–64 GB Mac）**：複製上述 YAML，可將基座升級為 3B–14B 4-bit、`max_seq_length` 調至 `2048`、`num_layers` 設為 `-1`（全層）。

* **Gate（通過條件）**：
  * `./adapters/m1_qlora_run1/adapters.safetensors` 已生成。
  * 驗證集 `Val loss` 較 `Iter 1` 明顯下降。

### Step 4 故障自動降檔表（低階模型嚴格照表處理）
| 錯誤現象 | 立刻執行的降檔動作 |
| :--- | :--- |
| **OOM / Metal 記憶體不足 / Peak memory > 6.0 GB (8 GB Mac)** | 依序調整 YAML：① `max_seq_length: 1024 → 512`；② `num_layers: 8 → 4`（若後續要跑 GRPO 須同步改 GRPO YAML）；③ `rank: 8 → 4`；④ 仍爆則將基座換為 `mlx-community/Qwen2.5-0.5B-Instruct-4bit` |
| **Train / Val Loss 出現 `NaN` 或劇烈震盪** | 將 `learning_rate` 減半（`1.0e-4 → 5.0e-5`），並確認 Step 3 已濾除空樣本 |
| **MacBook Air 機身過熱明顯掉速** | 中斷前不需重訓（每 200 步已自動存檔），冷卻後加 `--resume-adapter-file ./adapters/m1_qlora_run1/adapters.safetensors` 接續跑 |
| **找不到 `mlx_lm.lora` 指令** | 確認已執行 `source .venv-mlx/bin/activate`，或改用 `python3 -m mlx_lm lora ...` |

---

## Step 5（選配升級）：OPD 糾錯蒸餾或可驗證 GRPO

僅在 Step 4 成品已能穩定依格式回覆後才執行：
* **可驗證數學/代碼強化（GRPO / Dr.GRPO）**：先產生可驗證 RL 資料集 `./data/verifiable_rl`，再執行 [mlx_m1_8gb_grpo.yaml](configs/mlx_m1_8gb_grpo.yaml)（確保 `num_layers: 8` 與 Step 4 一致）：
  ```bash
  python3 tracks/02-base-model-posttrain/scripts/prepare_hf_dataset.py \
    --preset gsm8k-grpo \
    --limit 1000 \
    --output ./data/verifiable_rl/train.jsonl

  mlx_lm_lora.train --config tracks/02-base-model-posttrain/configs/mlx_m1_8gb_grpo.yaml
  ```
* **OPD（Iterative DPO）**：用 Step 4 模型對 1,000 道新題生成回覆 → 沙盒或強教師挑出答錯樣本並給修正版 → 組裝 `(prompt, chosen, rejected)` JSONL → 另建一份 `mlx-lm-lora` 設定檔（設 `train_type: "lora"`、`train_mode: "dpo"`）跑一輪。

---

## Step 6：前後盲測評測與實驗存檔（結案必做）

執行內建前後對照評測腳本（直接抽 `valid.jsonl` 前 10 題比對「原始基座」vs「微調後 Adapter」）：

```bash
python3 tracks/02-base-model-posttrain/scripts/eval_before_after.py \
  --model mlx-community/Qwen3.5-2B-MLX-4bit \
  --adapter-path ./adapters/m1_qlora_run1 \
  --eval-jsonl ./data/clean_sft/valid.jsonl \
  --num-samples 10 \
  --blind \
  --output-md ./experiments/latest_eval_compare.md
```

* **Gate（通過條件）**：
  1. 人工或高階裁判檢視 `./experiments/latest_eval_compare.md`，確認微調後回覆品質優於基座且無重複亂碼。
  2. 複製 [`../../experiments/TEMPLATE.md`](../../experiments/TEMPLATE.md) 記錄真實 Peak memory、`tok/s` 與 `Val loss`，更新 `experiments/README.md` 並提交文字紀錄（**勿提交 `adapters/` 與 `data/`**）。
  3. **手機端匯出與上機**：依 [`docs/mobile-export-and-deploy.md`](docs/mobile-export-and-deploy.md) 將融合模型匯出為 GGUF (`Q4_K_M`) 或 MNN 格式並於手機實測；若需 512K–1M 超長硬碟 KV，銜接 [`../01-mobile-flash-kv/RUNBOOK.md`](../01-mobile-flash-kv/RUNBOOK.md)。
