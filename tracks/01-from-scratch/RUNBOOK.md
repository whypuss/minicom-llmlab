# 方向一操作 Runbook：從頭訓練與省算力架構實驗（零歧義逐步手冊）

> **重要說明**：`tracks/01-from-scratch/configs/tier*.yaml` 為**架構規格藍圖檔**（供對照維度與預算），本倉庫不內建完整 1.5B NVMe 訓練引擎；支線 A 請將參數手動套入外部克隆的 `autoresearch_mlx_mkw` / `autoresearch-mlx`，支線 B 請先過 Phase 0–1 驗證再自行組裝訓練迴圈。
> **操作紀律**：嚴格按 **Step 0 → 選擇唯一匹配硬體的支線（A 或 B）** 順序執行；每一步未通過 **Gate** 禁止往下走。

---

## Step 0：硬體體檢與預算精算（雙重閘門，必做）

```bash
python3 scripts/preflight_check.py
```

1. **磁碟閘門**：若輸出 `磁碟安全閘門 : [BLOCKED]`，先執行它印出的外接碟快取指令並重跑至 `[PASS]`。
2. **硬體路由判讀（二選一，切勿混跑）**：
   * 輸出為 `TIER_0_APPLE_8GB` / `TIER_1B_APPLE_16_32GB` / `TIER_2_APPLE_64GB_PLUS` → **進入【支線 A：Apple Silicon 原生 MLX】**（禁止執行支線 B 的 Linux `fio` 或 NVMe Offload）。
   * 輸出為 `TIER_1A_LINUX_12GB_GPU` / `TIER_2_LINUX_24GB_PLUS_GPU` → **進入【支線 B：Linux CUDA + 可選 NVMe Engram】**。
3. **預算核查**（動手前先確認不會爆記憶體或跑好幾年）：
   ```bash
   python3 tracks/01-from-scratch/scripts/hardware_budget_calc.py --preset m1-8gb-toy-50m
   # Linux 12GB 改跑：--preset linux-12gb-engram
   # Mac 64GB 改跑：--preset mac-64gb-unified
   ```
   * **Gate（通過條件）**：預算表顯示 `[可行]`（若顯示「時間不可行」或「記憶體超限」，必須降參數量或改走方向二）。

---

## 支線 A：Apple Silicon 原生 MLX 架構對照實驗（Tier 0 / 1B / 2）

> **規模硬性上限（嚴防 macOS Swap 雪崩）**：
> * **8 GB Mac**：`30M–60M`（安全上限 ≤ 5.5 GB，嚴禁硬上 160M+）
> * **16 GB Mac**：`~160M`；**32 GB Mac**：`~400M`
> * **64 GB Mac**：`~0.8B`；**128 GB Mac**：`~1.5B`

### Step A1：建立隔離環境並驗證 Metal GPU
```bash
uv venv .venv-mlx-pretrain --python 3.12
source .venv-mlx-pretrain/bin/activate
uv pip install mlx numpy datasets
python3 -c "import mlx.core as mx; print('MLX_DEVICE=', mx.default_device())"
```
* **Gate**：輸出 `MLX_DEVICE= Device(gpu, 0)`。

### Step A2：克隆原生 MLX 省算力基準專案（二選一）
```bash
mkdir -p ./external_labs
# 選項 1（推薦：含 3:1 Gated DeltaNet + 純 GPU MLX Muon）：
git clone https://github.com/matt-k-wong/autoresearch_mlx_mkw.git ./external_labs/autoresearch_mlx_mkw
# 選項 2（純 GPU MuonAdamW + @mx.compile 5 分鐘迭代）：
# git clone https://github.com/reowens/autoresearch-mlx.git ./external_labs/autoresearch-mlx
```
* **Gate**：目標資料夾已克隆完成，且確認程式中的 Muon 正交化使用 `mlx.core` 運算（**絕不回退到 CPU/NumPy，否則慢 4.1×**）。

### Step A3：按硬體上限調整模型維度後跑 2 輪 5 分鐘對照
1. 依你的檔位對應設定檔（例如 8 GB Mac 參考 [tier0_m1_8gb_toy.yaml](configs/tier0_m1_8gb_toy.yaml)：`n_layers=12, d_model=512, seq_len=512`，使用 `roneneldan/TinyStories` 或小樣本 `FineWeb-Edu`）。
2. **Run 1（Baseline）**：使用標準 `AdamW` 跑固定 5 分鐘，記錄 `tok/s`、峰值記憶體與 `val_bpb`。
3. **Run 2（省算力架構）**：切到 **純 GPU `Per-Head Muon` + `3:1 線性混合注意力 / Block AttnRes` + `@mx.compile`** 跑固定 5 分鐘，記錄同等指標。
* **Gate**：兩輪皆完成且無 `NaN`、無記憶體壓力紅燈；Run 2 的 `val_bpb` 優於或持平 Run 1。

### Step A4（選配，僅 Tier 0 M1 趣味支線）：壓榨閒置 ANE 玩具實驗
* 克隆 `https://github.com/ncdrone/autoresearch-ANE.git` 或 `https://github.com/mechramc/Orion.git`。
* **硬性參數鎖定**：`SEQ <= 512`（避免踩到 ANE 片上 SRAM 懸崖），規模限制在 `50M–110M`。
* **定位**：僅作低功耗 NPU 學習實驗，**不作為 1B+ 主力訓練工具**。

### Step A5：歸檔實驗數據
複製 [`../../experiments/TEMPLATE.md`](../../experiments/TEMPLATE.md) 記錄兩輪數據並更新 `experiments/README.md`（切勿提交 `external_labs/` 或下載的數據，請保持目錄在倉庫外或已忽略）。

---

## 支線 B：Linux 12 GB VRAM + 64 GB RAM + NVMe Engram（Tier 1A / 2）

### Step B1（Phase 0）：裸盤 `io_uring + O_DIRECT` 實測驗收
```bash
bash tracks/01-from-scratch/scripts/benchmark_fio_phase0.sh /mnt/nvme/engram_phase0.bin 80G 600
```
* **Gate（通過條件）**：
  * 4KiB 隨機讀 **IOPS > 120K** 且 **P99 讀延遲 < 300 μs**。
  * 記下 8 GB 順序寫速（作為 MemTable Flush 週期 $K$ 的設定依據）。
* **未通過降檔**：若實盤 IOPS < 120K，**中止 NVMe Engram 路線**，改走純 Host RAM 查表或縮小骨幹。

### Step B2（Phase 1）：驗證最小參考原型（PyTorch CUDA）
```bash
python3 tracks/01-from-scratch/src/minimal_prototype.py
```
* **Gate**：輸出 `[Smoke Test PASS] loss=..., memtable_updated=..., flushed=...`。

### Step B3（Phase 2）：150M 迷你骨幹 A/B 對照（2B–5B 串流語料）
使用 `HuggingFaceFW/fineweb-edu`（`sample-10BT`, `streaming=True`）跑四組同等 FLOPs 對照：
1. **Baseline A**：150M 標準 Transformer + AdamW。
2. **Baseline B**：150M + `Per-Head Muon` + `Block AttnRes` + `Gemma 4 (5:1 / K=V)`。
3. **Experiment C**：Baseline B + 2B NVMe Engram（4KiB 物理頁打包 + RAM Write-Back MemTable，每 256 步按 LBA 排序沖刷）。
4. **Experiment D（選配）**：將 Baseline B 最後 10% 預算改為 GLM-5.4 Loop Continued Training。
* **Gate**：Experiment C 的驗證 Loss 顯著低於 Baseline B，且 GPU 利用率 ≥ 75%、無 Lazy Adam Loss 震盪。

### Step B4（Phase 3）：1.5B + 20B 正式擴容（需先完成 Phase 1–2 引擎實作）
依據 [tier1_linux_12gb_engram.yaml](configs/tier1_linux_12gb_engram.yaml) 的規格藍圖與 [architecture-blueprint.md](docs/architecture-blueprint.md)（注意：該 YAML 為架構規格檔，非開箱即用 CLI 參數檔，須搭配 Phase 1 建立的 `io_uring` + Append-only Flush 引擎）啟動正式訓練；完成後在 `experiments/` 歸檔。

---

## 方向一故障自動降檔表

| 錯誤現象 | 立刻執行的處理動作 |
| :--- | :--- |
| **Apple Silicon 出現 OOM / Swap 暴增** | 依序降檔：① `seq_len` 減半（`512 → 256`）；② `micro_batch_tokens` 減半；③ `n_layers` 縮至 6–8 層、`d_model` 縮至 384 |
| **Mac 端 Muon 吞吐比 AdamW 慢 3–4 倍** | 檢查程式碼是否將 Newton-Schulz 放在 NumPy/CPU 執行，改回純 `mlx.core` GPU 實作 |
| **Loss 出現 `NaN` / Attention Logit 爆炸** | 開啟 `MuonClip`（QK-Clip）、確認 Engram 輸出投影為**零初始化**，並將骨幹學習率減半 |
| **Linux 系統內存被吃光 / OOM Kill** | 檢查是否誤用 `mmap` 映射大表；必須改用 `O_DIRECT + io_uring` 與顯式 LRU Cache |
