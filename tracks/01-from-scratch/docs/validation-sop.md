# 方向一漸進式驗證 SOP（先測硬體實盤，再做小規模 A/B，最後才擴容）

嚴格禁止一上來就寫 1.5B + 20B 完整工程。請根據你的硬體平台，選擇 **分支 A（Apple Silicon MLX 快速驗證）** 或 **分支 B（Linux 單卡 + NVMe 完整四階段）**。

---

## 分支 A：Apple Silicon（Tier 0 / 1B / 2）10 分鐘快速驗證路線

適用於 M1 8 GB（縮到 30M–60M）、Mac 16–32 GB（160M–400M）或 Mac 64–128 GB（0.8B–1.5B）。

### Step A0：環境與磁碟空間檢查
1. 確認剩餘磁碟空間 ≥ 15 GB（否則請先參考 `tracks/02-base-model-posttrain/scripts/setup_external_cache.sh` 將快取導向外接碟）。
2. 確認使用原生 **MLX**（嚴禁 PyTorch MPS）。
3. 確認模型記憶體設定不超過實體統一記憶體的 **75%**（8 GB Mac 控制在 ≤ 5.5 GB）。

### Step A1：固定時間預算（5 分鐘）對照實驗
參考 `reowens/autoresearch-mlx` 或 `matt-k-wong/autoresearch_mlx_mkw`，在同語料、同 5 分鐘牆鐘時間內對比三組：
* **Run 1（Baseline）**：標準 PreNorm Transformer + `AdamW`
* **Run 2（優化器升級）**：同架構 + **純 Metal GPU `Per-Head Muon`**（務必確認正交化不回退 CPU）
* **Run 3（完整省算力骨幹）**：`Block AttnRes` + `3:1 Gated DeltaNet / K=V` + **純 GPU `Per-Head Muon`** + `@mx.compile`

**驗收指標**：記錄真實 `tok/s`、峰值統一記憶體（觀察 `Activity Monitor` Memory Pressure 是否全程綠燈無 Swap）與 `val_bpb` / `val_loss`，填入 `experiments/`。

### Step A2（選配，Tier 0 M1 趣味支線）：ANE 零 GPU 對照
若想測試 M1 閒置 16 核 ANE：克隆 `mechramc/Orion` 或 `ncdrone/autoresearch-ANE`，以 `SEQ=512`、50M–67M 規模實測 `ms/step` 與整機功耗，驗證是否觸及片上 SRAM 性能懸崖。

---

## 分支 B：Linux 單卡 + NVMe Engram 四階段 SOP（Tier 1A）

### Phase 0：裸盤 `io_uring + O_DIRECT` 真實門檻壓測（30 分鐘）
直接執行：
```bash
bash tracks/01-from-scratch/scripts/benchmark_fio_phase0.sh /path/to/nvme_testfile
```
**硬性驗收門檻**：
* 持續 10 分鐘 4KiB 隨機讀（`iodepth=64`, `direct=1`, `ioengine=io_uring`）：
  * **IOPS > 120K**
  * **P99 讀延遲 < 300 μs**
* 8 GB 順序寫入（`bs=1m`）：記下緩外持續寫速，決定 MemTable Flush 週期 $K$（建議使單次沖刷耗時 < 5 秒）。
* 若實盤未達標，請勿強行進入 Phase 1（改用更大 Host RAM 或雲端實例）。

### Phase 1：C/Rust + PyTorch `io_uring` 預取微基準（1–2 天）
* 實作 `EngramPage4K` 二進位檔（用 `fallocate` 預分配連續空間）與雙緩衝非同步預取器。
* 在真實 Token 流（`Micro-batch = 4,096`）上實測：
  * 8 GB Hot Cache 真實命中率（目標 ≥ 75%）。
  * 單步穿透至 NVMe 的真實 4KiB 讀次數與牆鐘耗時（目標 **< 50 ms**）。

### Phase 2：150M 迷你骨幹對照實驗（3–5 天）
在同等 FLOPs 與語料（2B–5B Tokens）下對比四組：
1. **Baseline A**：純 150M 稠密 Transformer + AdamW。
2. **Baseline B**：150M + `Per-Head Muon` + `Block AttnRes`（或 `mHC`）+ `Gemma 4 (5:1 / K=V)`。
3. **Experiment C**：Baseline B + 2B NVMe Engram（帶 RAM Write-Back MemTable，每 256 步沖刷），核驗 Lazy Adam 延遲寫回是否導致 Loss 震盪。
4. **Experiment D（選配）**：將 Baseline B 最後 10% 預算改為 **GLM-5.4 Loop Continued Training**，確認推理任務增益與思考長度變化。

### Phase 3：1.5B 骨幹 + 20B NVMe Engram 正式擴容
* 鎖定 Phase 2 驗證通過的學習率比例（骨幹 Muon vs. Engram $5\times$ Lazy Adam、Weight Decay = 0、Embedding Dropout 10%–15%）。
* 推論階段疊加 **2-bit Engram 量化**（~5.5 GB 直接常駐 RAM）與 **Google TurboQuant**（3-bit KV 壓縮）驗證單機端到端吞吐。
