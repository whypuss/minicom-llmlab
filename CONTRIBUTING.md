# 持續更新指南（Maintenance SOP）

本倉庫設計為可長期演進的「低階硬體訓練知識庫與實戰腳手架」。每次出現新論文、新開源框架、新硬體或完成一次新實驗，請依以下標準流程更新，確保倉庫不膨脹、結構不發散。

---

## 一、三種日常更新情境

### 1. 收錄新論文或開源項目
1. 先用第一性原理審計：**它省的是哪一種瓶頸（FLOPs / 記憶體 / 帶寬 / 資料量 / 遺忘率）？對低階硬體有無未披露限制？**
2. 追加到 [`docs/papers-and-repos-registry.md`](docs/papers-and-repos-registry.md) 對應分類。
3. 若影響選型優先級，同步更新 [`docs/decision-matrix.md`](docs/decision-matrix.md) 與對應路線的 `README.md`。
4. 在 [`CHANGELOG.md`](CHANGELOG.md) 紀錄本次更新。

### 2. 新增一次實機實驗
1. 複製 [`experiments/TEMPLATE.md`](experiments/TEMPLATE.md) 為 `experiments/YYYY-MM-DD_<track>_<tier>_<slug>.md`。
2. 填入真實硬體數據（峰值記憶體、是否 Swap、`tok/s`、評測分數）。
3. 在 [`experiments/README.md`](experiments/README.md) 的實驗總表加上一行索引。
4. 若發現新的最佳安全參數（例如新的 `max_seq_length` 或 `batch_size`），回寫進 `tracks/*/configs/`。

### 3. 升級或切換目標硬體（例如新手機晶片 / UFS / 雲端訓練卡）
1. 在 [`tracks/01-mobile-flash-kv/scripts/mobile_kv_budget_calc.py`](tracks/01-mobile-flash-kv/scripts/mobile_kv_budget_calc.py) 的 `PRESETS` 補上新手機或裝置預設。
2. 視需要在對應 Track 的 `configs/` 新增該硬體的 YAML 設定檔。

---

## 二、倉庫衛生守則（防止 Git 爆肥）

* **絕不提交**大型權重（`*.safetensors`, `*.gguf`, `*.bin`, `*.pt`, `*.npz`）、原始資料集（`data/`）與快取目錄——`.gitignore` 已預設攔截。
* 大檔案一律放外接硬碟或雲端物件存儲，倉庫內只保留**文字知識、設定檔、可複現腳本與輕量實驗紀錄**。
* Commit 建議前綴：
  * `docs(papers): ...`（新增論文整理）
  * `feat(track1): ...` / `feat(track2): ...`（新增腳本、原型或設定檔）
  * `exp(tier0): ...`（新增實機實驗紀錄）
  * `chore: ...`（維護與結構整理）
