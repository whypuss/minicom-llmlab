# 實驗紀錄本（Experiments Log）

> 所有在本機（M1 8 GB、Linux 單卡、高階 Mac 或雲端租卡）執行的基準測試與訓練實驗，皆統一歸檔於此，避免重複踩坑並作為後續版本迭代的量化依據。

## 命名規範

建議檔名格式：`YYYY-MM-DD_<track>_<tier>_<short-slug>.md`

範例：
* `2026-12-14_track2_tier0-m1-8gb_qwen1.5b-qlora-sft.md`
* `2026-12-15_track1_tier0-m1-8gb_50m-muon-vs-adamw.md`
* `2026-12-20_track1_tier1a-linux_phase0-nvme-fio.md`

請複製 [`TEMPLATE.md`](TEMPLATE.md) 開始記錄第一次實驗。

---

## 實驗總表

| 日期 | 路線 | 硬體檔位 | 模型 / 方法 | 關鍵指標（Loss / BPB / Score） | 峰值記憶體 & 速度 | 結論連結 |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| 2026-12-15 | 方向二（邊界驗證） | Tier 0 (M1 8GB) → 天璣 9400 | 從零訓練 57K / 5M vs. 確定性 CAS | 5M 長算式易崩潰；CAS 差分測試 **5,000/5,000 (100%)** | `<1.2 GB`；CAS `0.35 ms` vs 5M `41–81 ms` | [from-scratch-5m-vs-cas.md](2026-12-15_track2_tier0-m1-8gb_from-scratch-5m-vs-cas.md) |
| 2026-12-15 | 方向二（防遺忘） | Tier 0 (M1 8GB) → 天璣 9400 | `Gemma-3-270M` (800步) vs `Qwen3-1.7B` (200步 `lr=3e-5`) | 270M 過擬合智商全毀；1.7B **對話/應用題/工具全過** | M1 `<4.5 GB`；NEON KV 快取 **10–47× 提速 (~2.25s)** | [forgetting-gemma270m-vs-qwen3-1.7b.md](2026-12-15_track2_tier0-m1-8gb_forgetting-gemma270m-vs-qwen3-1.7b.md) |
| 2026-12-16 | 方向二（VLM + 代理） | Tier 0 (M1 8GB) → 天璣 9400 | `Qwen3-VL-4B` (`mlx-vlm` + `autoresearch` + `llama.cpp/libmtmd`) | Baseline **100/100 → 自動 REVERT**；真機跑通跨 App 視覺代理 | M1 訓練 **`5.09 GB`**；手機 **`16.5–22.5s/步` (0 MB 磁碟截圖)** | [qwen3-vl-4b-autoresearch-dimensity9400.md](2026-12-16_track2_tier0-m1-8gb_qwen3-vl-4b-autoresearch-dimensity9400.md) |
