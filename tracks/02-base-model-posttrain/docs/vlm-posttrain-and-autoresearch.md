# VLM 後訓練、抗遺忘紅線與 `autoresearch` 自動 Keep/Revert 閘門指南（M1 8 GB 實戰）

本指南總結自真實硬體實測（[`experiments/2026-12-15_track2_tier0-m1-8gb_forgetting-gemma270m-vs-qwen3-1.7b.md`](../../../experiments/2026-12-15_track2_tier0-m1-8gb_forgetting-gemma270m-vs-qwen3-1.7b.md) 與 [`experiments/2026-12-16_track2_tier0-m1-8gb_qwen3-vl-4b-autoresearch-dimensity9400.md`](../../../experiments/2026-12-16_track2_tier0-m1-8gb_qwen3-vl-4b-autoresearch-dimensity9400.md)），旨在徹底杜絕低階硬體微調最常見的兩大浪費：**「把原模型智商訓壞（災難性遺忘）」**與**「基座本來就會卻白練一輪」**。

---

## 一、小模型抗遺忘 4 條鐵律（`0.27B–4B` 必守）

實測對照：`Gemma-3-270M` 跑 800 步純單一格式數學資料（`val_loss=0.007`）後**閒聊全毀**（問「你是誰」回 `355`）；而 `Qwen3-1.7B` 採溫和配方後 **100% 保留中英對話與數學推理智商**，同時精準學會 `<tool>` 手機控制。

| 項目 | 危險做法（易災難性遺忘） | 安全實戰紅線（推薦） |
| :--- | :--- | :--- |
| **資料配比** | 100% 單一輸出格式（例如只輸出純數字或單行 JSON） | **必混 `≥ 30%` 通用對話／推導錨點樣本**，維持原有語言分布 |
| **學習率 (`lr`)** | `1e-4` ～ `3e-4`（對 0.3B–2B 過猛） | **`2e-5` ～ `3e-5`**（搭配 warmup 與 cosine decay） |
| **訓練步數** | 盲目追到 `val_loss < 0.02`（800+ iters） | **`150–300 iters` 收斂即停**，靠外部盲測分而非低 Loss 決定是否繼續 |
| **驗收門檻** | 只看新任務 10 題是否全過 | **雙軌必測**：新任務提升 **且** 通用閒聊／基礎推理回歸掉分 **`≤ 2%`** |

---

## 二、Apple M1 8 GB 原生 `mlx-vlm` 4-bit VLM 訓練實戰

在 **8 GB 統一記憶體（安全天花板 `≤ 5.6 GB`）** 上，`mlx-community/Qwen3-VL-4B-Instruct-4bit` 已實測可在不觸發 Swap 死機的情況下完成推論（峰值 **3.71 GB**）與 SFT 訓練（峰值 **5.09 GB**）。

### 必避 3 個工程坑
1. **`mlx-vlm 0.8.4+` 訓練指令已更名**：不是 `mlx_vlm.lora`，必須使用：
   ```bash
   python -m mlx_vlm.train \
     --model mlx-community/Qwen3-VL-4B-Instruct-4bit \
     --task vlm \
     --algorithm sft \
     --dataset ./data/vlm_gui_sft \
     --output-path "${MINICOM_OUTPUT_DIR:-./outputs}/qwen3_vl_adapter" \
     --learning-rate 2e-5 \
     --batch-size 1 \
     --iters 100 \
     --grad-checkpoint
   ```
2. **外接 ExFAT 磁碟分流紅線**：
   * `HF_HOME`、大型資料集與輸出權重一律放外接硬碟（如 `/Volumes/Lexar/MacOffload/`）。
   * **`.venv`、`.git` 與 `UV_CACHE_DIR` 嚴禁放 ExFAT**（ExFAT 不支援內部軟連結與 Unix 權限），必須留在內建 APFS。
3. **自寫 MLX 訓練迴圈 `@mx.compile` 坑**：追蹤模型與優化器狀態時必須顯式指定 `@partial(mx.compile, inputs=state, outputs=state)`，否則會拋出 `Attempting to eval an array without a primitive`。

---

## 三、`autoresearch` 雙軌 Keep / Revert 自動閘門

借鏡 Karpathy [`autoresearch`](https://github.com/karpathy/autoresearch) 的「固定時間預算 ＋ 嚴格指標裁決」範式，本倉庫提供零額外依賴腳本 [`../scripts/autoresearch_gate.py`](../scripts/autoresearch_gate.py)：

```text
Step 1: 跑 Baseline（Before）雙軌評測 ──► 若原版 task_score ≥ 99.0 ──► 直接 SKIP（免白練！）
                 │
                 ▼ (有進步空間)
Step 2: 限時算力預算（如 600 秒）執行 QLoRA / SFT
                 │
                 ▼
Step 3: 跑訓練後（After）雙軌評測
                 │
      ┌──────────┴──────────┐
      ▼                     ▼
task 提升 ≥ min_gain     未達標 或 anchor 掉分 > max_drop（抓出災難性遺忘！）
且 anchor 無明顯掉分            │
      │                     ▼
      ▼              自動執行 REVERT（刪除劣質 Adapter，保留原基座）
   KEEP 新權重
```

### 使用範例
```bash
# 先跑內建自測驗證 4 種閘門決策邏輯（< 1 秒，零下載）
python3 tracks/02-base-model-posttrain/scripts/autoresearch_gate.py --self-test

# 實際接入你的評測與訓練腳本（eval 腳本最後一行輸出 JSON：{"task_score": 82.0, "anchor_score": 96.0}）
python3 tracks/02-base-model-posttrain/scripts/autoresearch_gate.py \
  --eval-cmd "python3 eval_dual_track.py --adapter ./adapters/run1" \
  --train-cmd "bash train_gentle_lora.sh" \
  --adapter-dir ./adapters/run1 \
  --timeout-sec 600 \
  --min-gain 2.0 \
  --max-anchor-drop 2.0
```

---

## 四、何時改用「推理側四層記憶 + 自寫 `SKILL.md`」取代微調？

在手機端視覺代理（如跨小紅書、Threads、抖音、淘寶等數十個長尾 App 操作）場景，實測顯示：
* **`Qwen3-VL-4B` 原版已具備 100/100 的基礎點擊 Grounding 與協議遵循能力**，但遇到個別 App 隱藏手勢（如長按存圖）或介面變化時容易卡住。
* **錯誤做法**：每換一個 App 就截幾百張圖重新微調一次權重（耗時且極易遺忘前一個 App）。
* **正確做法（Zero-Retrain Continual Learning）**：
  1. **Layer 1 工作記憶**：最近 4 步滑動視窗 ＋ 像素變化率卡死偵測。
  2. **Layer 2 情節記憶 (`episodes.jsonl`)**：成功與失敗任務皆做 1 次純文字復盤。
  3. **Layer 3 長期個人記憶 (`USER_MEMORY.md`)**：紀錄使用者跨 App 偏好（如「優先挑靜態圖」）。
  4. **Layer 4 自寫技能庫 (`skills/*.md`)**：每次任務後由模型自動撰寫／迭代該 App 的 `SKILL.md`（失敗只追加「避坑教訓」，絕不覆蓋成功步驟），並搭配真人接管示範錄製——**只有在收集到大量真實失敗案例、且連記憶與提示都無法修正的系統性視覺盲區時，才啟動新一輪 `autoresearch` 溫和微調**。
