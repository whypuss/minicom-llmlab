# 實驗紀錄：Qwen3-VL-4B 在 M1 8 GB 的 `autoresearch` 盲測與天璣 9400 離線視覺手機代理實戰

* **日期**：2026-12-16
* **所屬路線**：`方向二（VLM 後訓練閘門 ＋ Android 真機視覺代理部署）`
* **硬體檔位與環境**：`Tier 0 — MacBook Air M1 8 GB (MLX 0.32.5, mlx-vlm 0.8.4)` → `vivo Android (Dimensity 9400, NDK 29, llama.cpp + libmtmd)`
* **相關產物**：`whyllm-qwen3-vl-agent`、`whypuss/whyllm` (`v5.0.0` → `v6.3.0`)

---

## 1. 實驗假設與目標
1. **訓練側**：驗證 M1 8 GB 能否在 **≤ 5.6 GB RAM** 紅線下對 `Qwen3-VL-4B-Instruct-4bit` 跑 `mlx-vlm` 視覺 SFT，並導入 Karpathy `autoresearch` 的「限時 10 分鐘 ＋ Before/After 自動 Keep/Revert 閘門」。
2. **部署側**：驗證 `Qwen3-VL-4B-Instruct` (`Q4_K_M.gguf` + `mmproj-Q8_0.gguf`) 透過 Android NDK 29 交叉編譯 `llama.cpp + libmtmd` 在天璣 9400 手機 **100% 離線** 執行跨 App 操作與貼文總結的真實效能與穩定度。

## 2. 資料與超參數摘要
* **基座**：`mlx-community/Qwen3-VL-4B-Instruct-4bit`（M1 評測/微調）；`Qwen/Qwen3-VL-4B-Instruct-GGUF`（`Q4_K_M` ~2.5 GB + `mmproj-Q8_0` ~0.5 GB，手機推論）
* **VLM 訓練入口（`mlx-vlm 0.8.4` 重要修正）**：`python -m mlx_vlm.train --task vlm --algorithm sft`（舊文檔的 `mlx_vlm.lora` 已不存在）
* **實驗預算**：單輪 10 分鐘限時 + 24 題 GUI Grounding / `<action>` 協議固定評測集

## 3. 硬體觀測數據
* **M1 8 GB 峰值記憶體**：
  * 推論評測峰值：**`3.71 GB`**
  * `mlx-vlm` SFT 訓練峰值：**`5.09 GB`**（嚴守 `≤ 5.6 GB` 安全紅線，零 Swap 崩潰）
* **Android 天璣 9400 真機（`armv8.2-a+dotprod+i8mm+fp16`、8 全大核 CPU）**：
  * 單純文字對話（`hi` / 工具呼叫）：**`3.7–5.8 秒`**
  * 視覺單步決策（截圖 `308px` + 長提示詞，6 核）：`36–52 秒/步`（易觸發 60 秒息屏鎖屏）
  * **優化後視覺單步決策**（截圖 **`252px` 寬 = 180 視覺 token** + 8 核 + 15 字極簡 `<thought>` + `n_ctx=2048` + `n_batch=n_ubatch=512` + **FlashAttention + Q8_0 KV Cache**）：降至 **`16.5–22.5 秒/步`**，可連續穩跑 10 步零 OOM、零掉無障礙、**0 MB 硬碟截圖寫入**（`takeScreenshot()` 純記憶體處理並即時 `recycle()`）。

## 4. 量化評測結果（`autoresearch` Keep / Revert 閘門）
| 指標（24 題手機 GUI 盲測集） | Baseline（原版未微調） | 10 分鐘 `mlx-vlm` SFT 後 | 變化與決策 |
| :--- | :---: | :---: | :---: |
| `<action>` 協議格式合規 | `24 / 24` (100%) | `24 / 24` (100%) | `+0.00` |
| 動作類型準確率 | `24 / 24` (100%) | `24 / 24` (100%) | `+0.00` |
| 螢幕座標 Grounding 命中 | `15 / 15` (100%) | `15 / 15` (100%) | `+0.00` |
| **綜合得分與閘門裁決** | **100.0 / 100** | **100.0 / 100** | **自動 `REVERT`（保留原版，免無效微調）** |

## 5. 關鍵發現與真機避坑總結（Takeaways）
1. **「開訓前先盲測」省下大量白工**：`Qwen3-VL-4B-Instruct` 原廠已具備極強 GUI Grounding 能力；在尚未收集到真實失敗案例前硬訓 LoRA 只會徒增過擬合風險。
2. **Android 真機 OOM 與背景殺進程（LMK）紅線**：
   * `n_ctx=4096 + n_ubatch=2048` 會在背景撐爆 5.5–6.5 GB RAM，遭 vivo OriginOS 強殺並連帶關閉無障礙服務；必須壓成 **`n_ctx=2048, n_batch=512, n_ubatch=512, FlashAttn=ON, KV=Q8_0`**（省 >2 GB），搭配 **`ForegroundService` + `WakeLock`** 才徹底穩定。
3. **`llama.cpp` 兩大隱形陷阱**：
   * **非因果視覺批處理上限**：單張圖 token 數必須 `<= n_ubatch`（252px 長螢幕 = 180 tokens < 512，安全且提速 2×）。
   * **純文字 `>512 tokens` 靜默失敗**：`llama_decode` 單次 batch 不可超過 `n_batch`，長文總結／事後復盤必須實作 **512-token Chunked Prefill**，否則靜默回空字串。
4. **用「混合感知 ＋ 四層記憶自寫 `SKILL.md` ＋ 人機接管示範」替代為每個 App 單獨微調**：
   * 純看 `252px` 截圖無法讀清小字貼文與瞬閃 Toast；加入 **Android 無障礙目標視窗樹（0ms 讀真實貼文與按鈕座標）＋ Toast 捕捉 ＋ 4 層記憶（工作／情節／長期／自寫 `SKILL.md`）＋ Skydive 風格插話糾偏與接管示範**，在零額外微調算力下即可跨 App（小紅書存圖、Threads 話題總結）自主執行並持續累積經驗。
