# 資料清洗、OPD 線上蒸餾與可驗證 RL（GRPO）管線

在低階硬體上，**「資料密度 × 後訓練演算法」對最終模型智商的影響，遠大於硬體調優帶來的 15% 吞吐增益**。本文件將 **Anthropic (2026.12)**、**Meta MobileLLM-R1/R2** 與 **GLM-5** 的實證結論落地成標準三階段管線。

---

## 一、階段 1：源頭資料清洗（Anthropic 1%–3% 止損原則）

Anthropic 實證指出：僅過濾掉 **0.15%–3%** 的低質／高風險／格式損壞數據，就能消除絕大部分後期怎麼微調也洗不掉的頑固偏差。

### 必檢清單（已內建於 `scripts/filter_dataset.py`）
1. **精確與近似去重**：移除完全重複或極高重疊的 Prompt/Response（避免小模型在幾千筆資料上背誦過擬合）。
2. **拒絕「低資訊噪聲」**：剔除過短回覆、重複鬼打牆（N-gram repetition）、未閉合代碼塊、亂碼與教師模型莫名拒答（如 `"As an AI language model..."`）。
3. **格式與角色對齊**：強制統一為標準 `messages`（`system` / `user` / `assistant`）JSONL 格式，確保單筆長度不超過目標訓練 `max_seq_length`（避免靜默截斷把正確答案切掉）。
4. **保留難題分佈**：參考 MobileLLM-R1/R2 經驗，不要塞滿簡單常識問答，刻意提高**多步邏輯、代碼除錯、結構化輸出與邊界案例**的佔比。

---

## 二、階段 2：On-Policy 知識蒸餾（OPD，取代純 SFT）

### 為什麼 OPD 比傳統離線 SFT 強且省算力？
* **傳統 SFT（Off-Policy）**：讓小模型硬背教師模型的長回答，推理時一旦小模型自己生成出稍微偏離的 token，就會因曝光偏差（Exposure Bias）一路崩潰。
* **On-Policy Distillation（OPD，Meta MobileLLM-R2 / GLM-5 / DeepSeek-V4）**：
  1. 先讓**學生小模型自己生成回答**（On-Policy Rollout）。
  2. 由**強教師模型**對學生生成的軌跡進行打分、修正或提供 Token-level Logits / 改寫後的對比正樣本（亦可簡化為 **Iterative DPO / Online DPO** 或 **Rejection Sampling + 教師糾錯**）。
  3. 再用這批「學生自己常犯錯的針對性資料」回訓學生。

### 低階硬體落地的「窮人版 OPD」流程（M1 8 GB 就能跑）
不需要在本地同時載入超大教師模型：
1. **Round 0（冷啟動 SFT）**：用 1,000–2,000 筆清洗後的教師範例做 4-bit QLoRA SFT，讓小模型學會基本格式。
2. **Round 1（本地學生採樣）**：用剛剛訓好的 1B–3B 小模型，在 2,000 道新題目上各生成 2–4 份回答（在 M1 MLX 推論很快）。
3. **Round 2（自動化/教師批改）**：
   * 有客觀標準答案的任務（代碼/數學/JSON schema）→ 直接跑本地沙盒測試腳本自動篩出「答對 vs 答錯」配對！
   * 開放式任務 → 批次呼叫雲端強模型 API 挑出錯誤處並給出最小改動版正確答案。
4. **Round 3（對齊更新）**：把「學生答錯的樣本（Rejected）」與「修正後/答對的樣本（Chosen）」送進 `mlx-lm-lora` 跑 **DPO / ORPO / Online DPO**，或對多階段轉換使用 **GLM-5 跨階段蒸餾** 避免遺忘舊能力。

---

## 三、階段 3：可驗證獎勵強化學習（Verifiable RL / GRPO）

Anthropic 指出：2026 年後小模型在數學、代碼與工具調用上的跨級躍升，核心來自**可驗證獎勵的 RL**（無需昂貴人類標註 Reward Model）。

### 適用任務（有明確程式化 Verifier）
* **程式碼生成 / 修復**：執行單元測試（`pytest`）通過即 Reward = 1。
* **數學 / 邏輯計算**：比對最終標準答案 + 格式標籤（`<think>...</think>` + 最終值）。
* **結構化提取 / Tool Calling**：驗證 JSON Schema 與必要欄位完全合法。

### 在低階硬體跑 GRPO 的調參紅線（見 `configs/mlx_m1_8gb_grpo.yaml`）
* 使用 **`mlx-lm-lora`** 內建的 **`GRPO` / `Dr.GRPO`**（免除 Critic Model，記憶體直接省一半！）。
* **Group Size 壓小**：在 8 GB Mac 上先設 `group_size: 4`（不要直接開 16）。
* **嚴控生成上限**：`max_completion_length: 256–512`（防止小模型陷入無意義超長思考拖垮時間與記憶體）。
* **先 SFT 再 GRPO**：若基座完全不會按格式作答，直接上 GRPO 會因獎勵長期為 0 而無法收斂。
