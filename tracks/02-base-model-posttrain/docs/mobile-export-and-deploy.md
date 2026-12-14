# 手機端匯出與真機部署指南（GGUF / llama.cpp / MNN / ExecuTorch）

當你透過 Track 2（MLX 4-bit QLoRA / OPD / GRPO）完成小模型後訓練，本文件指導你將模型無損匯出並部署到 **iOS / Android 手機**，同時為銜接 **Track 1（Mobile 512K–1M Flash KV）** 做好準備。

---

## 一、為何推薦「融合 FP16 → 目標格式量化」兩步匯出？

直接在 4-bit 基座上硬融合小數值 LoRA 容易被二次量化捨入吃掉更新量。標準無損匯出流程為：

### Step 1：先反量化融合為乾淨的 FP16/BF16 模型（需 ~4 GB 暫存空間，建議輸出至 `$MINICOM_OUTPUT_DIR`）
```bash
mlx_lm.fuse \
  --model mlx-community/Qwen3.5-2B-MLX-4bit \
  --adapter-path ./adapters/m1_qlora_run1 \
  --save-path "${MINICOM_OUTPUT_DIR:-./outputs}/qwen35-2b-fused-fp16" \
  --de-quantize
```

### Step 2：依目標手機 Runtime 轉換與量化（二選一）

#### 選項 A：`llama.cpp`（GGUF，iOS Metal / Android Vulkan，最容易接入 Track 1 `FlashKVPager`）
```bash
# 1. 將融合後的 HF/Safetensors 轉為 FP16 GGUF
python3 /path/to/llama.cpp/convert_hf_to_gguf.py \
  "${MINICOM_OUTPUT_DIR:-./outputs}/qwen35-2b-fused-fp16" \
  --outfile "${MINICOM_OUTPUT_DIR:-./outputs}/qwen35-2b-f16.gguf" \
  --outtype f16

# 2. 量化為手機黃金檔 Q4_K_M（2B 約 ~1.3 GB）
/path/to/llama.cpp/build/bin/llama-quantize \
  "${MINICOM_OUTPUT_DIR:-./outputs}/qwen35-2b-f16.gguf" \
  "${MINICOM_OUTPUT_DIR:-./outputs}/qwen35-2b-q4_k_m.gguf" \
  Q4_K_M
```

> **8K–128K 純 RAM 長上下文小技巧**：在 `llama.cpp` 推論啟動參數加上 `-ctk q4_0 -ctv q4_0`（4-bit KV Cache），搭配 Qwen3.5 混合注意力，128K 上下文可直接常駐手機 RAM（< 400 MB），免碰硬碟！若要攻克 **512K–1M+**，則進入 [`../../01-mobile-flash-kv/RUNBOOK.md`](../../01-mobile-flash-kv/RUNBOOK.md)。

#### 選項 B：Alibaba `MNN`（Android OpenCL/Vulkan 與 iOS Metal 端側極速框架）
* 使用 `MNN` 官方 `llmexport.py` 將 Step 1 融合後的 FP16 目錄轉換為 MNN 4-bit 權重，並開啟端側 KV 量化。

---

## 二、手機真機必測 5 項驗收指標（缺一不可）

部署上真機後，務必記錄以下 5 項指標並填入 `experiments/TEMPLATE.md`：

| 指標 | 建議安全門檻（8 GB 手機 / 2B 模型） | 觀測工具 |
| :--- | :--- | :--- |
| **峰值 App RAM** | **≤ 2.5–2.8 GB**（iOS 嚴防觸發 Jetsam 強殺） | Xcode Memory Gauge / `adb shell dumpsys meminfo` |
| **首字延遲（TTFT, 4K prompt）** | **< 3–5 秒**（超長文務必採 Chunked Prefill） | 推論引擎內建計時 |
| **持續解碼速度（Decode tok/s）** | **≥ 20–35 tok/s** | 連續生成 512 tokens 平均值 |
| **15 分鐘連續發熱降頻幅度** | 掉速 **< 30%** 且機身不過熱鎖頻 | 連跑 10 輪長對話前後對比 `tok/s` |
| **量化後品質回歸** | 相比 MLX FP16 融合版，核心測集掉分 **< 2%** | 用相同 `valid.jsonl` 抽測 10–20 題盲測 |
