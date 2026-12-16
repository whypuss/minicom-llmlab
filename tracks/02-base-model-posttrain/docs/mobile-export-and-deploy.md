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

---

## 三、Android 天璣 9400（ARM64）`llama.cpp + libmtmd` VLM 真機部署避坑手冊

本節整理自 `whypuss/whyllm` 在 **vivo 天璣 9400 Android 真機** 實際部署 `Qwen3-VL-4B-Instruct`（`Q4_K_M.gguf` + `mmproj-Q8_0.gguf`）與 `Qwen3-1.7B` 原生 C++17 引擎所踩過的 6 個致命地雷：

### 1. Android NDK 29 交叉編譯最佳旗標（吃滿天璣 9400 全大核）
```bash
cmake -B build-android-arm64 \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-30 \
  -DGGML_NATIVE=OFF \
  -DGGML_LLAMAFILE=OFF \
  -DCMAKE_C_FLAGS="-march=armv8.2-a+dotprod+i8mm+fp16 -O3" \
  -DCMAKE_CXX_FLAGS="-march=armv8.2-a+dotprod+i8mm+fp16 -O3" \
  -DBUILD_SHARED_LIBS=ON
```
* **執行緒數**：天璣 9400 為 **8 顆全大核（1×X925 + 3×X4 + 4×A720，無小核）**，`n_threads` 與 `n_threads_batch` 設為 **`8`** 比 6 核可再提速 ~25%。
* **體積瘦身**：打包進 APK 前用 NDK `llvm-strip --strip-unneeded` 剝離 `.so` 偵錯符號，整包 APK 可壓在 ~14 MB。

### 2. 防 vivo OriginOS / Android LMK 背景殺進程（掉模型＋自動關無障礙）
在 12–16 GB RAM 手機上，若將 `n_ctx=4096` 與 `n_ubatch=2048` 同時開滿，背景運行 VLM 時峰值會衝到 5.5–6.5 GB，切到目標 App 幾秒內就會被系統強殺（並連帶關閉無障礙服務）。**已驗證的穩定配置**：
```cpp
llama_context_params cparams = llama_context_default_params();
cparams.n_ctx           = 2048;                         // 足夠單步視覺決策與復盤/總結
cparams.n_batch         = 512;
cparams.n_ubatch        = 512;                          // 比 2048 省下 >1.5 GB 計算暫存
cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
cparams.type_k          = GGML_TYPE_Q8_0;               // KV Cache 減半幾乎無損
cparams.type_v          = GGML_TYPE_Q8_0;
```
* **Android 系統層保活三件套**：
  1. `AndroidManifest.xml` 加上 `android:largeHeap="true"`；
  2. 載入模型後啟動輕量 `ForegroundService`（Android 14+ 用 `FOREGROUND_SERVICE_TYPE_SPECIAL_USE`）提高 OOM 存活優先權；
  3. 多步視覺代理期間取得 `PowerManager.WakeLock`（`SCREEN_BRIGHT_WAKE_LOCK`），防止 60 秒自動息屏鎖屏進入 `com.android.systemui` 導致後續點擊全部失效。

### 3. `llama.cpp` 兩大隱形地雷（必修！）
* **地雷 A — 純文字 Prompt `> 512 tokens` 靜默回空字串**：`llama_decode` 單批不可大於 `cparams.n_batch (512)`。做長文總結或任務後復盤時，必須以 **512-token Chunked Prefill** 分批送入 `llama_decode`，只在最後一個 token 打開 `logits = 1`。
* **地雷 B — Qwen3-VL 非因果視覺批處理上限與截圖縮放**：
  * `mtmd_helper_eval_chunks` 要求單張圖的視覺 token 數 `<= n_ubatch (512)`。
  * 手機長螢幕截圖（約 `1:2.2`）縮放至 **`252px` 寬** 並對齊 **28 的倍數**（`252 × 560` → **180 視覺 token**），既遠低於 512 上限，又能將天璣 9400 CPU 單步視覺推論壓到 **16.5–22.5 秒**。
  * 解碼下一步 token 時顯式傳遞 `batch.pos[0] = n_past` 對齊 Qwen3-VL 的 M-RoPE 位置。

### 4. 手機端 0 硬碟截圖與混合感知架構（4B 小模型實戰關鍵）
* **0 MB 硬碟磨損截圖**：Android 11+ 在 `accessibility_service_config.xml` 宣告 `android:canTakeScreenshot="true"`，用 `takeScreenshot()` 直接從 `HardwareBuffer` 轉純記憶體 RGB 陣列並於 `finally` 立即 `recycle()` 與關閉 buffer，完全不寫檔。
* **座標 1:1 對齊**：點擊／長按座標務必使用 `WindowManager.getMaximumWindowMetrics().getBounds()`（實體全螢幕含狀態列／導覽列），不可用 `DisplayMetrics.heightPixels`（會向上偏移 5–8%）。
* **懸浮監控窗不干擾視窗偵測**：使用 `TYPE_ACCESSIBILITY_OVERLAY`（免額外懸浮窗權限），截圖前隱藏 70ms；讀取前景 App 與 UI 樹時改由 `getWindows()` 過濾掉自身浮窗與 `systemui`，並同時抽取 **按鈕座標 + 貼文正文（零 OCR）+ Toast 系統提示事件**，大幅補強 4B 小模型在低解析度截圖上的閱讀能力。

### 5. 自寫 C++17 ARM64 NEON 推論加速實證（適用 0.5B–2B `.safetensors`）
若不經 GGUF、直接以 `mmap` 讀取 MLX 4-bit `.safetensors`（如 `Qwen3-1.7B`）：
* **常駐 System-Prompt KV Cache**（免每輪重算 200+ 固定前綴 token）＋ **暫存器級 `vfmaq_f32` 解包** ＋ **預先分配可重用 Scratch Buffer** ＋ **JNI 逐字串流回呼**，在天璣 9400 上實測可將首輪與後續輪延遲加速 **10–47×**（~2.25 秒出結果）。
