# 常用開源數據集總表（Datasets Registry，持續更新）

> 本表專為**低階硬體小模型訓練**篩選，將 Hugging Face 生態中最具代表性的開源數據集按**方向一（從頭訓練）**與**方向二（基座後訓練）**分類，並標註建議抽樣規模與硬體避坑提醒。

---

## 一、低階硬體使用數據集的 4 條鐵律

1. **絕對不要直接全量下載 TB 級語料**：預訓練集（如 FineWeb / FineWeb2）動輒數百 GB 到 20 TB，低階硬體務必使用 **`streaming=True`** 或僅拉最小樣本子集（如 `sample-10BT`）。
2. **內建硬碟緊張時先導向外接碟**：執行 `source tracks/02-base-model-posttrain/scripts/setup_external_cache.sh /Volumes/YourExternalDrive`，避免 `HF_DATASETS_CACHE` 塞爆系統碟。
3. **方向二「寧缺勿濫」**：8 GB Mac 跑 QLoRA / OPD，**2,000–10,000 筆極高純度樣本**的效果遠勝 20 萬筆未清洗的雜亂數據；送進訓練前務必過一次 [`filter_dataset.py`](../tracks/02-base-model-posttrain/scripts/filter_dataset.py)。
4. **多階段課程配比（借鑑 SmolLM2/3 & MobileLLM）**：先打好通用語言/教育底子，中後期再調高數學、代碼與長思維鏈比例，比從頭亂混更省算力。

---

## 二、方向一：從頭訓練（Pretraining & 架構實驗）常用數據集

| 數據集（Hugging Face ID） | 規模 / 類型 | 核心特色與用途 | 適用硬體檔位 | 低階硬體實戰建議 |
| :--- | :--- | :--- | :---: | :--- |
| **`roneneldan/TinyStories`** | ~500 MB / 簡化英文故事 | 詞彙與語法乾淨，**30M–50M 玩具模型幾分鐘即可看到明顯收斂** | **Tier 0 (M1 8 GB)** | 驗證 `AdamW` vs `Muon` / `Block AttnRes` / `ANE` 的首選起點 |
| **`HuggingFaceFW/fineweb-edu`** | 1.3T Tokens（含 `sample-10BT`）/ 英文教育網頁 | 用 Llama 3-70B 教育品質分類器精篩，同等算力下大幅拉升 MMLU / ARC | **Tier 0 – Tier 2** | 低階硬體請指定 `name="sample-10BT"` + `streaming=True` |
| **`HuggingFaceTB/cosmopedia-v2`** | ~39B Tokens / 合成教科書與講義 | 高知識密度合成教材（與 SmolLM 配套），幫小模型快速補常識 | **Tier 0 – Tier 2** | 適合混入 20%–30% 提升小模型早期收斂速度 |
| **`HuggingFaceTB/smollm-corpus`** | 精選混合語料 / Web + 教材 + Python | Hugging Face 官方打包好的小模型預訓練配方（FineWeb-Edu + Cosmopedia + Python-Edu） | **Tier 1 / Tier 2** | 想跳過手動配比可直接串流此合集 |
| **`HuggingFaceFW/fineweb-2`** | ~20 TB / **1,000+ 語言**（含繁簡中文） | 基於 `datatrove` 逐語言定製去重與過濾，附叢集權重元數據 | **Tier 1 / Tier 2** | **切勿全量下載**！只拉指定語言子集（如 `cmn_Hant` / `cmn_Hans`）並開串流 |
| **`HuggingFaceTB/finemath`** | 數百億 Tokens（`finemath-3plus` / `4plus`）/ 數學推導 | 專精網頁數學解題與證明，顯著拔高小模型數學基準 | **Tier 1 / Tier 2** | 建議在 Mid-training（中後期退火階段）拉高權重 |
| **`HuggingFaceFW/finepdfs`** | 兆級 Tokens / 複雜 PDF 清洗語料 | 經版面解析、OCR 與品質過濾的長文檔知識庫 | **Tier 1 / Tier 2** | 適合長上下文擴展（4K → 32K/128K）階段 |

---

## 三、方向二：用基座訓練（SFT / OPD / DPO / GRPO）常用數據集

### 1. 指令微調與多輪對話（SFT）
| 數據集（Hugging Face ID） | 規模 / 類型 | 核心特色與用途 | 適用硬體檔位 | 低階硬體實戰建議 |
| :--- | :--- | :--- | :---: | :--- |
| **`HuggingFaceTB/smoltalk`** | ~1M 筆 / 多元指令與對話 | 專為 **SmolLM (135M–1.7B)** 打造，整合 Magpie、推理與格式改寫 | **Tier 0 – Tier 2（首選）** | M1 8 GB 抽樣 5K–20K 筆即可快速完成冷啟動 SFT |
| **`HuggingFaceTB/smoltalk2`** | 多階段合集（Mid / SFT / Preference） | 與 **SmolLM3 (3B)** 配套，完整支援 **工具調用、多語言與 `think / no_think` 雙模式** | **Tier 0 – Tier 2（首選）** | 按任務挑選對應子集（不要整包硬灌） |
| **`HuggingFaceH4/ultrachat_200k`** | ~200K 筆 / 多輪對話 | 經典乾淨的多輪對話基準資料集，適合打通對話流暢度 | **Tier 0 – Tier 2** | 過濾超長對話（> 1024 tokens）後抽樣使用 |

### 2. 推理蒸餾與思維鏈（OPD / CoT SFT）
| 數據集（Hugging Face ID） | 規模 / 類型 | 核心特色與用途 | 適用硬體檔位 | 低階硬體實戰建議 |
| :--- | :--- | :--- | :---: | :--- |
| **`open-r1/OpenR1-Math-220k`** | ~220K 題 / 數學 CoT 蒸餾 | 由 DeepSeek-R1 生成並經驗證過濾的數學分步推理軌跡 | **Tier 0 – Tier 2** | 8 GB Mac 建議篩選答案長度 ≤ 1,024 tokens 的精簡軌跡，防止截斷 |
| **`open-r1/Mixture-of-Thoughts`** | 數十萬筆 / 跨領域驗證推理 | 涵蓋**數學、代碼與科學**的高純度驗證思維鏈合集 | **Tier 0 – Tier 2** | 適合做 1.5B–3B 推理能力蒸餾（冷啟動後接 GRPO） |

### 3. 偏好對齊（DPO / ORPO / APO）
| 數據集（Hugging Face ID） | 規模 / 類型 | 核心特色與用途 | 適用硬體檔位 | 低階硬體實戰建議 |
| :--- | :--- | :--- | :---: | :--- |
| **`HuggingFaceH4/ultrafeedback_binarized`** | ~60K 對 / Chosen-Rejected | DPO / ORPO / Online DPO 最通用的開源偏好對齊基準 | **Tier 0 – Tier 2** | 搭配 `mlx-lm-lora` 跑 DPO/ORPO，抽樣 3K–10K 對即可見效 |
| **`HuggingFaceTB/smoltalk2` (Preference)** | APO 偏好子集 | SmolLM3 實測採用的 Anchored Preference Optimization 數據 | **Tier 0 – Tier 2** | 適合與 SmolTalk2 SFT 銜接防退化 |

### 4. 可驗證獎勵強化學習（GRPO / Dr.GRPO）
| 數據集（Hugging Face ID） | 規模 / 類型 | Verifier（自動驗證方式） | 適用硬體檔位 | 低階硬體實戰建議 |
| :--- | :--- | :--- | :---: | :--- |
| **`openai/gsm8k`** | ~7.5K 訓練題 / 基礎應用數學 | 正則抽取最終數字比對（零外部依賴） | **Tier 0 (M1 8 GB 起手)** | M1 8 GB 跑第一個 GRPO 實驗的最佳沙盒 |
| **`HuggingFaceH4/MATH-500`** | 500 題 / 競賽級數學評測 | 符號數學等價驗證（`math_verify` / `sympy`） | **Tier 0 – Tier 2** | 作為推理微調前後的標準量化評測集 |
| **`open-r1/codeforces`** | 競賽演算法題 + 測試案例 | 本地 Python 沙盒跑單元測試通過率 | **Tier 1 / Tier 2** | 適合 1.5B–7B 代碼模型做可驗證 RL |

### 5. 輕量多模態（VLM，選配）
| 數據集（Hugging Face ID） | 規模 / 類型 | 核心特色與用途 | 適用硬體檔位 | 低階硬體實戰建議 |
| :--- | :--- | :--- | :---: | :--- |
| **`HuggingFaceM4/FineVision`** | 大規模開源圖文多模態合集 | 專為現代小尺寸 VLM 打造的高純度視覺問答與 OCR 數據 | **Tier 1B / Tier 2** | 搭配 `mlx-tune` 抽樣子集微調 Qwen3.5 VLM / SmolVLM |

---

## 四、快速串流載入範例（防爆硬碟範本）

```python
from datasets import load_dataset

# 範例 1（方向一）：串流讀取 FineWeb-Edu 10BT 樣本，零本地硬碟佔用
ds_pretrain = load_dataset(
    "HuggingFaceFW/fineweb-edu",
    name="sample-10BT",
    split="train",
    streaming=True,
)

# 範例 2（方向二）：僅拉取 SmolTalk 前 5,000 筆做 M1 8 GB 清洗與 QLoRA 實驗
ds_sft = load_dataset("HuggingFaceTB/smoltalk", "all", split="train[:5000]")
```
