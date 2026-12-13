# 常用開源數據集與頂級訓練池總表（Datasets Registry，持續更新）

> 本表專為**低階硬體小模型訓練**篩選，整合全球（Hugging Face / Apple / AI2 / NVIDIA / Bespoke）與中文垂直行業（OpenDataLab / ModelScope / BAAI / OpenCSG）的頂級開源訓練池，按**數據樞紐、方向一（從頭訓練）、中文與行業專項、方向二（基座後訓練）**分類，並標註抽樣策略與防爆硬碟範本。

---

## 一、三大開源訓練池樞紐與解析工具

| 平台 / 工具 | 網址 | 核心定位與優勢 |
| :--- | :--- | :--- |
| **Hugging Face Hub** | https://huggingface.co/datasets | 全球英文、多語言、代碼、數學與推理蒸餾訓練池總入口，完整支援 `streaming=True` |
| **OpenDataLab（書生·浦源）** | https://opendatalab.com | 託管 **WanJuan（萬卷）** 與 **AICC（AI-Ready Common Crawl）**，並提供 **MinerU** 高精度 PDF/公式/表格轉 Markdown 工具 |
| **ModelScope（魔搭社區）** | https://modelscope.cn | 中文與垂直行業訓練池最全託管站，國內/亞洲下載速度快，與國內開源生態無縫對接 |

### 低階硬體使用大型訓練池的 4 條鐵律
1. **絕對不要直接全量下載 TB 級訓練池**：預訓練池動輒數百 GB 至 20 TB，低階硬體務必使用 **`streaming=True`** 或僅拉最小樣本子集（如 `sample-10BT`）。
2. **內建硬碟緊張時先導向外接碟**：執行 `source tracks/02-base-model-posttrain/scripts/setup_external_cache.sh /Volumes/YourExternalDrive`，避免 `HF_DATASETS_CACHE` 塞爆系統碟。
3. **按元數據精準抽最高分層**：對低階硬體而言，與其亂抓十萬筆雜料，不如只抽高教育分（如 `FineWeb-Edu` score ≥ 4、`CCI3.0-HQ` 高分層）與短精煉推理軌跡（≤ 1,024 tokens），並過一次 [`filter_dataset.py`](../tracks/02-base-model-posttrain/scripts/filter_dataset.py)。
4. **多階段課程配比（借鑑 SmolLM2/3 & MobileLLM）**：前期打通用教育底子，中後期再拉高數學、代碼與推理池比例，比從頭亂混更省算力。

---

## 二、方向一：全球預訓練與合規訓練池（From-Scratch）

| 訓練池（來源 / ID） | 規模 / 類型 | 核心特色與用途 | 適用硬體檔位 | 低階硬體實戰建議 |
| :--- | :--- | :--- | :---: | :--- |
| **`roneneldan/TinyStories`** | ~500 MB / 簡化英文故事 | 詞彙與語法乾淨，**30M–50M 玩具模型幾分鐘即可看到明顯收斂** | **Tier 0 (M1 8 GB)** | 驗證 `AdamW` vs `Muon` / `Block AttnRes` / `ANE` 的首選起點 |
| **`HuggingFaceFW/fineweb-edu`** | 1.3T Tokens（含 `sample-10BT`）/ 英文教育網頁 | Llama 3-70B 教育品質分類器精篩，同等算力大幅拉升 MMLU / ARC | **Tier 0 – Tier 2** | 請指定 `name="sample-10BT"` + `streaming=True` |
| **`HuggingFaceTB/cosmopedia-v2`** | ~39B Tokens / 合成教科書與講義 | 高知識密度合成教材（與 SmolLM 配套），幫小模型快速補常識 | **Tier 0 – Tier 2** | 適合混入 20%–30% 提升早期收斂速度 |
| **`HuggingFaceTB/smollm-corpus`** | 精選混合語料 / Web + 教材 + Python | Hugging Face 官方打包好的小模型預訓練配方（FineWeb-Edu + Cosmopedia + Python-Edu） | **Tier 1 / Tier 2** | 想跳過手動配比可直接串流此合集 |
| **DCLM-Baseline**（Apple + 社區） | ~4T Tokens / 英文網頁基準池 | 嚴格模型過濾配方，公認 **7B 級別開箱即用最強英文網頁預訓練池** | **Tier 1 / Tier 2** | 適合做可複現預訓練對照基準（串流抽樣） |
| **Dolma / Dolma 3**（AI2 / OLMo） | 數兆 Tokens / 網頁 + 代碼 + 論文 + 書 | 來源與血統 100% 透明的完全開源語料，方便逐 Token 追溯與消融 | **Tier 1 / Tier 2** | 學術級可控實驗與復現 OLMo 路線首選 |
| **Nemotron-CC**（NVIDIA） | 數兆 Tokens / 高密度網頁語料 | 專為長週期高強度預訓練優化的獨特高密度分佈 | **Tier 2 / 雲端** | 中大型從頭預訓練或持續預訓練提分原料 |
| **Common Corpus / Common Pile** | ~2T Tokens / **純公有領域與開源授權** | 嚴格避開版權灰區，100% 開放授權或公有領域文本 | **Tier 1 / Tier 2** | **商業合規、無版權地雷**場景的必選基底池 |
| **`HuggingFaceFW/fineweb-2`** | ~20 TB / **1,000+ 語言**（含繁簡中文） | 基於 `datatrove` 逐語言定製去重與過濾，附叢集權重元數據 | **Tier 1 / Tier 2** | **切勿全量下載**！只拉指定語言子集（如 `cmn_Hant` / `cmn_Hans`）串流 |
| **`HuggingFaceTB/finemath`** | 數百億 Tokens（`3plus` / `4plus`）/ 數學 | 專精網頁數學解題與證明，顯著拔高小模型數學基準 | **Tier 1 / Tier 2** | 建議在 Mid-training（中後期退火階段）拉高權重 |
| **`HuggingFaceFW/finepdfs`** | 兆級 Tokens / 複雜 PDF 清洗語料 | 經版面解析、OCR 與品質過濾的長文檔知識庫 | **Tier 1 / Tier 2** | 適合長上下文擴展（4K → 32K/128K）階段 |
| **BigCode The Stack v2 / OpenCoder** | 大規模開源程式碼庫 | 經去重、許可證過濾與品質評分的多語言代碼預訓練池 | **Tier 1 / Tier 2** | 代碼小模型預訓練或 Mid-training 核心原料 |

---

## 三、中文與垂直行業旗艦訓練池

| 訓練池（來源 / 平台） | 規模 / 類型 | 核心特色與用途 | 適用方向 | 低階硬體實戰建議 |
| :--- | :--- | :--- | :---: | :--- |
| **BAAI CCI3.0-HQ**（智源 / HF & ModelScope） | 高純度中文互聯網語料 | 兩階段「規則 + 模型打分」清洗，**附帶品質分與教育程度元數據** | 方向一 | 直接依元數據只抽最高分層串流，避免低質網頁污染 |
| **BAAI IndustryCorpus / IndustryCorpus2**（智源 / HF & ModelScope） | 數十個垂直行業語料 + 數學代碼 | 依金融、法律、醫療、科技、教育、農業等標準行業精細分類清洗 | 方向一 / 二 | 訓練垂直行業專屬小模型（持續預訓練或領域問答）首選 |
| **Chinese FineWeb Edu / Ultra-FineWeb-zh**（OpenCSG / MiniCPM 生態） | 超高純度中文教育與知識語料 | 將 FineWeb-Edu 過濾法移植至中文，整合萬卷、CCI3、IndustryCorpus 二次淨洗 | 方向一 | 中文端側小模型（如 MiniCPM 路線）最省算力的底座語料 |
| **OpenDataLab WanJuan（萬卷） & AICC**（書生·浦源） | 多模態 / 結構化網頁語料 | **AICC** 透過語義 HTML 解析高保真保留**數學公式、複雜表格與代碼塊** | 方向一 | 需要高保真中文科技/理工/結構化知識時優先選用 |
| **自有 PDF / 領域文檔 + MinerU**（自建微池） | 依個人/團隊資料量而定 | 用 OpenDataLab 開源 **MinerU** 將內部 PDF/教材/報告轉乾淨 Markdown，再交強模型生成問答對 | **方向二（最推薦）** | Tier 0（M1 8 GB）做出真正有商業/個人價值小模型的最強武器 |

---

## 四、方向二：用基座訓練（SFT / OPD 蒸餾 / DPO / GRPO）常用訓練池

### 1. 指令微調與多輪對話（SFT）
| 訓練池（ID / 來源） | 規模 / 類型 | 核心特色與用途 | 適用硬體檔位 | 低階硬體實戰建議 |
| :--- | :--- | :--- | :---: | :--- |
| **`HuggingFaceTB/smoltalk`** | ~1M 筆 / 多元指令與對話 | 專為 **SmolLM (135M–1.7B)** 打造，整合 Magpie、推理與格式改寫 | **Tier 0 – Tier 2（首選）** | M1 8 GB 抽樣 5K–20K 筆即可快速完成冷啟動 SFT |
| **`HuggingFaceTB/smoltalk2`** | 多階段合集（Mid / SFT / Preference） | 與 **SmolLM3 (3B)** 配套，完整支援 **工具調用、多語言與 `think / no_think` 雙模式** | **Tier 0 – Tier 2（首選）** | 按任務挑選對應子集（不要整包硬灌） |
| **AI2 Tulu 3 Mix**（AllenAI） | 端到端全透明後訓練合集 | 包含完整 SFT 與偏好對齊配方，指令遵循與安全性極均衡 | **Tier 0 – Tier 2** | 抽樣指令子集做通用助手微調或作為防遺忘混入料（5%–10%） |
| **NVIDIA Nemotron Post-Training** | 大規模企業級多語言 SFT & 對齊池 | 涵蓋多語言、代碼、數學與企業邏輯指令，品質極高 | **Tier 1 / Tier 2** | 適合 3B–14B 進階商用助手微調，8 GB 端建議精篩子集 |
| **`HuggingFaceH4/ultrachat_200k`** | ~200K 筆 / 多輪對話 | 經典乾淨的多輪對話基準資料集，適合打通對話流暢度 | **Tier 0 – Tier 2** | 過濾超長對話（> 1024 tokens）後抽樣使用 |

### 2. 推理蒸餾與思維鏈（OPD / CoT SFT）
| 訓練池（ID / 來源） | 規模 / 類型 | 核心特色與用途 | 適用硬體檔位 | 低階硬體實戰建議 |
| :--- | :--- | :--- | :---: | :--- |
| **OpenThoughts3**（Stanford / UC Berkeley / Bespoke） | 百萬級（~1.2M+）驗證思維鏈 | 目前最強開源 CoT 推理池之一，橫跨**數學、代碼與科學** | **Tier 0 – Tier 2（推理首選）** | 8 GB Mac 務必依長度過濾（保留 ≤ 1,024 tokens 短精煉題）防截斷 |
| **`open-r1/OpenR1-Math-220k`** | ~220K 題 / 數學 CoT 蒸餾 | 由 DeepSeek-R1 生成並經驗證過濾的數學分步推理軌跡 | **Tier 0 – Tier 2** | 篩選較短且一次驗證通過的軌跡給 1B–3B 小模型蒸餾 |
| **`open-r1/Mixture-of-Thoughts`** | 數十萬筆 / 跨領域驗證推理 | 涵蓋**數學、代碼與科學**的高純度驗證思維鏈合集 | **Tier 0 – Tier 2** | 適合做 1.5B–3B 推理能力蒸餾（冷啟動後接 GRPO） |

### 3. 偏好對齊（DPO / ORPO / APO）
| 訓練池（ID / 來源） | 規模 / 類型 | 核心特色與用途 | 適用硬體檔位 | 低階硬體實戰建議 |
| :--- | :--- | :--- | :---: | :--- |
| **`HuggingFaceH4/ultrafeedback_binarized`** | ~60K 對 / Chosen-Rejected | DPO / ORPO / Online DPO 最通用的開源偏好對齊基準 | **Tier 0 – Tier 2** | 搭配 `mlx-lm-lora` 跑 DPO/ORPO，抽樣 3K–10K 對即可見效 |
| **`HuggingFaceTB/smoltalk2` (Preference)** | APO 偏好子集 | SmolLM3 實測採用的 Anchored Preference Optimization 數據 | **Tier 0 – Tier 2** | 適合與 SmolTalk2 SFT 銜接防退化 |

### 4. 可驗證獎勵強化學習（GRPO / Dr.GRPO）
| 訓練池（ID / 來源） | 規模 / 類型 | Verifier（自動驗證方式） | 適用硬體檔位 | 低階硬體實戰建議 |
| :--- | :--- | :--- | :---: | :--- |
| **`openai/gsm8k`** | ~7.5K 訓練題 / 基礎應用數學 | 正則抽取最終數字比對（零外部依賴） | **Tier 0 (M1 8 GB 起手)** | M1 8 GB 跑第一個 GRPO 實驗的最佳沙盒 |
| **`HuggingFaceH4/MATH-500`** | 500 題 / 競賽級數學評測 | 符號數學等價驗證（`math_verify` / `sympy`） | **Tier 0 – Tier 2** | 作為推理微調前後的標準量化評測集 |
| **`open-r1/codeforces`** | 競賽演算法題 + 測試案例 | 本地 Python 沙盒跑單元測試通過率 | **Tier 1 / Tier 2** | 適合 1.5B–7B 代碼模型做可驗證 RL |

### 5. 輕量多模態（VLM，選配）
| 訓練池（ID / 來源） | 規模 / 類型 | 核心特色與用途 | 適用硬體檔位 | 低階硬體實戰建議 |
| :--- | :--- | :--- | :---: | :--- |
| **`HuggingFaceM4/FineVision`** | 大規模開源圖文多模態合集 | 專為現代小尺寸 VLM 打造的高純度視覺問答與 OCR 數據 | **Tier 1B / Tier 2** | 搭配 `mlx-tune` 抽樣子集微調 Qwen3.5 VLM / SmolVLM |

---

## 五、快速串流載入與精準抽樣範例（防爆硬碟範本）

```python
from datasets import load_dataset

# 範例 1（方向一）：串流讀取 FineWeb-Edu 10BT 樣本並只挑高教育分（score >= 4），零硬碟佔用
ds_pretrain = load_dataset(
    "HuggingFaceFW/fineweb-edu",
    name="sample-10BT",
    split="train",
    streaming=True,
).filter(lambda x: x.get("score", 0) >= 4)

# 範例 2（方向二）：以 streaming=True + take(5000) 抽 SmolTalk 前 5,000 筆（注意：未開串流用 split="train[:5000]" 仍會先下載整包！）
ds_sft = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True).take(5000)
```
