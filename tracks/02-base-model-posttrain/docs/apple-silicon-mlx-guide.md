# Apple Silicon 原生 MLX 後訓練實戰指南（Tier 0 – Tier 2）

基於 2025–2026 Apple Silicon 訓練基準論文（arXiv:2501.14925、arXiv:2510.18921、arXiv:2609.18066）與開源 MLX 生態，本文件整理在 Mac 上穩定訓練小模型的黃金鐵律與操作命令。

---

## 一、五條 Apple Silicon 必守鐵律

1. **徹底棄用 PyTorch MPS，100% 使用原生 MLX**：
   * 實測 PyTorch MPS 的 `bf16` 在部分場景比 `fp32` 慢 **2.6×** 且記憶體拷貝開銷大；MLX 原生零拷貝統一記憶體 + `@mx.compile` 算子融合全面勝出。
2. **嚴守 75% 實體記憶體警戒線**：
   * **8 GB Mac**：訓練活躍記憶體壓在 **≤ 5.5–6.0 GB**（訓練時關閉瀏覽器多餘分頁與大型 App）。
   * **16 GB Mac**：壓在 **≤ 12 GB**；**64 GB Mac**：壓在 **≤ 48 GB**。
   * 一旦觸發 macOS Memory Compressor / Swap，Page Fault 會呈指數暴增導致速度雪崩，並加速磨損焊死 SSD。
3. **內建硬碟剩餘 < 15 GB 時，強制將模型與資料快取導向外接碟**：
   * 使用 `scripts/setup_external_cache.sh` 設定 `HF_HOME` / `HF_DATASETS_CACHE` / `UV_CACHE_DIR`，切勿讓內建磁碟爆滿（`mlx-lm` 下載權重同樣走 `HF_HOME`）。
4. **無風扇機型（MacBook Air）注意熱管理**：
   * Air 連續滿載超過 10 分鐘會降頻；將訓練拆成多個 Checkpoint（如每 200 steps 存檔一次），避免一次連跑 12 小時過熱中斷。
5. **M1–M4 vs. M5 與多機 RDMA 分界**：
   * M5（macOS 26.2+ Metal 4 Tensor Operations）計算受限階段比 M4 快 **3.3×–4.1×**。
   * 多台支援 **Thunderbolt 5** 且系統為 **macOS 26.2+** 的 Mac，可用 `mlx.launch` + `JACCL` 做多鏈路 RDMA 數據並行微調（Multi-trunking 對大梯度交換 > 1 MiB 增益顯著）。

---

## 二、兩大主力開源工具選型

| 工具 | 定位與亮點 | 適合誰 |
| :--- | :--- | :--- |
| **[`Goekdeniz-Guelmez/mlx-lm-lora`](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora)** | 蘋果生態最強後訓練武器庫：支援 **LoRA / DoRA / QLoRA (4/6/8-bit) / QAT (2–16 bit)**，內建 **12 種演算法**（SFT、DPO、ORPO、CPO、GRPO、GSPO、Dr.GRPO、DAPO、Online DPO、PPO），支援 `mlx.launch` 跨機分散式 | 想跑完整後訓練流程（SFT → OPD/DPO → GRPO → QAT）的進階實戰者 |
| **[`mlx-tune`](https://github.com/ARPO-Lab/mlx-tune)** | 仿 Unsloth API 設計，上手極快；實測 **1B 4-bit 微調僅需 8 GB 統一記憶體**，支援 SFT/DPO/GRPO/KTO/SimPO 與視覺 VLM，一鍵匯出 GGUF | 想在 8 GB Mac 快速完成第一個可用模型並匯出 GGUF 部署 |

---

## 三、最小環境安裝範本（使用 `uv` 隔離環境）

```bash
# 1. 若內建空間不足，先將快取指到外接硬碟（依實際掛載點修改）
source tracks/02-base-model-posttrain/scripts/setup_external_cache.sh /Volumes/Untitled

# 2. 建立獨立虛擬環境（不污染系統 Python）
uv venv .venv-mlx --python 3.12
source .venv-mlx/bin/activate

# 3. 安裝原生 MLX 後訓練工具（二選一或並裝）
uv pip install mlx "mlx-lm[train]" mlx-lm-lora
# 或：uv pip install mlx-tune
```

---

## 四、標準訓練與匯出指令範例（M1 8 GB 安全參數）

### 1. 4-bit QLoRA SFT（使用預設安全設定檔）
```bash
# 先確認訓練資料已由 scripts/filter_dataset.py 清洗並切分為 train.jsonl / valid.jsonl
mlx_lm.lora \
  --config tracks/02-base-model-posttrain/configs/mlx_m1_8gb_qlora.yaml
```

### 2. 可驗證獎勵 GRPO / Dr.GRPO（0.5B–1.5B）
```bash
mlx_lm_lora.train \
  --config tracks/02-base-model-posttrain/configs/mlx_m1_8gb_grpo.yaml
```

### 3. 合併 LoRA 權重與測試推論
```bash
# 方案 A（8 GB Mac 最推薦）：直接「4-bit 基座 + Adapter 動態掛載」，零額外磁碟與記憶體開銷
mlx_lm.generate \
  --model mlx-community/Qwen2.5-1.5B-Instruct-4bit \
  --adapter-path ./adapters/m1_qlora_run1 \
  --prompt "請用簡潔的 Python 寫出二分搜尋並附上邊界測試。"

# 方案 B（需要單檔匯出時）：先 --de-quantize 融合為 FP16/BF16（避免小 LoRA 被 4-bit 重鑄捨入吃掉），
# 再視需求重新量化回 4-bit（注意：--de-quantize 產出的是 16-bit 模型，1.5B 約佔 ~3 GB）
mlx_lm.fuse \
  --model mlx-community/Qwen2.5-1.5B-Instruct-4bit \
  --adapter-path ./adapters/m1_qlora_run1 \
  --save-path ./outputs/my-small-model-fp16 \
  --de-quantize

# （選配）將融合後的 FP16 模型重新量化為 4-bit MLX 模型
mlx_lm.convert \
  --hf-path ./outputs/my-small-model-fp16 \
  --mlx-path ./outputs/my-small-model-4bit \
  -q --q-bits 4
```

> **提示**：8 GB Mac 執行 `--de-quantize` 融合 3B 以上模型時記憶體與磁碟可能吃緊，日常使用直接走**方案 A（動態掛載 Adapter）**最省資源且無二次量化精度損失。
