# MiniCom LLM Lab (`minicom-llmlab`)

> **Android 天璣 9400 端側 512K–1M Flash KV 引擎 ＋ Apple M1 8GB 本機純 MLX 訓練／交叉編譯實驗室**
>
> 100% 鎖定 **「Apple M1 8GB Mac 本地無雲端訓練 → Android 天璣 9400（UFS 4.0 F2FS + ARMv9.2 全大核）部署」**：結合混合注意力強基座（Qwen3.5）、1K 分塊 Online-Softmax 無反向傳播串流自蒸餾（純原生 MLX，峰值 RAM ≤ 2.4 GB），以及零動態分配的 C++17 `FlashKVPager v2` + ARM64 NEON `SDOT` 1M 頁路由器。

---

## 一鍵開工（直接複製貼給任何 AI Agent）

### 方向一：攻克「手機 512K–1M 硬碟 KV」（外掛式 MSA2 Lookahead 蒸餾 ＋ C++ Flash KV Pager）
```text
請先閱讀本倉庫的 AGENTS.md，接著執行 python3 scripts/preflight_check.py 檢查這台機器的硬體與磁碟空間。
確認通過磁碟閘門後，嚴格依照 tracks/01-mobile-flash-kv/RUNBOOK.md 從 Step 0 到 Phase 3 逐步執行，每完成一步先向我回報 Gate 驗收結果再進入下一步。
```

### 方向二：在低階硬體練出「手機可用的 2B–4B 專屬小模型」（MLX 4-bit QLoRA / GRPO ＋ GGUF/MNN 匯出）
```text
請先閱讀本倉庫的 AGENTS.md，接著執行 python3 scripts/preflight_check.py 檢查這台機器的硬體與磁碟空間。
確認通過磁碟閘門後，嚴格依照 tracks/02-base-model-posttrain/RUNBOOK.md 從 Step 0 到 Step 6 逐步執行，完成後依 docs/mobile-export-and-deploy.md 匯出手機端 GGUF/MNN。
```

---

## 兩大主線導航（100% 面向手機端）

| 路線 | 目錄 | 核心目標 | 關鍵技術棧 | 實戰產出 |
| :--- | :--- | :--- | :--- | :--- |
| **方向一：手機 512K–1M 硬碟 KV**<br>*(Mobile Flash KV Lab)* | [`tracks/01-mobile-flash-kv/`](tracks/01-mobile-flash-kv/README.md) | 讓手機端 2B–4B 混合基座在 **≤ 2.5–4.5 GB App RAM** 內穩定跑 **512K–1M+** 上下文與永久個人記憶庫 | 凍結混合基座（Qwen3.5 3:1 / Gemma 4 5:1）＋ 外掛 `<1%` MSA2 Lookahead 索引器自蒸餾 ＋ C++17 `FlashKVPager`（iOS `F_NOCACHE` / Android `O_DIRECT` + `pread`） | 4KiB 頁對齊 `.kv4k`/`.idx` 引擎、`llama.cpp`/`MNN` 手機外掛、512K NIAH 真機實測 |
| **方向二：手機小模型後訓練**<br>*(Base-Model Post-Training)* | [`tracks/02-base-model-posttrain/`](tracks/02-base-model-posttrain/README.md) | 在 **8 GB Mac / 12 GB GPU** 上對 **`Qwen3.5-2B` / `Gemma 4 E2B`** 做源頭洗資料、OPD 蒸餾、4-bit QLoRA 與 GRPO，並無損匯出至手機 | Native MLX（`mlx-lm` / `mlx-lm-lora`）、`mask_prompt: true`、GGUF `Q4_K_M` / MNN 匯出 + 4-bit KV（8K–128K 純 RAM 免碰硬碟） | 可直接裝進手機的專屬領域小模型（2–6 小時出成品） |

> **一句話選路法則**：
> * 只需要 **8K–128K** 手機端專屬模型 → 走 **[方向二](tracks/02-base-model-posttrain/README.md)**（`Qwen3.5-2B` + 4-bit KV 直接全駐手機 RAM，零硬碟延遲）。
> * 要攻克 **512K–1M+ 個人永久記憶庫 / 超長文檔硬碟 KV** → 走 **[方向一](tracks/01-mobile-flash-kv/README.md)**（外掛 MSA2 Lookahead 自蒸餾 ＋ C++17 `FlashKVPager`）。

---

## 倉庫結構

```text
minicom-llmlab/
├── AGENTS.md                                   # 【AI Agent 唯一入口】強制體檢、路由與安全護欄
├── README.md                                   # 總覽與兩大手機主線導航
├── CHANGELOG.md                                # 版本更新日誌
├── CONTRIBUTING.md                             # 維護與新增實驗 SOP
├── scripts/
│   └── preflight_check.py                      # Step 0 自動硬體分級與雙重磁碟安全閘門
├── docs/
│   ├── hardware-audit-and-tiers.md             # 開發機與存儲物理邊界第一性原理審計
│   ├── papers-and-repos-registry.md            # 2025–2026 前沿論文與開源項目總表（含 MSA2/MFlashKV/Gemma 4）
│   ├── datasets-registry.md                    # 常用開源訓練池總表（附串流防爆盤範本）
│   └── decision-matrix.md                      # 技術 ROI 與「手機端該不該用」決策矩陣
├── tracks/
│   ├── 01-mobile-flash-kv/                     # 【方向一】手機 512K–1M 硬碟 KV 引擎（核心主線）
│   │   ├── README.md                           # 設計公式與快速開始
│   │   ├── RUNBOOK.md                          # Phase 0 -> Phase 3 零歧義手冊與降檔表
│   │   ├── docs/architecture-blueprint.md      # KVPage4K (4,096 B) 格式、自蒸餾數學與 iOS/Android I/O 紅線
│   │   ├── configs/                            # 手機 512K (2B) 與 1M (4B) 規格藍圖
│   │   ├── scripts/
│   │   │   ├── mobile_kv_budget_calc.py        # 天璣 9400 RAM、.kv4k/.idx、UFS 4.0 IOPS 隱藏率試算器
│   │   │   └── build_and_bench_android.sh      # M1 -> Android NDK (ARMv9.2) 一鍵編譯與 adb 壓測
│   │   ├── src/msa2_mlx_distill.py             # M1 8GB 專用：100% 原生 MLX 串流自蒸餾 + INT4 補償 + .msa2 匯出
│   │   └── cpp/                                # C++17 FlashKVPager v2 + ARM64 NEON SDOT 1M 路由器
│   │       ├── flash_kv_pager.hpp              # 零分配 PageArena、O_DIRECT、A720 綁核、/sdcard FUSE 攔截
│   │       ├── neon_idx_router.hpp             # vdotq_s32 單趟掃描 7 萬頁 (<0.11ms)
│   │       ├── mobile_flash_bench.cpp          # 三合一基準壓測
│   │       └── CMakeLists.txt
│   └── 02-base-model-posttrain/                # 【方向二】手機小模型後訓練與匯出管線
│       ├── README.md / RUNBOOK.md              # Step 0 -> Step 6 含 Gate 與 OOM 降檔表
│       ├── docs/
│       │   ├── opd-and-data-pipeline.md        # 資料清洗、OPD 線上蒸餾與 GRPO
│       │   ├── apple-silicon-mlx-guide.md      # Apple Silicon 原生 MLX 實戰指南
│       │   ├── continual-learning-and-inference.md # TF-IDF 稀疏記憶微調、SLEEP 與 TurboQuant
│       │   ├── vlm-posttrain-and-autoresearch.md   # M1 8GB mlx-vlm VLM 訓練、防遺忘紅線與 autoresearch 閘門
│       │   └── mobile-export-and-deploy.md     # FP16 融合 -> GGUF / Android NDK llama.cpp+libmtmd 真機避坑指南
│       ├── configs/                            # M1 8 GB 安全 Qwen3.5-2B QLoRA 與 GRPO 設定檔
│       └── scripts/                            # 外接快取、串流抽樣、清洗、盲測與 autoresearch_gate.py 自動閘門
└── experiments/
    ├── README.md / TEMPLATE.md                 # 真機實驗紀錄本與模板（含 5M vs CAS / 防遺忘對照 / Qwen3-VL-4B 真機實測）
```

---

## 快速驗證（零依賴，1 分鐘跑完）

```bash
# 1. 開發機硬體與磁碟體檢
python3 scripts/preflight_check.py

# 2. 手機端 512K–1M Flash KV 硬體預算試算
python3 tracks/01-mobile-flash-kv/scripts/mobile_kv_budget_calc.py --preset all

# 3. 在 M1 Metal GPU 實跑純 MLX 串流自蒸餾 + 5.5x 長度零樣本外推撈針
python3 tracks/01-mobile-flash-kv/src/msa2_mlx_distill.py

# 4. 驗證雙軌防遺忘自動 Keep / Revert 實驗閘門（零下載）
python3 tracks/02-base-model-posttrain/scripts/autoresearch_gate.py --self-test

# 5. 編譯並實跑 C++17 FlashKVPager v2 + NEON SDOT 1M 路由壓測
clang++ -std=c++17 -O3 -march=armv8.2-a+dotprod -pthread tracks/01-mobile-flash-kv/cpp/mobile_flash_bench.cpp -o /tmp/mobile_flash_bench
/tmp/mobile_flash_bench --file /tmp/test_kv.kv4k --size-mb 64 --tokens 200
rm -f /tmp/test_kv.kv4k /tmp/mobile_flash_bench
```
