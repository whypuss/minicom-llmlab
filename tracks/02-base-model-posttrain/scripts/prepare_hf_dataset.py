#!/usr/bin/env python3
"""
minicom-llmlab — Track 2 開源訓練池安全抽樣與格式標準化腳本

功能：
  以 streaming=True 從 Hugging Face 頂級訓練池安全抽取少量樣本（絕不下載 TB 級全集），
  自動轉成 mlx-lm / mlx-lm-lora 標準 {"messages": [...]} 或 GRPO {"prompt": ..., "answer": ...} JSONL 格式。

依賴：僅需 datasets（在 .venv-mlx 內執行）
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


PRESETS: Dict[str, Dict[str, Any]] = {
    "smoltalk": {
        "repo": "HuggingFaceTB/smoltalk",
        "config": "all",
        "split": "train",
        "format": "messages",
    },
    "smoltalk2": {
        # smoltalk2 必須指定 config ("Mid" / "SFT" / "Preference") 與具體子集 split
        "repo": "HuggingFaceTB/smoltalk2",
        "config": "SFT",
        "split": "smoltalk_everyday_convs_reasoning_Qwen3_32B_think",
        "format": "messages",
    },
    "gsm8k": {
        "repo": "openai/gsm8k",
        "config": "main",
        "split": "train",
        "format": "gsm8k",
    },
    "gsm8k-grpo": {
        # 專供 Step 5 mlx_lm_lora.train GRPO 使用（產出 prompt + answer 欄位）
        "repo": "openai/gsm8k",
        "config": "main",
        "split": "train",
        "format": "gsm8k_grpo",
    },
    "openr1-math": {
        "repo": "open-r1/OpenR1-Math-220k",
        "config": "default",
        "split": "train",
        "format": "openr1_math",
    },
    "ultrachat": {
        "repo": "HuggingFaceH4/ultrachat_200k",
        "config": None,
        "split": "train_sft",
        "format": "messages",
    },
}


def extract_gsm8k_final_answer(answer_text: str) -> str:
    """從 GSM8K 標準答案中抽取 #### 後的最終數值。"""
    m = re.search(r"####\s*([^\n]+)", answer_text)
    if m:
        return m.group(1).strip().replace(",", "")
    return answer_text.strip()


def convert_row(row: Dict[str, Any], fmt: str) -> Optional[Dict[str, Any]]:
    if fmt == "messages":
        msgs = row.get("messages")
        if isinstance(msgs, list) and len(msgs) >= 2:
            cleaned: List[Dict[str, str]] = []
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role", "")).strip()
                content = str(m.get("content", "")).strip()
                if role in ("system", "user", "assistant") and content:
                    cleaned.append({"role": role, "content": content})
            if any(m["role"] == "user" for m in cleaned) and any(m["role"] == "assistant" for m in cleaned):
                return {"messages": cleaned}
        return None

    if fmt == "gsm8k":
        q = str(row.get("question", "")).strip()
        a = str(row.get("answer", "")).strip()
        if q and a:
            return {
                "messages": [
                    {
                        "role": "system",
                        "content": "Solve the math problem step by step and end with #### followed by the final number.",
                    },
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
            }
        return None

    if fmt == "gsm8k_grpo":
        q = str(row.get("question", "")).strip()
        a = str(row.get("answer", "")).strip()
        if q and a:
            final_ans = extract_gsm8k_final_answer(a)
            if final_ans:
                return {
                    "prompt": (
                        "Solve the math problem step by step. Put your reasoning inside "
                        "<think>...</think> and the final numeric answer inside <answer>...</answer>.\n\n"
                        f"Problem: {q}"
                    ),
                    "answer": final_ans,
                }
        return None

    if fmt == "openr1_math":
        q = str(row.get("problem", "")).strip()
        gens = row.get("generations")
        correctness = row.get("correctness_math_verify")
        answer = ""

        # 僅採用經 correctness_math_verify 明確驗證為 True 的生成；絕不 fallback 取已證實答錯的 gens[0]
        if isinstance(gens, list) and gens:
            if isinstance(correctness, list) and len(correctness) == len(gens):
                for g, ok in zip(gens, correctness):
                    if ok is True and str(g).strip():
                        answer = str(g).strip()
                        break
            else:
                # 若該版本資料集不含 correctness 欄位，才退回標準解
                answer = ""

        if not answer:
            answer = str(row.get("solution", "")).strip()

        if q and answer:
            return {
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": answer},
                ]
            }
        return None

    return None


def record_char_len(rec: Dict[str, Any]) -> int:
    if "messages" in rec:
        return sum(len(m["content"]) for m in rec["messages"])
    return len(str(rec.get("prompt", ""))) + len(str(rec.get("answer", "")))


def main() -> None:
    parser = argparse.ArgumentParser(description="minicom-llmlab 安全串流抽樣並轉成 MLX Chat / GRPO JSONL")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), required=True, help="選擇內建開源訓練池")
    parser.add_argument("--config", type=str, default=None, help="覆寫資料集 config（例如 smoltalk2 的 SFT/Mid/Preference）")
    parser.add_argument("--split", type=str, default=None, help="覆寫資料集 split（例如 smoltalk2 的特定子集名稱）")
    parser.add_argument("--limit", type=int, default=3000, help="最多抽取筆數（預設 3000）")
    parser.add_argument("--max-chars", type=int, default=3200, help="抽樣階段即丟棄超長樣本（預設 3200 字元）")
    parser.add_argument("--output", type=Path, required=True, help="輸出 JSONL 路徑")
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("缺少 datasets 套件，請先執行：uv pip install datasets") from exc

    cfg = dict(PRESETS[args.preset])
    if args.config is not None:
        cfg["config"] = args.config
    if args.split is not None:
        cfg["split"] = args.split

    print(f"[INFO] 正在以 streaming=True 連線至 {cfg['repo']} (config={cfg['config']}, split={cfg['split']})...")
    load_kwargs: Dict[str, Any] = {"split": cfg["split"], "streaming": True}
    if cfg["config"]:
        ds = load_dataset(cfg["repo"], cfg["config"], **load_kwargs)
    else:
        ds = load_dataset(cfg["repo"], **load_kwargs)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    scanned = 0

    with args.output.open("w", encoding="utf-8") as out_f:
        for row in ds:
            scanned += 1
            rec = convert_row(row, cfg["format"])
            if rec is None:
                continue
            if record_char_len(rec) > args.max_chars:
                continue
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
            if written >= args.limit:
                break

    print(f"[DONE] 掃描 {scanned} 筆，成功寫入 {written} 筆至 {args.output}")
    if cfg["format"] == "gsm8k_grpo":
        print("下一步：直接執行 mlx_lm_lora.train --config tracks/02-base-model-posttrain/configs/mlx_m1_8gb_grpo.yaml")
    else:
        print("下一步：執行 filter_dataset.py 進行去重、清洗與 train/valid 切分。")


if __name__ == "__main__":
    main()
