#!/usr/bin/env python3
"""
minicom-llmlab — Track 2 上游資料清洗與品質過濾腳本
落實 Anthropic (2026.12)「源頭過濾 1–3% 垃圾/毒數據」原則，並驗證 MLX Chat JSONL 格式。

功能：
  1. 格式驗證（支援 {"messages": [{"role": ..., "content": ...}]} 或 {"prompt": ..., "completion": ...}）
  2. 精確去重（SHA-256 hash）
  3. 過濾過短、超長（防止訓練期靜默截斷答案）、重複鬼打牆與常見教師拒答樣板
  4. 自動切分 train.jsonl / valid.jsonl 並輸出詳細清洗審計報告

零第三方依賴（Python 3 標準函式庫即可執行）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REFUSAL_PATTERNS = [
    r"(?i)\bas an ai language model\b",
    r"(?i)\bi cannot fulfill this request\b",
    r"(?i)\bi'm sorry, but i can't assist with\b",
    r"作為一個人工智慧語言模型",
    r"作为一个人工智能语言模型",
]


def extract_text(record: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """回傳 (prompt_text, response_text)；若格式無效回傳 None。"""
    if "messages" in record and isinstance(record["messages"], list):
        msgs = record["messages"]
        if not msgs:
            return None
        user_parts = []
        asst_parts = []
        for m in msgs:
            if not isinstance(m, dict) or "role" not in m or "content" not in m:
                return None
            content = str(m["content"]).strip()
            if not content:
                return None
            if m["role"] in ("user", "system"):
                user_parts.append(content)
            elif m["role"] == "assistant":
                asst_parts.append(content)
        if not user_parts or not asst_parts:
            return None
        return "\n".join(user_parts), "\n".join(asst_parts)

    if "prompt" in record and "completion" in record:
        p = str(record["prompt"]).strip()
        c = str(record["completion"]).strip()
        if p and c:
            return p, c

    return None


def has_excessive_repetition(text: str, ngram: int = 8, max_repeat: int = 4) -> bool:
    tokens = text.split()
    if len(tokens) < ngram * 2:
        return False
    counts = Counter(tuple(tokens[i : i + ngram]) for i in range(len(tokens) - ngram + 1))
    return counts.most_common(1)[0][1] >= max_repeat


def has_unclosed_code_fence(text: str) -> bool:
    return text.count("```") % 2 != 0


def is_refusal(text: str) -> bool:
    return any(re.search(pat, text) for pat in REFUSAL_PATTERNS)


def filter_jsonl(
    input_path: Path,
    output_dir: Path,
    min_response_chars: int,
    max_total_chars: int,
    val_ratio: float,
    seed: int,
    drop_unclosed_fence: bool,
) -> None:
    stats = Counter()
    seen_hashes = set()
    cleaned: List[Dict[str, Any]] = []

    with input_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            stats["total_raw"] += 1
            try:
                rec = json.loads(raw_line)
            except json.JSONDecodeError:
                stats["drop_invalid_json"] += 1
                continue

            extracted = extract_text(rec)
            if extracted is None:
                stats["drop_bad_schema"] += 1
                continue

            prompt_text, resp_text = extracted
            total_chars = len(prompt_text) + len(resp_text)

            if len(resp_text) < min_response_chars:
                stats["drop_too_short"] += 1
                continue
            if total_chars > max_total_chars:
                stats["drop_too_long"] += 1
                continue
            if is_refusal(resp_text):
                stats["drop_refusal_boilerplate"] += 1
                continue
            if has_excessive_repetition(resp_text):
                stats["drop_repetition_loop"] += 1
                continue
            if drop_unclosed_fence and has_unclosed_code_fence(resp_text):
                stats["drop_unclosed_code_fence"] += 1
                continue

            digest = hashlib.sha256(f"{prompt_text}\n---\n{resp_text}".encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                stats["drop_exact_duplicate"] += 1
                continue
            seen_hashes.add(digest)

            cleaned.append(rec)
            stats["kept"] += 1

    rng = random.Random(seed)
    rng.shuffle(cleaned)

    val_count = max(1, int(len(cleaned) * val_ratio)) if len(cleaned) >= 10 else 0
    valid_records = cleaned[:val_count]
    train_records = cleaned[val_count:]

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    valid_path = output_dir / "valid.jsonl"

    with train_path.open("w", encoding="utf-8") as tf:
        for rec in train_records:
            tf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with valid_path.open("w", encoding="utf-8") as vf:
        for rec in valid_records:
            vf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    kept_pct = (stats["kept"] / stats["total_raw"] * 100.0) if stats["total_raw"] else 0.0
    print("=" * 64)
    print(f"資料清洗完成：{input_path.name}")
    print("=" * 64)
    print(f"原始總筆數   : {stats['total_raw']}")
    print(f"保留筆數     : {stats['kept']} ({kept_pct:.1f}%)")
    print(f"  -> train   : {len(train_records)} ({train_path})")
    print(f"  -> valid   : {len(valid_records)} ({valid_path})")
    print("過濾細項：")
    for k, v in sorted(stats.items()):
        if k.startswith("drop_"):
            print(f"  - {k}: {v}")
    print("=" * 64)


def main() -> None:
    parser = argparse.ArgumentParser(description="minicom-llmlab 上游 JSONL 清洗與切分腳本")
    parser.add_argument("--input", required=True, type=Path, help="原始 JSONL 路徑")
    parser.add_argument("--output-dir", required=True, type=Path, help="輸出目錄（產生 train.jsonl 與 valid.jsonl）")
    parser.add_argument("--min-response-chars", type=int, default=16, help="最短回覆字元數（預設 16）")
    parser.add_argument(
        "--max-total-chars",
        type=int,
        default=3200,
        help="單筆最大字元數，配合 max_seq_length=1024 防止答案遭截斷（預設 3200）",
    )
    parser.add_argument("--val-ratio", type=float, default=0.05, help="驗證集比例（預設 0.05）")
    parser.add_argument("--seed", type=int, default=42, help="隨機種子")
    parser.add_argument("--keep-unclosed-fence", action="store_true", help="是否保留未閉合代碼塊樣本")
    args = parser.parse_args()

    filter_jsonl(
        input_path=args.input,
        output_dir=args.output_dir,
        min_response_chars=args.min_response_chars,
        max_total_chars=args.max_total_chars,
        val_ratio=args.val_ratio,
        seed=args.seed,
        drop_unclosed_fence=not args.keep_unclosed_fence,
    )


if __name__ == "__main__":
    main()
