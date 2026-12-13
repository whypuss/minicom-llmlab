#!/usr/bin/env python3
"""
minicom-llmlab — Track 2 訓練前後盲測對照評測腳本 (MLX)

功能：
  從驗證集抽取 N 筆 Prompt，分別以「原始基座模型」與「基座 + 微調 Adapter」生成回答，
  輸出並排 Markdown 對照報告，方便人類或裁判模型驗證微調是否真正有效。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Tuple


def load_eval_prompts(jsonl_path: Path, num_samples: int) -> List[Tuple[str, str]]:
    samples: List[Tuple[str, str]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            msgs = rec.get("messages", [])
            user_text = ""
            ref_text = ""
            for m in msgs:
                if m.get("role") == "user" and not user_text:
                    user_text = str(m.get("content", "")).strip()
                elif m.get("role") == "assistant" and not ref_text:
                    ref_text = str(m.get("content", "")).strip()
            if user_text:
                samples.append((user_text, ref_text))
            if len(samples) >= num_samples:
                break
    return samples


def run_generation(model_id: str, adapter_path: str | None, prompts: List[str], max_tokens: int) -> List[Tuple[str, float]]:
    from mlx_lm import generate, load

    model, tokenizer = load(model_id, adapter_path=adapter_path)
    outputs: List[Tuple[str, float]] = []
    for p in prompts:
        messages = [{"role": "user", "content": p}]
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            formatted = p
        t0 = time.perf_counter()
        resp = generate(model, tokenizer, prompt=formatted, max_tokens=max_tokens, verbose=False)
        elapsed = time.perf_counter() - t0
        outputs.append((resp.strip(), elapsed))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="minicom-llmlab 訓練前後 MLX 並排對照評測")
    parser.add_argument("--model", required=True, help="基座模型 ID 或本地路徑")
    parser.add_argument("--adapter-path", required=True, help="訓練完成的 LoRA Adapter 目錄")
    parser.add_argument("--eval-jsonl", required=True, type=Path, help="驗證集 JSONL（例如 ./data/clean_sft/valid.jsonl）")
    parser.add_argument("--num-samples", type=int, default=10, help="抽測題數（預設 10）")
    parser.add_argument("--max-tokens", type=int, default=256, help="每題最大生成 Token 數（預設 256）")
    parser.add_argument("--output-md", required=True, type=Path, help="輸出 Markdown 報告路徑")
    args = parser.parse_args()

    try:
        import mlx_lm  # noqa: F401
    except ImportError as exc:
        raise SystemExit("缺少 mlx-lm，請先啟動 .venv-mlx 並安裝：uv pip install mlx mlx-lm") from exc

    pairs = load_eval_prompts(args.eval_jsonl, args.num_samples)
    if not pairs:
        raise SystemExit(f"無法從 {args.eval_jsonl} 讀取到有效測題。")

    prompts = [p for p, _ in pairs]
    print(f"[1/2] 執行原始基座評測 ({args.model})，共 {len(prompts)} 題...")
    base_results = run_generation(args.model, None, prompts, args.max_tokens)

    print(f"[2/2] 執行微調後模型評測 (+ {args.adapter_path})...")
    tuned_results = run_generation(args.model, args.adapter_path, prompts, args.max_tokens)

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 訓練前後對照評測報告（Before vs After）",
        "",
        f"* **基座模型**：`{args.model}`",
        f"* **Adapter**：`{args.adapter_path}`",
        f"* **測題來源**：`{args.eval_jsonl}`（共 {len(pairs)} 題）",
        "",
        "---",
        "",
    ]

    for idx, ((prompt, ref), (b_out, b_t), (t_out, t_t)) in enumerate(zip(pairs, base_results, tuned_results), start=1):
        lines.extend(
            [
                f"## 測題 {idx}",
                "",
                "**Prompt：**",
                f"> {prompt.replace(chr(10), chr(10) + '> ')}",
                "",
                f"**Before（原始基座，{b_t:.2f}s）：**",
                "```text",
                b_out,
                "```",
                "",
                f"**After（微調後，{t_t:.2f}s）：**",
                "```text",
                t_out,
                "```",
                "",
            ]
        )
        if ref:
            lines.extend(["<details><summary>參考標準答案</summary>", "", "```text", ref, "```", "</details>", ""])
        lines.append("---")
        lines.append("")

    args.output_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[DONE] 對照報告已輸出至：{args.output_md}")


if __name__ == "__main__":
    main()
