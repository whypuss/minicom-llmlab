#!/usr/bin/env python3
"""
minicom-llmlab — Track 2 訓練前後對照評測腳本 (MLX)

功能：
  從驗證集抽取 N 筆完整對話前綴（保留 system prompt 與多輪上下文），
  分別以「原始基座模型」與「基座 + 微調 Adapter」以確定性貪婪解碼（temp=0）生成回答，
  支援真盲測（--blind 隨機打亂 A/B 順序並將答案揭曉收折於文末），
  並在兩次載入間主動釋放 MLX Metal 快取，防止 8 GB 機型峰值觸發 Swap。
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple


def load_eval_samples(jsonl_path: Path, num_samples: int) -> List[Tuple[List[Dict[str, str]], str]]:
    """
    保留完整對話前綴（包含 system 與多輪歷史，直到最後一輪 assistant 之前）以及參考答案。
    """
    samples: List[Tuple[List[Dict[str, str]], str]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            msgs = rec.get("messages", [])
            if not isinstance(msgs, list) or not msgs:
                continue

            # 找到最後一則 assistant 作為參考答案，其之前全部作為 prompt messages
            last_asst_idx = -1
            for i in range(len(msgs) - 1, -1, -1):
                if msgs[i].get("role") == "assistant":
                    last_asst_idx = i
                    break

            if last_asst_idx > 0:
                prompt_msgs = [
                    {"role": str(m["role"]), "content": str(m["content"]).strip()}
                    for m in msgs[:last_asst_idx]
                    if m.get("role") in ("system", "user", "assistant") and str(m.get("content", "")).strip()
                ]
                ref_text = str(msgs[last_asst_idx].get("content", "")).strip()
                if any(m["role"] == "user" for m in prompt_msgs):
                    samples.append((prompt_msgs, ref_text))
            else:
                # 僅含 user 的純測題
                prompt_msgs = [
                    {"role": str(m["role"]), "content": str(m["content"]).strip()}
                    for m in msgs
                    if m.get("role") in ("system", "user") and str(m.get("content", "")).strip()
                ]
                if any(m["role"] == "user" for m in prompt_msgs):
                    samples.append((prompt_msgs, ""))

            if len(samples) >= num_samples:
                break
    return samples


def build_greedy_kwargs() -> Dict[str, object]:
    """相容新舊版 mlx_lm.generate 的貪婪解碼參數（temp=0.0）。"""
    try:
        from mlx_lm.sample_utils import make_sampler

        return {"sampler": make_sampler(temp=0.0)}
    except Exception:
        return {"temp": 0.0}


def run_generation(
    model_id: str,
    adapter_path: str | None,
    prompt_batches: List[List[Dict[str, str]]],
    max_tokens: int,
) -> List[Tuple[str, float]]:
    import mlx.core as mx
    from mlx_lm import generate, load

    model, tokenizer = load(model_id, adapter_path=adapter_path)
    decode_kwargs = build_greedy_kwargs()
    outputs: List[Tuple[str, float]] = []

    try:
        for messages in prompt_batches:
            if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
                formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                formatted = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
            t0 = time.perf_counter()
            try:
                resp = generate(
                    model,
                    tokenizer,
                    prompt=formatted,
                    max_tokens=max_tokens,
                    verbose=False,
                    **decode_kwargs,
                )
            except TypeError:
                # 退回最基本簽名（防止極舊/極新版簽名差異）
                resp = generate(model, tokenizer, prompt=formatted, max_tokens=max_tokens, verbose=False)
            elapsed = time.perf_counter() - t0
            outputs.append((resp.strip(), elapsed))
    finally:
        # 8 GB Mac 關鍵：顯式釋放權重與 Metal Buffer Cache，避免載入第二份模型瞬間爆記憶體
        del model, tokenizer
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()

    return outputs


def format_prompt_md(messages: List[Dict[str, str]]) -> str:
    parts = []
    for m in messages:
        role = m["role"].upper()
        body = m["content"].replace("\n", "\n> ")
        parts.append(f"> **[{role}]** {body}")
    return "\n>\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="minicom-llmlab 訓練前後 MLX 並排／盲測對照評測")
    parser.add_argument("--model", required=True, help="基座模型 ID 或本地路徑")
    parser.add_argument("--adapter-path", required=True, help="訓練完成的 LoRA Adapter 目錄")
    parser.add_argument("--eval-jsonl", required=True, type=Path, help="驗證集 JSONL（例如 ./data/clean_sft/valid.jsonl）")
    parser.add_argument("--num-samples", type=int, default=10, help="抽測題數（預設 10）")
    parser.add_argument("--max-tokens", type=int, default=256, help="每題最大生成 Token 數（預設 256）")
    parser.add_argument("--blind", action="store_true", help="啟用真盲測：每題隨機對調 Model A / Model B 順序並把答案揭曉放文末")
    parser.add_argument("--seed", type=int, default=42, help="盲測隨機排序種子（預設 42）")
    parser.add_argument("--output-md", required=True, type=Path, help="輸出 Markdown 報告路徑")
    args = parser.parse_args()

    try:
        import mlx_lm  # noqa: F401
    except ImportError as exc:
        raise SystemExit("缺少 mlx-lm，請先啟動 .venv-mlx 並安裝：uv pip install mlx 'mlx-lm[train]'") from exc

    samples = load_eval_samples(args.eval_jsonl, args.num_samples)
    if not samples:
        raise SystemExit(f"無法從 {args.eval_jsonl} 讀取到有效測題。")

    prompt_batches = [msgs for msgs, _ in samples]
    print(f"[1/2] 執行原始基座評測 ({args.model})，共 {len(prompt_batches)} 題（temp=0.0 確定性解碼）...")
    base_results = run_generation(args.model, None, prompt_batches, args.max_tokens)

    print(f"[2/2] 執行微調後模型評測 (+ {args.adapter_path})...")
    tuned_results = run_generation(args.model, args.adapter_path, prompt_batches, args.max_tokens)

    rng = random.Random(args.seed)
    blind_key: List[str] = []

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 訓練前後對照評測報告（Before vs After）",
        "",
        f"* **基座模型**：`{args.model}`",
        f"* **Adapter**：`{args.adapter_path}`",
        f"* **測題來源**：`{args.eval_jsonl}`（共 {len(samples)} 題，保留完整 `system`/多輪上下文，貪婪解碼 `temp=0.0`）",
        f"* **評測模式**：`{'盲測（A/B 隨機排序，答案揭曉見文末）' if args.blind else '明測（Before / After 並排）'}`",
        "",
        "---",
        "",
    ]

    for idx, ((msgs, ref), (b_out, b_t), (t_out, t_t)) in enumerate(
        zip(samples, base_results, tuned_results), start=1
    ):
        lines.extend([f"## 測題 {idx}", "", "**Prompt：**", format_prompt_md(msgs), ""])

        if args.blind:
            swapped = rng.choice([True, False])
            if swapped:
                a_out, a_t, b2_out, b2_t = t_out, t_t, b_out, b_t
                blind_key.append(f"- 測題 {idx}：Model A = **After（微調後）**，Model B = **Before（原始基座）**")
            else:
                a_out, a_t, b2_out, b2_t = b_out, b_t, t_out, t_t
                blind_key.append(f"- 測題 {idx}：Model A = **Before（原始基座）**，Model B = **After（微調後）**")
            lines.extend(
                [
                    f"**Model A（{a_t:.2f}s）：**",
                    "```text",
                    a_out,
                    "```",
                    "",
                    f"**Model B（{b2_t:.2f}s）：**",
                    "```text",
                    b2_out,
                    "```",
                    "",
                ]
            )
        else:
            lines.extend(
                [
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
        lines.extend(["---", ""])

    if args.blind:
        lines.extend(
            [
                "<details><summary>盲測答案揭曉（評分完再展開）</summary>",
                "",
                *blind_key,
                "",
                "</details>",
                "",
            ]
        )

    args.output_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[DONE] 對照報告已輸出至：{args.output_md}")


if __name__ == "__main__":
    main()
