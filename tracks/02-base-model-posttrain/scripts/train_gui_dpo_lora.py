#!/usr/bin/env python3
"""
whyllm Offline RL (RFT SFT + DPO LoRA) Cloud Trainer for Mobile GUI Agents.

Consumes the exact `whyllm_rl_dataset_*.zip` exported from `whyllm v7.5.0+`
(`⋮ -> 匯出 RL 訓練資料集`), optionally blends open-source AndroidControl samples,
and trains a LoRA adapter on a single RTX 4090 / A100 GPU using Hugging Face TRL
(`SFTTrainer` for RFT, `DPOTrainer` for Offline RL preference learning).

Supported base models:
  - ByteDance-Seed/UI-TARS-2B-SFT
  - ByteDance-Seed/UI-TARS-1.5-7B
  - Tongyi-MAI/MAI-UI-2B
  - Qwen/Qwen3-VL-4B-Instruct

Usage:
  # 1. Local self-test (no GPU required)
  python train_gui_dpo_lora.py --self-test

  # 2. Inspect exported ZIP from whyllm
  python train_gui_dpo_lora.py --dataset whyllm_rl_dataset.zip --dry-run

  # 3. Cloud GPU DPO LoRA (single 4090 / A100)
  python train_gui_dpo_lora.py \
      --dataset whyllm_rl_dataset.zip \
      --base-model ByteDance-Seed/UI-TARS-2B-SFT \
      --mode dpo \
      --epochs 3 --lr 5e-6 --beta 0.1 \
      --output-dir ./out_uitars2b_dpo
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any


def load_whyllm_zip(zip_path: Path, work_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract whyllm_rl_dataset_*.zip and parse sft_trajectories.jsonl + dpo_pairs.jsonl."""
    extract_dir = work_dir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []

    sft_file = extract_dir / "sft_trajectories.jsonl"
    if sft_file.exists():
        for line in sft_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            img_rel = row.get("image", "")
            img_abs = (extract_dir / img_rel) if img_rel else None
            row["image_abs"] = str(img_abs) if (img_abs and img_abs.exists()) else None
            sft_rows.append(row)

    dpo_file = extract_dir / "dpo_pairs.jsonl"
    if dpo_file.exists():
        for line in dpo_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            img_rel = row.get("image", "")
            img_abs = (extract_dir / img_rel) if img_rel else None
            row["image_abs"] = str(img_abs) if (img_abs and img_abs.exists()) else None
            if row.get("chosen") and row.get("rejected") and row["chosen"] != row["rejected"]:
                dpo_rows.append(row)

    return sft_rows, dpo_rows


def build_trl_dpo_records(dpo_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert whyllm dpo_pairs.jsonl into TRL DPOTrainer multimodal/text schema."""
    records = []
    for r in dpo_rows:
        prompt_text = (
            f"目標 App：{r.get('app', 'unknown')}\n"
            f"任務：{r.get('task', '')}\n"
            f"{r.get('prompt', '')}"
        ).strip()
        rec: dict[str, Any] = {
            "prompt": [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}],
            "chosen": [{"role": "assistant", "content": [{"type": "text", "text": r["chosen"]}]}],
            "rejected": [{"role": "assistant", "content": [{"type": "text", "text": r["rejected"]}]}],
            "reason": r.get("reason", "preference"),
        }
        if r.get("image_abs"):
            rec["images"] = [r["image_abs"]]
            rec["prompt"][0]["content"].insert(0, {"type": "image"})
        records.append(rec)
    return records


def build_trl_sft_records(sft_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert whyllm sft_trajectories.jsonl into TRL SFTTrainer multimodal/text schema."""
    records = []
    for r in sft_rows:
        prompt_text = (
            f"目標 App：{r.get('app', 'unknown')}\n"
            f"任務：{r.get('task', '')}\n"
            f"{r.get('prompt', '')}"
        ).strip()
        user_content: list[dict[str, Any]] = []
        if r.get("image_abs"):
            user_content.append({"type": "image"})
        user_content.append({"type": "text", "text": prompt_text})
        rec: dict[str, Any] = {
            "messages": [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": [{"type": "text", "text": r.get("response", "")}]},
            ],
            "source": r.get("source", "model_success"),
        }
        if r.get("image_abs"):
            rec["images"] = [r["image_abs"]]
        records.append(rec)
    return records


def run_training(args: argparse.Namespace, sft_rows: list[dict[str, Any]], dpo_rows: list[dict[str, Any]]) -> None:
    """Execute actual TRL SFT/DPO LoRA training on a CUDA GPU."""
    import torch
    from datasets import Dataset
    from PIL import Image
    from peft import LoraConfig
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"[INFO] Loading base model: {args.base_model} ({dtype})")
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    def hydrate_images(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for rec in records:
            r = dict(rec)
            if "images" in r and r["images"]:
                r["images"] = [Image.open(p).convert("RGB") for p in r["images"]]
            out.append(r)
        return out

    if args.mode in ("sft", "rft+dpo") and sft_rows:
        sft_records = hydrate_images(build_trl_sft_records(sft_rows))
        ds_sft = Dataset.from_list(sft_records)
        sft_out = out_dir / "stage1_rft_sft_lora"
        print(f"[INFO] Stage 1 RFT-SFT LoRA on {len(ds_sft)} samples -> {sft_out}")
        sft_trainer = SFTTrainer(
            model=model,
            processing_class=processor,
            train_dataset=ds_sft,
            peft_config=lora_cfg,
            args=SFTConfig(
                output_dir=str(sft_out),
                num_train_epochs=args.epochs,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=args.grad_accum,
                learning_rate=args.sft_lr,
                bf16=(dtype == torch.bfloat16),
                logging_steps=5,
                save_strategy="epoch",
                remove_unused_columns=False,
            ),
        )
        sft_trainer.train()
        sft_trainer.save_model(str(sft_out))

    if args.mode in ("dpo", "rft+dpo"):
        if not dpo_rows:
            raise SystemExit("[ERROR] No DPO pairs found in dpo_pairs.jsonl; collect takeover/recovery pairs first or use --mode sft.")
        dpo_records = hydrate_images(build_trl_dpo_records(dpo_rows))
        ds_dpo = Dataset.from_list(dpo_records)
        dpo_out = out_dir / "stage2_dpo_lora"
        print(f"[INFO] Stage 2 Offline RL (DPO LoRA) on {len(ds_dpo)} preference pairs -> {dpo_out}")
        dpo_trainer = DPOTrainer(
            model=model,
            processing_class=processor,
            train_dataset=ds_dpo,
            peft_config=lora_cfg,
            args=DPOConfig(
                output_dir=str(dpo_out),
                beta=args.beta,
                num_train_epochs=args.epochs,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=args.grad_accum,
                learning_rate=args.lr,
                bf16=(dtype == torch.bfloat16),
                logging_steps=5,
                save_strategy="epoch",
                remove_unused_columns=False,
            ),
        )
        dpo_trainer.train()
        dpo_trainer.save_model(str(dpo_out))

    print("\n[DONE] LoRA training complete! Next: merge LoRA & quantize to GGUF Q4_K_M for whyllm:")
    print(f"  1) Merge LoRA -> HF directory (peft merge_and_unload)")
    print(f"  2) python llama.cpp/convert_hf_to_gguf.py ./merged_model --outtype f16 --outfile merged_f16.gguf")
    print(f"  3) llama-quantize merged_f16.gguf my_gui_agent_Q4_K_M.gguf Q4_K_M")
    print(f"  4) Import my_gui_agent_Q4_K_M.gguf into whyllm (pair with base model's mmproj)!")


def self_test() -> None:
    """Create a synthetic whyllm_rl_dataset.zip and verify end-to-end loading & TRL schema conversion."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        zpath = tmp_path / "whyllm_rl_dataset_test.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            zf.writestr("images/ep_1_s1.jpg", b"\xff\xd8\xff\xe0FAKEJPEG")
            zf.writestr(
                "sft_trajectories.jsonl",
                json.dumps({
                    "episode_id": "ep_1",
                    "app": "com.android.chrome",
                    "task": "下載圖片",
                    "step": 1,
                    "source": "human_demo",
                    "image": "images/ep_1_s1.jpg",
                    "prompt": "目前在圖片預覽頁",
                    "response": "Thought: 長按圖片叫出選單\nAction: long_press(point='<point>500 380</point>')",
                    "reward": 1.0,
                }, ensure_ascii=False) + "\n",
            )
            zf.writestr(
                "dpo_pairs.jsonl",
                json.dumps({
                    "episode_id": "ep_1",
                    "app": "com.android.chrome",
                    "task": "下載圖片",
                    "image": "images/ep_1_s1.jpg",
                    "prompt": "目前在圖片預覽頁",
                    "chosen": "Thought: 先長按圖片叫出選單\nAction: long_press(point='<point>500 380</point>')",
                    "rejected": "Thought: 直接點空白處\nAction: click(point='<point>500 603</point>')",
                    "reason": "human_takeover",
                }, ensure_ascii=False) + "\n",
            )

        sft_rows, dpo_rows = load_whyllm_zip(zpath, tmp_path / "work")
        assert len(sft_rows) == 1 and sft_rows[0]["image_abs"] is not None
        assert len(dpo_rows) == 1 and dpo_rows[0]["image_abs"] is not None
        sft_trl = build_trl_sft_records(sft_rows)
        dpo_trl = build_trl_dpo_records(dpo_rows)
        assert len(sft_trl) == 1 and sft_trl[0]["messages"][0]["content"][0]["type"] == "image"
        assert len(dpo_trl) == 1 and dpo_trl[0]["chosen"][0]["role"] == "assistant"
        print("[PASS] train_gui_dpo_lora.py self-test passed (ZIP parse + SFT/DPO TRL schema verified)!")


def main() -> None:
    ap = argparse.ArgumentParser(description="whyllm Offline RL (RFT SFT + DPO LoRA) trainer")
    ap.add_argument("--dataset", type=Path, help="Path to whyllm_rl_dataset_*.zip exported from whyllm")
    ap.add_argument("--base-model", default="ByteDance-Seed/UI-TARS-2B-SFT", help="HF base VLM repo")
    ap.add_argument("--mode", choices=["sft", "dpo", "rft+dpo"], default="dpo")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-6, help="DPO learning rate")
    ap.add_argument("--sft-lr", type=float, default=2e-5, help="SFT learning rate")
    ap.add_argument("--beta", type=float, default=0.1, help="DPO KL beta")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--output-dir", default="./out_gui_rl_lora")
    ap.add_argument("--dry-run", action="store_true", help="Inspect dataset statistics without GPU training")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    if not args.dataset or not args.dataset.exists():
        raise SystemExit("[ERROR] Please provide --dataset path/to/whyllm_rl_dataset.zip")

    work_dir = Path(tempfile.mkdtemp(prefix="whyllm_rl_"))
    try:
        sft_rows, dpo_rows = load_whyllm_zip(args.dataset, work_dir)
        sft_with_img = sum(1 for r in sft_rows if r.get("image_abs"))
        dpo_with_img = sum(1 for r in dpo_rows if r.get("image_abs"))
        print(f"[DATASET] Loaded {args.dataset.name}:")
        print(f"  - SFT/RFT trajectories : {len(sft_rows)} ({sft_with_img} with screenshots)")
        print(f"  - DPO preference pairs : {len(dpo_rows)} ({dpo_with_img} with screenshots)")
        if args.dry_run:
            if dpo_rows:
                print("\n[SAMPLE DPO PAIR]\n", json.dumps(build_trl_dpo_records(dpo_rows[:1])[0], ensure_ascii=False, indent=2))
            return
        run_training(args, sft_rows, dpo_rows)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
