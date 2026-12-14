#!/usr/bin/env python3
"""
minicom-llmlab — Phase 1 真實基座 M1 8GB 原生 MLX 外掛自蒸餾訓練腳本

功能：
  直接載入 Hugging Face 4-bit MLX 混合注意力基座（預設 mlx-community/Qwen3.5-2B-MLX-4bit），
  自動辨識所有 Global Attention 層（跳過 Gated DeltaNet / 線性注意力層），
  在 Apple M1 8GB 統一記憶體 <= 2.8 GB 內執行：
    1. 凍結 4-bit 基座，逐層流式抽樣 Pre-RoPE K 頁摘要與真實 Teacher 頁級注意力分佈
    2. 在 Metal GPU 上訓練每層的 MLXMSA2LookaheadRouter (Page KL + InfoNCE Loss)
    3. 逐層擬合 FakeQuantKV4K (INT4) 的 Wo Rank-4 殘差補償
    4. 匯出供天璣 9400 Android C++ (FlashKVPager v2 + NeonIdxRouter) 讀取的 router.msa2

用法範例（請先 source setup_external_cache.sh 並啟動 .venv-mlx）：
  # 1. 檢查模型 Global 層結構（快速驗證）
  python3 tracks/01-mobile-flash-kv/src/train_real_mlx_router.py --inspect-only

  # 2. 快速煙霧訓練（8 組 1,500 tokens 多針樣本，幾分鐘跑完並產出 router.msa2）
  python3 tracks/01-mobile-flash-kv/src/train_real_mlx_router.py --episodes 8 --seq-len 1500 --epochs 6
"""

from __future__ import annotations

import argparse
import gc
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

# 匯入同目錄的核心 MLX 串流自蒸餾原語
sys.path.insert(0, str(Path(__file__).resolve().parent))
from msa2_mlx_distill import (  # noqa: E402
    TOKENS_PER_PAGE,
    MLXMSA2LookaheadRouter,
    export_msa2_binary,
    fake_quant_kv_page4k,
    fit_wo_rank4_compensation,
    streaming_online_teacher_extract,
)

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402


def discover_global_attention_layers(model: Any) -> Tuple[List[Any], List[int]]:
    """
    自動遍歷 mlx-lm 模型的所有 Transformer 層，找出具備標準 Full/Global Attention
    (self_attn 含 q_proj / k_proj / v_proj / o_proj) 的層索引，自動跳過線性/Gated DeltaNet 層。
    """
    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)
    if layers is None:
        raise RuntimeError("無法在模型中找到 .layers 屬性，請確認為標準 mlx-lm 模型。")

    global_indices: List[int] = []
    for idx, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is not None and all(hasattr(attn, attr) for attr in ("q_proj", "k_proj", "v_proj", "o_proj")):
            global_indices.append(idx)

    if not global_indices:
        raise RuntimeError("未偵測到任何標準 self_attn (q/k/v/o_proj) Global 層。")
    return list(layers), global_indices


def build_synthetic_needle_tokens(tokenizer: Any, seq_len: int, seed: int) -> List[int]:
    """
    建立多樣化「大海撈針」長文 Token 序列，於隨機位置植入唯一關鍵事實，並在結尾提出對應查詢。
    """
    rng = random.Random(seed)
    code_word = f"KEY-{rng.randint(10000, 99999)}"
    city = rng.choice(["Taipei", "Tokyo", "Zurich", "Kyoto", "Seoul", "Oslo", "Vienna", "Lisbon"])
    filler_sentences = [
        "Distributed systems balance latency, throughput, and memory locality across storage tiers. ",
        "Modern mobile processors combine high-frequency cores with high-bandwidth LPDDR5X memory. ",
        "Sparse attention routes queries to compact page summaries before fetching 4KiB blocks. ",
        "Quantization compresses weights and caches while preserving semantic retrieval accuracy. ",
    ]
    needle_text = f" IMPORTANT RECORD: The secret vault code for {city} is {code_word}. Remember {code_word}. "
    query_text = f"\nQuestion: What is the secret vault code for {city}? Answer: The code is {code_word}."

    needle_ids = tokenizer.encode(needle_text)
    query_ids = tokenizer.encode(query_text)
    filler_pool = [tokenizer.encode(s) for s in filler_sentences]

    target_body = max(TOKENS_PER_PAGE * 4, seq_len - len(query_ids) - len(needle_ids))
    insert_at = rng.randint(TOKENS_PER_PAGE * 2, max(TOKENS_PER_PAGE * 2, target_body - TOKENS_PER_PAGE * 2))

    body: List[int] = []
    while len(body) < target_body:
        body.extend(rng.choice(filler_pool))
    body = body[:target_body]

    full_ids = body[:insert_at] + needle_ids + body[insert_at:] + query_ids
    # 對齊 TOKENS_PER_PAGE (15) 的整數倍
    aligned_len = (len(full_ids) // TOKENS_PER_PAGE) * TOKENS_PER_PAGE
    return full_ids[:aligned_len]


def extract_episode_features_from_real_model(
    model: Any,
    layers: List[Any],
    global_indices: List[int],
    token_ids: List[int],
    lookahead_gap: int = 3,
    query_tail: int = 32,
) -> Dict[int, Tuple[mx.array, mx.array, mx.array, mx.array, mx.array]]:
    """
    以 4-bit 凍結模型執行單次無梯度前向，僅抓取：
      - 每個 Global 層 g 的 Pre-RoPE page_k_mean, teacher_page_mass, teacher_context
      - 提前 lookahead_gap 層的末尾 query_tail 個隱狀態 h_lookahead
      - 該層量化後 INT4 KV 計算出的 quant_context（供 Wo Rank-4 補償）
    全程無 Backprop，1,500–8,190 tokens 在 M1 8GB 上峰值 RAM <= 2.4 GB。
    """
    backbone = getattr(model, "model", model)
    embed = getattr(backbone, "embed_tokens")

    x_ids = mx.array([token_ids], dtype=mx.int32)  # [1, T]
    h = embed(x_ids)  # [1, T, D]
    mx.eval(h)

    t_len = h.shape[1]
    q_tail = min(query_tail, t_len // 2)
    q_start = t_len - q_tail

    # 預先標記哪些前置層需要暫存末尾 q_tail 個隱狀態作為 Lookahead 輸入
    lookahead_src_for_g = {g: max(0, g - lookahead_gap) for g in global_indices}
    needed_lookahead_layers = set(lookahead_src_for_g.values())
    saved_lookahead: Dict[int, mx.array] = {}
    extracted: Dict[int, Tuple[mx.array, mx.array, mx.array, mx.array, mx.array]] = {}

    global_set = set(global_indices)
    for idx, layer in enumerate(layers):
        if idx in needed_lookahead_layers:
            # 只保留最後 q_tail 個 token 的隱狀態（僅幾十 KB！）
            saved_lookahead[idx] = h[0, q_start:, :].astype(mx.float32)
            mx.eval(saved_lookahead[idx])

        if idx in global_set:
            attn = layer.self_attn
            norm_fn = getattr(layer, "input_layernorm", None)
            h_in = norm_fn(h) if norm_fn is not None else h

            # 取出 Pre-RoPE 的 Q (僅末尾 q_tail)、K (全序列)、V (全序列)
            q_flat = attn.q_proj(h_in[:, q_start:, :])[0].astype(mx.float32)  # [Q, q_dim]
            k_flat = attn.k_proj(h_in)[0].astype(mx.float32)  # [T, kv_dim]
            v_flat = attn.v_proj(h_in)[0].astype(mx.float32)  # [T, kv_dim]

            n_q_heads = getattr(attn, "n_heads", getattr(attn, "num_heads", None))
            n_kv_heads = getattr(attn, "n_kv_heads", getattr(attn, "num_key_value_heads", n_q_heads))
            head_dim = getattr(attn, "head_dim", k_flat.shape[-1] // n_kv_heads)
            if n_q_heads is None:
                n_q_heads = q_flat.shape[-1] // head_dim
            # 部分新架構 (如 Qwen3.5 gated attention) q_proj 可能輸出 2× (Q + gate)，取前 n_q_heads * head_dim
            q_eff_dim = n_q_heads * head_dim
            if q_flat.shape[-1] > q_eff_dim:
                q_flat = q_flat[:, :q_eff_dim]

            q_raw = mx.reshape(q_flat, (q_tail, n_q_heads, head_dim))
            k_raw = mx.reshape(k_flat, (t_len, n_kv_heads, head_dim))
            v_raw = mx.reshape(v_flat, (t_len, n_kv_heads, head_dim))

            page_k_mean, teacher_mass, teacher_ctx = streaming_online_teacher_extract(
                q_raw, k_raw, v_raw, q_start_pos=q_start, chunk_pages=32
            )
            # 同步算一次 INT4 FakeQuant 上下文供 Wo Rank-4 補償
            k_q4 = fake_quant_kv_page4k(k_raw)
            v_q4 = fake_quant_kv_page4k(v_raw)
            _, _, quant_ctx = streaming_online_teacher_extract(
                q_raw, k_q4, v_q4, q_start_pos=q_start, chunk_pages=32
            )

            h_look = saved_lookahead[lookahead_src_for_g[idx]]
            extracted[idx] = (h_look, page_k_mean, teacher_mass, teacher_ctx, quant_ctx)
            mx.eval(extracted[idx])

        # 推進該層前向（使用因果遮罩；單純推論無需保留計算圖）
        h = layer(h, mask="causal", cache=None)
        mx.eval(h)

    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description="minicom-llmlab — M1 8GB 真實 4-bit MLX 基座 MSA2 外掛自蒸餾")
    parser.add_argument("--model", default="mlx-community/Qwen3.5-2B-MLX-4bit", help="Hugging Face MLX 4-bit 基座 ID")
    parser.add_argument("--inspect-only", action="store_true", help="僅載入模型並印出 Global 層與維度，不跑訓練")
    parser.add_argument("--episodes", type=int, default=8, help="合成多針長文組數（煙霧測試建議 8，正式建議 200-500）")
    parser.add_argument("--seq-len", type=int, default=1500, help="每組序列長度（M1 8GB 建議 1500-8190，須為 15 倍數）")
    parser.add_argument("--query-tail", type=int, default=32, help="每組結尾抽取的查詢 Token 數")
    parser.add_argument("--summary-dim", type=int, default=64, help="Pre-RoPE 頁摘要維度（預設 64，對齊 NEON SDOT）")
    parser.add_argument("--wo-rank", type=int, default=4, help="INT4 量化補償 Wo LoRA 秩（預設 4）")
    parser.add_argument("--epochs", type=int, default=8, help="每層路由器訓練輪數")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(os.environ.get("MINICOM_OUTPUT_DIR", "./outputs")) / "qwen35_2b_router.msa2",
        help="輸出 .msa2 二進位檔路徑",
    )
    args = parser.parse_args()

    from mlx_lm import load

    t0 = time.perf_counter()
    print(f"[1/4] 載入 4-bit MLX 基座 ({args.model})，快取位置：{os.environ.get('HF_HOME', '~/.cache')}...")
    model, tokenizer = load(args.model)
    layers, global_indices = discover_global_attention_layers(model)

    first_attn = layers[global_indices[0]].self_attn
    d_model = getattr(model.args, "hidden_size", 2048)
    n_kv_heads = getattr(first_attn, "n_kv_heads", getattr(first_attn, "num_key_value_heads", 2))
    head_dim = getattr(first_attn, "head_dim", 128)
    kv_dim = n_kv_heads * head_dim

    print(
        f"[OK] 模型載入完成 ({time.perf_counter() - t0:.1f}s) | 總層數={len(layers)} | "
        f"Global Attention 層 ({len(global_indices)} 層)={global_indices}"
    )
    print(f"     d_model={d_model}, kv_dim={kv_dim} ({n_kv_heads} heads × {head_dim}), summary_dim={args.summary_dim}")

    if args.inspect_only:
        return

    # 2. 串流抽取凍結基座 Teacher 特徵
    print(f"[2/4] 抽取 {args.episodes} 組 {args.seq_len}-token 多針樣本特徵（無反向傳播，M1 記憶體安全）...")
    per_layer_data: Dict[int, List[Tuple[mx.array, mx.array, mx.array, mx.array, mx.array]]] = {
        g: [] for g in global_indices
    }
    for ep in range(args.episodes):
        toks = build_synthetic_needle_tokens(tokenizer, args.seq_len, seed=42 + ep)
        feats = extract_episode_features_from_real_model(
            model, layers, global_indices, toks, lookahead_gap=3, query_tail=args.query_tail
        )
        for g in global_indices:
            per_layer_data[g].append(feats[g])
        if (ep + 1) % max(1, args.episodes // 4) == 0 or ep == args.episodes - 1:
            peak_gb = (mx.get_peak_memory() / (1024**3)) if hasattr(mx, "get_peak_memory") else 0.0
            print(f"  -> 進度 {ep + 1}/{args.episodes} | 峰值 Metal 記憶體: {peak_gb:.2f} GB")

    # 預先取出各 Global 層的 Wo 權重（反量化為 fp32 供局部補償擬合），接著釋放 4-bit 主幹省 RAM
    wo_weights: Dict[int, mx.array] = {}
    for g in global_indices:
        o_proj = layers[g].self_attn.o_proj
        if hasattr(o_proj, "scales"):
            w_deq = mx.dequantize(
                o_proj.weight, o_proj.scales, o_proj.biases, group_size=o_proj.group_size, bits=o_proj.bits
            ).astype(mx.float32)
        else:
            w_deq = o_proj.weight.astype(mx.float32)
        mx.eval(w_deq)
        wo_weights[g] = w_deq

    del model, layers
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

    # 3. 逐層訓練 MLXMSA2LookaheadRouter 與 Wo Rank-4 補償
    print(f"[3/4] 開始在 Metal GPU 逐層訓練 {len(global_indices)} 個外掛路由器與 INT4 補償...")
    routers: List[MLXMSA2LookaheadRouter] = []
    wo_loras: List[Tuple[mx.array, mx.array]] = []

    for g in global_indices:
        router = MLXMSA2LookaheadRouter(d_model=d_model, kv_dim=kv_dim, summary_dim=args.summary_dim)
        mx.eval(router.parameters())

        def loss_fn(m: MLXMSA2LookaheadRouter, hl: mx.array, pk: mx.array, tm: mx.array) -> mx.array:
            logits = m(hl, pk)
            log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            kl = mx.sum(tm * (mx.log(mx.maximum(tm, 1e-8)) - log_probs), axis=-1)
            top1 = mx.argmax(tm, axis=-1)
            return mx.mean(kl) + 0.5 * mx.mean(nn.losses.cross_entropy(logits, top1))

        lg = nn.value_and_grad(router, loss_fn)
        opt = optim.AdamW(learning_rate=5e-3, weight_decay=1e-4)

        episodes_g = per_layer_data[g]
        for _ in range(args.epochs):
            for hl, pk, tm, _, _ in episodes_g:
                loss, grads = lg(router, hl, pk, tm)
                opt.update(router, grads)
                mx.eval(router.parameters(), opt.state, loss)

        # 合併所有 episode 的上下文做逐層 Wo Rank-4 補償
        all_t_ctx = mx.concatenate([x[3] for x in episodes_g], axis=0)
        all_q_ctx = mx.concatenate([x[4] for x in episodes_g], axis=0)
        la, lb, mse0, mse1 = fit_wo_rank4_compensation(
            wo_weights[g], all_q_ctx, all_t_ctx, rank=args.wo_rank, steps=80
        )
        print(f"  -> Global Layer {g:2d}: final_loss={float(loss.item()):.4f} | Wo INT4 MSE {mse0:.5f} -> {mse1:.5f}")
        routers.append(router)
        wo_loras.append((la, lb))

    # 4. 匯出 .msa2 二進位權重檔
    nbytes = export_msa2_binary(args.output, routers, wo_loras, d_model, kv_dim, args.summary_dim, args.wo_rank)
    print(f"[4/4 DONE] 已匯出天璣 9400 外掛路由器權重：{args.output} ({nbytes / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
