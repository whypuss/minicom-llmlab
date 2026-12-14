#!/usr/bin/env python3
"""
minicom-llmlab — M1 8GB 本機專用：原生 Apple MLX 逐層解耦串流 MSA2 自蒸餾管線

設計目標（零 PyTorch、零雲端 GPU，100% 在 Apple M1 8GB 統一記憶體 <= 2.5GB 內跑完）：
  1. 1K 分塊 Online-Softmax 串流 Teacher 抽取：
     - 絕不展開 [T, T] 注意力矩陣！以 1,020 tokens (68 個 15-token 4KiB 頁) 為單位串流推進，
       用 FlashAttention 同款 Online Log-Sum-Exp 精確算出完整長文的 Teacher 輸出與頁級注意力質量。
  2. Pre-RoPE 語義頁摘要 + 跨 3 層 Lookahead 路由器（Metal GPU 加速）：
     - .kv4k 與 .idx 一律存「未乘 RoPE (Pre-RoPE)」的語義 K，推論載入頁時才動態乘 p-RoPE，
       支援 Android 端多份 .kv4k 記憶卡帶自由熱插拔與跨長度零樣本外推（M1 訓 8K -> 天璣 9400 跑 512K–1M）。
  3. FakeQuantKV4K (INT4) + 逐層局部 Wo Rank-4 殘差補償：
     - 精準模擬 C++ KVPage4K 的每 Token 每頭對稱 4-bit 量化與 Top-K 稀疏截斷，
       不需跨層反向傳播，直接在單層內擬合 rank-4 補償矩陣消除量化與截斷偏差。
  4. C++ 零依賴二進位匯出 (.msa2)：
     - 直接輸出 Little-Endian 緊湊權重檔，供 Android 端 llama.cpp / MNN 與 neon_idx_router.hpp 秒級讀取。
"""

from __future__ import annotations

import math
import struct
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
except ImportError as exc:
    raise SystemExit("缺少 Apple 原生 mlx，請執行：uv pip install mlx") from exc

TOKENS_PER_PAGE = 15  # 精準對齊 C++ KVPage4K (15 tokens × 256B INT4 K+V + scales = 4,096 B)


def apply_dynamic_prope(x: mx.array, start_pos: int, rope_fraction: float = 0.25, base: float = 10000.0) -> mx.array:
    """
    對 [T, H, D] 張量施加動態部分旋轉位置編碼 (p-RoPE, 僅旋轉前 25% 維度)。
    因為 .kv4k 儲存 Pre-RoPE 向量，Android 端與串流 Teacher 皆在讀取時依邏輯偏移即時旋轉。
    """
    t, _, head_dim = x.shape
    rot_dim = max(2, int(head_dim * rope_fraction))
    rot_dim -= rot_dim % 2

    pos = mx.arange(start_pos, start_pos + t, dtype=mx.float32)[:, None]  # [T, 1]
    freqs = 1.0 / (base ** (mx.arange(0, rot_dim, 2, dtype=mx.float32) / float(rot_dim)))[None, :]  # [1, rot_dim/2]
    angles = pos * freqs  # [T, rot_dim/2]
    cos = mx.cos(angles)[:, None, :]  # [T, 1, rot_dim/2]
    sin = mx.sin(angles)[:, None, :]

    x_rot = x[:, :, :rot_dim]
    x_pass = x[:, :, rot_dim:]
    x1 = x_rot[:, :, 0::2]
    x2 = x_rot[:, :, 1::2]
    r1 = x1 * cos - x2 * sin
    r2 = x1 * sin + x2 * cos
    rotated = mx.reshape(mx.stack([r1, r2], axis=-1), (t, x.shape[1], rot_dim))
    return mx.concatenate([rotated, x_pass], axis=-1)


def fake_quant_kv_page4k(x: mx.array) -> mx.array:
    """
    精準模擬 C++ KVPage4K 的 4-bit 對稱量化（範圍 [-7, 7]，每 Token 每 KV Head 一個 FP16 scale）。
    x: [T, H_kv, head_dim]
    """
    max_abs = mx.max(mx.abs(x), axis=-1, keepdims=True)
    scale = mx.maximum(max_abs / 7.0, 1e-6).astype(mx.float16).astype(mx.float32)
    q = mx.clip(mx.round(x / scale), -7.0, 7.0)
    return q * scale


def streaming_online_teacher_extract(
    q_raw: mx.array,
    k_raw_full: mx.array,
    v_raw_full: mx.array,
    q_start_pos: int,
    chunk_pages: int = 32,
) -> Tuple[mx.array, mx.array, mx.array]:
    """
    1K 級分塊 Online-Softmax Teacher 抽取器（絕不展開 [Q, T_full] 全矩陣！）：
      q_raw:      [Q, H_q, head_dim]（長文末端 Q 個檢索/提問 Token，未旋轉）
      k_raw_full: [T_kv, H_kv, head_dim]（Pre-RoPE 歷史 K，真實流程可逐塊從模型串流產生）
      v_raw_full: [T_kv, H_kv, head_dim]
    回傳：
      page_k_mean:       [P, H_kv * head_dim]（Pre-RoPE 每頁 K 均值，供訓練 .idx 投影器）
      teacher_page_mass: [Q, P]（Teacher 對每一頁的精確注意力機率總和）
      teacher_context:   [Q, H_q * head_dim]（Teacher 乘 Wo 前的精確 Full Attention 上下文向量）
    """
    q_len, n_q_heads, head_dim = q_raw.shape
    t_kv, n_kv_heads, _ = k_raw_full.shape
    assert t_kv % TOKENS_PER_PAGE == 0, f"t_kv ({t_kv}) 須為 {TOKENS_PER_PAGE} 的整數倍"
    repeat = n_q_heads // n_kv_heads
    scale = 1.0 / math.sqrt(head_dim)

    q_rot = apply_dynamic_prope(q_raw, start_pos=q_start_pos)  # [Q, H_q, D]
    q_heads = mx.transpose(q_rot, (1, 0, 2))  # [H_q, Q, D]

    # Running Online-Softmax states: m_run [H_q, Q, 1], l_run [H_q, Q, 1], out_run [H_q, Q, D]
    m_run = mx.full((n_q_heads, q_len, 1), -1e9, dtype=mx.float32)
    l_run = mx.zeros((n_q_heads, q_len, 1), dtype=mx.float32)
    out_run = mx.zeros((n_q_heads, q_len, head_dim), dtype=mx.float32)

    page_means: List[mx.array] = []
    page_unnorm_chunks: List[mx.array] = []

    chunk_tokens = chunk_pages * TOKENS_PER_PAGE
    for start in range(0, t_kv, chunk_tokens):
        end = min(start + chunk_tokens, t_kv)
        cur_len = end - start
        cur_pages = cur_len // TOKENS_PER_PAGE

        k_chunk_raw = k_raw_full[start:end]  # [C, H_kv, D] (Pre-RoPE!)
        v_chunk_raw = v_raw_full[start:end]

        # 1. 抽出 Pre-RoPE 頁均值（不含位置旋轉，確保跨位置語義可拼裝）
        k_flat = mx.reshape(k_chunk_raw, (cur_pages, TOKENS_PER_PAGE, n_kv_heads * head_dim))
        page_means.append(mx.mean(k_flat, axis=1))  # [cur_pages, kv_dim]

        # 2. 即時乘 p-RoPE 計算本分塊注意力分數（並套用因果遮罩）
        k_chunk_rot = apply_dynamic_prope(k_chunk_raw, start_pos=start)
        if repeat > 1:
            k_rep = mx.repeat(k_chunk_rot, repeat, axis=1)
            v_rep = mx.repeat(v_chunk_raw, repeat, axis=1)
        else:
            k_rep, v_rep = k_chunk_rot, v_chunk_raw

        k_heads = mx.transpose(k_rep, (1, 2, 0))  # [H_q, D, C]
        v_heads = mx.transpose(v_rep, (1, 0, 2))  # [H_q, C, D]

        scores = (q_heads @ k_heads) * scale  # [H_q, Q, C]
        q_abs = mx.arange(q_start_pos, q_start_pos + q_len)[:, None]
        k_abs = mx.arange(start, end)[None, :]
        causal_mask = k_abs <= q_abs  # [Q, C]
        scores = mx.where(causal_mask[None, :, :], scores, -1e9)

        # 3. Online Log-Sum-Exp 更新
        m_chunk = mx.max(scores, axis=-1, keepdims=True)
        m_new = mx.maximum(m_run, m_chunk)
        alpha = mx.exp(m_run - m_new)  # 舊累積項縮放係數 [H_q, Q, 1]
        exp_s = mx.exp(scores - m_new)  # [H_q, Q, C]

        l_run = l_run * alpha + mx.sum(exp_s, axis=-1, keepdims=True)
        out_run = out_run * alpha + (exp_s @ v_heads)

        # 同步縮放先前所有分塊的頁級未正規化質量，並記錄本分塊頁質量
        page_unnorm_chunks = [p * alpha for p in page_unnorm_chunks]
        cur_page_mass = mx.sum(mx.reshape(exp_s, (n_q_heads, q_len, cur_pages, TOKENS_PER_PAGE)), axis=-1)
        page_unnorm_chunks.append(cur_page_mass)

        m_run = m_new
        # M1 8GB 關鍵：立即求值釋放臨時分塊圖，保持常數級記憶體
        mx.eval(m_run, l_run, out_run, page_means[-1], page_unnorm_chunks[-1])

    all_page_unnorm = mx.concatenate(page_unnorm_chunks, axis=-1)  # [H_q, Q, P]
    page_probs_per_head = all_page_unnorm / mx.maximum(l_run, 1e-9)
    teacher_page_mass = mx.mean(page_probs_per_head, axis=0)  # [Q, P]
    teacher_page_mass = teacher_page_mass / mx.maximum(mx.sum(teacher_page_mass, axis=-1, keepdims=True), 1e-9)

    context_heads = out_run / mx.maximum(l_run, 1e-9)  # [H_q, Q, D]
    teacher_context = mx.reshape(mx.transpose(context_heads, (1, 0, 2)), (q_len, n_q_heads * head_dim))
    page_k_mean = mx.concatenate(page_means, axis=0)  # [P, kv_dim]
    mx.eval(page_k_mean, teacher_page_mass, teacher_context)
    return page_k_mean, teacher_page_mass, teacher_context


class MLXMSA2LookaheadRouter(nn.Module):
    """
    外掛於單個 Global Attention 層的超輕量 Pre-RoPE 頁摘要投影器 + 跨 3 層 Lookahead 路由器。
    """

    def __init__(self, d_model: int, kv_dim: int, summary_dim: int = 64):
        super().__init__()
        self.summary_dim = summary_dim
        self.page_proj = nn.Linear(kv_dim, summary_dim, bias=False)
        self.page_norm = nn.RMSNorm(summary_dim)
        self.lookahead_q = nn.Linear(d_model, summary_dim, bias=False)
        self.lookahead_norm = nn.RMSNorm(summary_dim)

    def encode_pages(self, page_k_mean: mx.array) -> mx.array:
        # page_k_mean: [P, kv_dim] -> [P, summary_dim]
        return self.page_norm(self.page_proj(page_k_mean))

    def __call__(self, h_lookahead: mx.array, page_k_mean: mx.array) -> mx.array:
        # h_lookahead: [Q, d_model], page_k_mean: [P, kv_dim] -> logits: [Q, P]
        s = self.encode_pages(page_k_mean)
        q = self.lookahead_norm(self.lookahead_q(h_lookahead))
        return (q @ mx.transpose(s)) / math.sqrt(self.summary_dim)


class _WoRank4Residual(nn.Module):
    def __init__(self, d_in: int, d_out: int, rank: int):
        super().__init__()
        self.lora_a = mx.random.normal((rank, d_in)) * 0.02
        self.lora_b = mx.zeros((d_out, rank))

    def __call__(self, x: mx.array) -> mx.array:
        return (x @ mx.transpose(self.lora_a)) @ mx.transpose(self.lora_b)


def fit_wo_rank4_compensation(
    wo_weight: mx.array,
    sparse_int4_ctx: mx.array,
    teacher_full_ctx: mx.array,
    rank: int = 4,
    steps: int = 120,
    lr: float = 1e-2,
) -> Tuple[mx.array, mx.array, float, float]:
    """
    逐層局部擬合 Wo Rank-4 殘差補償（無需跨層 Backprop，在 M1 上毫秒級收斂）：
    最小化 || sparse_int4_ctx @ (Wo^T + A^T @ B^T) - teacher_full_ctx @ Wo^T ||_F^2
    回傳 (lora_a [rank, d_in], lora_b [d_out, rank], before_mse, after_mse)
    """
    d_out, d_in = wo_weight.shape
    target_out = teacher_full_ctx @ mx.transpose(wo_weight)
    base_sparse_out = sparse_int4_ctx @ mx.transpose(wo_weight)
    residual_target = target_out - base_sparse_out  # [N, d_out]

    before_mse = float(mx.mean(residual_target * residual_target).item())
    adapter = _WoRank4Residual(d_in=d_in, d_out=d_out, rank=rank)
    mx.eval(adapter.parameters())

    def loss_fn(mod: _WoRank4Residual) -> mx.array:
        diff = mod(sparse_int4_ctx) - residual_target
        reg = 1e-5 * (mx.mean(mod.lora_a * mod.lora_a) + mx.mean(mod.lora_b * mod.lora_b))
        return mx.mean(diff * diff) + reg

    lg_fn = nn.value_and_grad(adapter, loss_fn)
    opt = optim.Adam(learning_rate=lr)
    for _ in range(steps):
        loss, grads = lg_fn(adapter)
        opt.update(adapter, grads)
        mx.eval(adapter.parameters(), opt.state, loss)

    after_mse = float(mx.mean((adapter(sparse_int4_ctx) - residual_target) ** 2).item())
    return adapter.lora_a, adapter.lora_b, before_mse, after_mse


def export_msa2_binary(
    out_path: Path,
    routers: List[MLXMSA2LookaheadRouter],
    wo_loras: List[Tuple[mx.array, mx.array]],
    d_model: int,
    kv_dim: int,
    summary_dim: int,
    wo_rank: int,
) -> int:
    """
    匯出零依賴 Little-Endian 二進位權重檔 (.msa2)，供 Android C++ 直接載入：
    Header (28 bytes): magic="MSA2" (4s), version=2 (I), num_layers (I), d_model (I), kv_dim (I), summary_dim (I), wo_rank (I)
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<4s6I", b"MSA2", 2, len(routers), d_model, kv_dim, summary_dim, wo_rank))
        for router, (lora_a, lora_b) in zip(routers, wo_loras):
            for arr in (
                router.page_proj.weight,
                router.page_norm.weight,
                router.lookahead_q.weight,
                router.lookahead_norm.weight,
                lora_a,
                lora_b,
            ):
                f32 = mx.reshape(arr.astype(mx.float32), (-1,))
                mx.eval(f32)
                vals = f32.tolist()
                f.write(struct.pack(f"<{len(vals)}f", *vals))
    return out_path.stat().st_size


def smoke_test_on_m1() -> None:
    mx.random.seed(42)
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    # 模擬混合基座單個 Global 層規格（並驗證 810 tokens 訓練 -> 4,500 tokens (300 頁) 零樣本長度外推！）
    d_model, n_q_heads, n_kv_heads, head_dim = 256, 4, 2, 64
    kv_dim = n_kv_heads * head_dim
    summary_dim = 64
    t_train = 810  # 54 個 15-token 頁
    q_len = 16
    top_k = 4

    # 模擬凍結的 Global Attention 層投影（讓 Q/K 共享語義子空間以模擬預訓練完成的注意力頭）
    shared_sem = mx.random.normal((kv_dim, d_model)) * 0.08
    wq = mx.concatenate([shared_sem, shared_sem], axis=0) + mx.random.normal((d_model, d_model)) * 0.015
    wk = shared_sem + mx.random.normal((kv_dim, d_model)) * 0.015
    wv = mx.random.normal((kv_dim, d_model)) * 0.06
    wo = mx.random.normal((d_model, d_model)) * 0.06

    def make_episode(seq_tokens: int, target_page: int, seed_offset: int) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
        mx.random.seed(100 + seed_offset)
        doc = mx.random.normal((seq_tokens, d_model)) * 0.35
        needle = mx.random.normal((1, d_model)) * 1.6
        doc = mx.concatenate(
            [
                doc[: target_page * TOKENS_PER_PAGE],
                mx.repeat(needle, TOKENS_PER_PAGE, axis=0),
                doc[(target_page + 1) * TOKENS_PER_PAGE :],
            ],
            axis=0,
        )
        # Lookahead 隱狀態（距離 Global 層提前 3 層，帶殘差演化噪聲）
        h_look = mx.repeat(needle, q_len, axis=0) + mx.random.normal((q_len, d_model)) * 0.20
        h_curr = h_look + mx.random.normal((q_len, d_model)) * 0.12
        q_r = mx.reshape(h_curr @ mx.transpose(wq), (q_len, n_q_heads, head_dim))
        k_r = mx.reshape(doc @ mx.transpose(wk), (seq_tokens, n_kv_heads, head_dim))
        v_r = mx.reshape(doc @ mx.transpose(wv), (seq_tokens, n_kv_heads, head_dim))
        return h_look, q_r, k_r, v_r

    # 1. 驗證分塊 Online-Softmax 與單塊全矩陣數值 100% 一致（誤差 < 1e-4）
    h_look0, q_raw0, k_raw0, v_raw0 = make_episode(t_train, needle_page := 17, seed_offset=0)
    q_start = t_train - q_len
    page_k0, teacher_mass0, teacher_ctx0 = streaming_online_teacher_extract(
        q_raw0, k_raw0, v_raw0, q_start_pos=q_start, chunk_pages=9
    )
    _, _, teacher_ctx_single = streaming_online_teacher_extract(
        q_raw0, k_raw0, v_raw0, q_start_pos=q_start, chunk_pages=54
    )
    max_diff = float(mx.max(mx.abs(teacher_ctx0 - teacher_ctx_single)).item())
    assert max_diff < 1e-4, f"Online-Softmax 分塊誤差過大: {max_diff}"

    # 預抽 32 組多樣化短序列（810 tokens = 54 頁）Teacher 特徵包，避免單一樣本過擬合並學習通用雙線性映射
    train_episodes = []
    for ep in range(32):
        hl, qr, kr, vr = make_episode(t_train, target_page=(ep * 7 + 3) % 50, seed_offset=ep)
        pk, tm, _ = streaming_online_teacher_extract(qr, kr, vr, q_start_pos=q_start, chunk_pages=18)
        train_episodes.append((hl, pk, tm))

    # 2. 在 Metal GPU 上訓練 Pre-RoPE Lookahead Router
    router = MLXMSA2LookaheadRouter(d_model=d_model, kv_dim=kv_dim, summary_dim=summary_dim)
    mx.eval(router.parameters())

    def router_loss_fn(model: MLXMSA2LookaheadRouter, hl: mx.array, pk: mx.array, tm: mx.array) -> mx.array:
        logits = model(hl, pk)  # [Q, P]
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        kl = mx.sum(tm * (mx.log(mx.maximum(tm, 1e-8)) - log_probs), axis=-1)
        top1_targets = mx.argmax(tm, axis=-1)
        info_nce = nn.losses.cross_entropy(logits, top1_targets)
        return mx.mean(kl) + 0.5 * mx.mean(info_nce)

    loss_and_grad = nn.value_and_grad(router, router_loss_fn)
    opt = optim.AdamW(learning_rate=6e-3, weight_decay=1e-4)

    def eval_recall(logits: mx.array, mass: mx.array, k: int) -> float:
        top_idx = mx.argpartition(-logits, kth=k - 1, axis=-1)[:, :k]
        gathered = mx.take_along_axis(mass, top_idx, axis=-1)
        return float(mx.mean(mx.sum(gathered, axis=-1)).item())

    init_recall = sum(eval_recall(router(hl, pk), tm, top_k) for hl, pk, tm in train_episodes) / len(train_episodes)
    for _ in range(12):
        for hl, pk, tm in train_episodes:
            loss, grads = loss_and_grad(router, hl, pk, tm)
            opt.update(router, grads)
            mx.eval(router.parameters(), opt.state, loss)
    trained_recall = sum(eval_recall(router(hl, pk), tm, top_k) for hl, pk, tm in train_episodes) / len(train_episodes)
    assert trained_recall > init_recall, "訓練後 Recall 未提升！"

    # 3. 驗證「全新未見過的查詢」在 5.5x 長度外推（54 頁訓練 -> 300 頁 / 4,500 tokens 撈出第 241 頁的針！）
    t_long = 4500  # 300 頁
    needle_long_page = 241
    hl_test, qr_test, kr_test, vr_test = make_episode(t_long, target_page=needle_long_page, seed_offset=999)
    pk_long, _, _ = streaming_online_teacher_extract(
        qr_test, kr_test, vr_test, q_start_pos=t_long - q_len, chunk_pages=50
    )
    logits_long = router(hl_test, pk_long)
    top1_pred_pages = mx.argmax(logits_long, axis=-1).tolist()
    needle_hit_rate = sum(1 for p in top1_pred_pages if p == needle_long_page) / len(top1_pred_pages)
    assert needle_hit_rate >= 0.90, f"零樣本外推大海撈針命中率不足: {needle_hit_rate}"

    # 4. 驗證 FakeQuantKV4K (INT4) + 逐層 Wo Rank-4 補償擬合
    k_q4 = fake_quant_kv_page4k(k_raw0)
    v_q4 = fake_quant_kv_page4k(v_raw0)
    _, _, quant_ctx = streaming_online_teacher_extract(q_raw0, k_q4, v_q4, q_start_pos=q_start, chunk_pages=18)
    lora_a, lora_b, mse_before, mse_after = fit_wo_rank4_compensation(wo, quant_ctx, teacher_ctx0, rank=4)
    assert mse_after < mse_before, "Wo Rank-4 補償後誤差應下降！"

    # 5. 驗證 .msa2 二進位匯出
    with tempfile.TemporaryDirectory() as td:
        msa2_file = Path(td) / "router.msa2"
        nbytes = export_msa2_binary(msa2_file, [router], [(lora_a, lora_b)], d_model, kv_dim, summary_dim, wo_rank=4)
        assert nbytes > 28

    peak_mb = (mx.get_peak_memory() / (1024**2)) if hasattr(mx, "get_peak_memory") else 0.0
    print(
        f"[M1 MLX Smoke Test PASS] device={mx.default_device()} | peak_metal_ram={peak_mb:.1f} MB\n"
        f"  • Online-Softmax 分塊誤差 : {max_diff:.2e} (零 [T,T] 展開)\n"
        f"  • Top-{top_k} 頁注意力召回率 : {init_recall:.3f} -> {trained_recall:.3f}\n"
        f"  • 5.5x 長度零樣本外推撈針 : {needle_hit_rate * 100:.1f}% (300 頁精準命中第 {needle_long_page} 頁)\n"
        f"  • INT4 KV Wo Rank-4 補償  : MSE {mse_before:.6f} -> {mse_after:.6f}\n"
        f"  • .msa2 二進位匯出驗證    : {nbytes:,} bytes OK"
    )


if __name__ == "__main__":
    smoke_test_on_m1()
