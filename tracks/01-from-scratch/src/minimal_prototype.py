#!/usr/bin/env python3
"""
minicom-llmlab — Track 1 最小架構參考原型 (PyTorch)

集中演示四個 2025–2026 核心省算力模組的精簡實作，供學習與 30M–150M A/B 對照：
  1. BlockAttnRes (Kimi K3): 分塊深度維度輕量 Softmax 注意力殘差（O(N_blocks) 記憶體，非 Full O(L)）
  2. SharedKVAttention (Google Gemma 4 / MiniMax MSA2 思想): p-RoPE 僅作用於 Q/K，V 取旋轉前共享投影
  3. PerHeadMuon (Kimi K3 / GLM-5 Muon Split): 支援 dim=0 (QKV) / dim=1 (Wo) 逐頭正交化 + RMS 長寬比縮放
  4. ToyEngramMemTable (DeepSeek Engram + RAM Write-Back + Meta TF-IDF 遮罩介面):
     - 同 Batch 依 slot_id 先聚合梯度再做單次 Lazy Adam（避免高頻槽位重複步進）
     - 完整 Bias Correction（以每槽位實際更新次數校正）
     - Flush 同時持久化 weight / m / v / step_version / update_count（絕不清空優化器狀態）

注意：Apple Silicon (Mac) 正式跑實驗請優先使用原生 MLX（如 autoresearch-mlx），
      切勿在 Mac 上用 PyTorch MPS 做長時間 bf16 訓練。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:
    raise SystemExit(
        "此參考原型需要 PyTorch（Linux CUDA 實驗用）。\n"
        "若你在 Apple Silicon (Mac)，建議直接使用原生 MLX 專案（見 README.md）。"
    ) from exc


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class BlockAttnRes(nn.Module):
    """
    Kimi K3 風格 Block AttnRes：
    將深層殘差歷史壓縮為最多 max_blocks 個區塊摘要（O(N_blocks) 激活顯存，而非 Full AttnRes 的 O(L)），
    再用輕量 depth_query 動態檢索各區塊摘要與當前區塊內累積狀態。
    """

    def __init__(self, d_model: int, max_blocks: int = 8):
        super().__init__()
        self.max_blocks = max_blocks
        self.norm = RMSNorm(d_model)
        self.depth_query = nn.Parameter(torch.zeros(d_model))

    def forward(self, block_summaries: List[torch.Tensor], current_block_state: torch.Tensor) -> torch.Tensor:
        # 僅保留最近 max_blocks 個區塊摘要 + 當前區塊狀態，避免 O(L) 顯存爆炸
        sources = block_summaries[-(self.max_blocks - 1) :] + [current_block_state] if self.max_blocks > 1 else [current_block_state]
        stacked = torch.stack(sources, dim=0)  # [N_blocks, B, T, D]
        keys = self.norm(stacked)
        scores = torch.einsum("d,nbtd->nbt", self.depth_query, keys) / math.sqrt(keys.size(-1))
        weights = F.softmax(scores, dim=0).unsqueeze(-1)  # [N_blocks, B, T, 1]
        return (weights * stacked).sum(dim=0)


def apply_partial_rope(x: torch.Tensor, rope_fraction: float = 0.25, base: float = 10000.0) -> torch.Tensor:
    """
    Gemma 4 p-RoPE：僅對 head_dim 前 rope_fraction 維度施加旋轉位置編碼，其餘維度保持不變。
    x: [B, H, T, head_dim]
    """
    head_dim = x.size(-1)
    rot_dim = int(head_dim * rope_fraction)
    rot_dim = max(2, rot_dim - (rot_dim % 2))
    if rot_dim > head_dim:
        rot_dim = head_dim - (head_dim % 2)

    t = x.size(2)
    pos = torch.arange(t, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (torch.arange(0, rot_dim, 2, device=x.device, dtype=torch.float32) / rot_dim))
    angles = torch.outer(pos, inv_freq)  # [T, rot_dim // 2]
    cos = angles.cos()[None, None, :, :].to(x.dtype)
    sin = angles.sin()[None, None, :, :].to(x.dtype)

    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]
    x1, x2 = x_rot[..., ::2], x_rot[..., 1::2]
    rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    return torch.cat([rotated, x_pass], dim=-1)


class SharedKVAttention(nn.Module):
    """
    Gemma 4 / MSA2 思想：全局層共享單一 KV 投影（K = V 來源），砍半 KV 參數與 Cache。
    關鍵避坑：p-RoPE 僅施加於 Q 與 K；V 必須取旋轉前的未旋轉向量，絕不可先對 K 上 RoPE 再設 V = K。
    """

    def __init__(self, d_model: int, n_q_heads: int, n_kv_heads: int, rope_fraction: float = 0.25):
        super().__init__()
        assert d_model % n_q_heads == 0 and n_q_heads % n_kv_heads == 0
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_q_heads
        self.rope_fraction = rope_fraction
        self.wq = nn.Linear(d_model, n_q_heads * self.head_dim, bias=False)
        self.wkv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.n_q_heads, self.head_dim).transpose(1, 2)
        kv_raw = self.wkv(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        repeat = self.n_q_heads // self.n_kv_heads
        kv_rep = kv_raw.repeat_interleave(repeat, dim=1)

        # V 使用未經 RoPE 旋轉的共享投影；僅對 Q 與 K 施加 p-RoPE
        v = kv_rep
        q = apply_partial_rope(q, rope_fraction=self.rope_fraction)
        k = apply_partial_rope(kv_rep, rope_fraction=self.rope_fraction)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(out.transpose(1, 2).contiguous().view(b, t, -1))


class ToyEngramMemTable(nn.Module):
    """
    DeepSeek Engram + RAM Write-Back MemTable + Meta TF-IDF 稀疏更新遮罩概念示範。
    真實 Tier 1A NVMe 版本會將 backing_* 置於 4KiB 對齊裸檔（或 Append-only SSTable）並以 io_uring 異步預取。
    """

    def __init__(self, num_slots: int, d_model: int, dropout: float = 0.12):
        super().__init__()
        self.num_slots = num_slots
        self.d_model = d_model
        # Backing store 完整持久化 (weight, m, v, step_version, update_count)，Flush 時絕不丟棄優化器狀態
        self.register_buffer("backing_w", torch.randn(num_slots, d_model) * 0.02)
        self.register_buffer("backing_m", torch.zeros(num_slots, d_model))
        self.register_buffer("backing_v", torch.zeros(num_slots, d_model))
        self.register_buffer("backing_step", torch.zeros(num_slots, dtype=torch.long))
        self.register_buffer("backing_updates", torch.zeros(num_slots, dtype=torch.long))

        # RAM Write-Back MemTable: slot_id -> (w, m, v, last_step, update_count)
        self.memtable: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]] = {}
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)  # DeepSeek 零初始化防起步震盪
        self.drop = nn.Dropout(dropout)
        self.q_norm = RMSNorm(d_model)
        self.k_norm = RMSNorm(d_model)

    def hash_2gram(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids64 = input_ids.to(torch.int64)
        prev = F.pad(ids64[:, :-1], (1, 0), value=0)
        hashed = ((prev * 1315423911) ^ (ids64 * 2654435761)) & 0x7FFFFFFFFFFFFFFF
        return hashed % self.num_slots

    def lookup(self, slot_ids: torch.Tensor) -> torch.Tensor:
        flat_ids = slot_ids.reshape(-1).cpu()
        # 向量化讀取 backing_w，再用 MemTable 髒頁覆蓋
        out = self.backing_w.index_select(0, flat_ids).clone()
        if self.memtable:
            for idx, sid in enumerate(flat_ids.tolist()):
                if sid in self.memtable:
                    out[idx] = self.memtable[sid][0]
        return out.view(*slot_ids.shape, self.d_model)

    def forward(self, h: torch.Tensor, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        slot_ids = self.hash_2gram(input_ids)
        e = self.lookup(slot_ids).to(h.device).detach().requires_grad_(True)
        # 上下文感知門控 alpha_t
        qn = self.q_norm(h)
        kn = self.k_norm(self.wk(e))
        gate = torch.sigmoid((qn * kn).sum(dim=-1, keepdim=True) / math.sqrt(self.d_model))
        fused = self.out_proj(self.drop(gate * e))
        return h + fused, e

    @torch.no_grad()
    def sparse_memtable_step(
        self,
        slot_ids: torch.Tensor,
        e_grad: torch.Tensor,
        step_idx: int,
        lr: float = 5e-3,
        allowed_slots: Optional[set] = None,  # Meta TF-IDF Top-t 過濾介面
    ) -> int:
        """
        反向傳播全程在 RAM MemTable 完成稀疏 Lazy Adam：
          1. 先對同一個 Batch 內重複出現的 slot_id 聚合梯度（避免高頻槽位單步重複跑多次 Adam）。
          2. 依每槽位真實更新次數執行 Bias Correction，防止首次更新過衝 3.16×。
        """
        flat_ids = slot_ids.reshape(-1).tolist()
        flat_g = e_grad.detach().cpu().reshape(-1, self.d_model)

        # 1. 同 Batch 依 slot_id 累加梯度
        grad_accum: Dict[int, torch.Tensor] = {}
        for sid, g in zip(flat_ids, flat_g):
            if allowed_slots is not None and sid not in allowed_slots:
                continue  # TF-IDF 截斷（stop_gradient），保護舊知識並減少髒頁
            if sid in grad_accum:
                grad_accum[sid] = grad_accum[sid] + g
            else:
                grad_accum[sid] = g.clone()

        # 2. 對每個唯一槽位執行單次帶 Bias Correction 的 Lazy Adam
        updated = 0
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for sid, g_sum in grad_accum.items():
            if sid in self.memtable:
                w, m, v, last_step, n_upd = self.memtable[sid]
            else:
                w = self.backing_w[sid].clone()
                m = self.backing_m[sid].clone()
                v = self.backing_v[sid].clone()
                last_step = int(self.backing_step[sid].item())
                n_upd = int(self.backing_updates[sid].item())

            dt = max(1, step_idx - last_step) if n_upd > 0 else 1
            n_upd += 1
            m = (beta1**dt) * m + (1.0 - beta1) * g_sum
            v = (beta2**dt) * v + (1.0 - beta2) * (g_sum * g_sum)

            m_hat = m / (1.0 - beta1**n_upd)
            v_hat = v / (1.0 - beta2**n_upd)
            w = w - lr * m_hat / (v_hat.sqrt() + eps)

            self.memtable[sid] = (w, m, v, step_idx, n_upd)
            updated += 1
        return updated

    @torch.no_grad()
    def flush_sorted_to_backing(self) -> int:
        """
        每 K=256–512 步將髒頁連同優化器狀態 (w, m, v, step, updates) 一併寫回 Backing Store，
        避免 Flush 後 Adam 動量歸零造成 Loss 震盪。
        """
        flushed = 0
        for sid in sorted(self.memtable.keys()):
            w, m, v, last_step, n_upd = self.memtable[sid]
            self.backing_w[sid].copy_(w)
            self.backing_m[sid].copy_(m)
            self.backing_v[sid].copy_(v)
            self.backing_step[sid] = last_step
            self.backing_updates[sid] = n_upd
            flushed += 1
        self.memtable.clear()
        return flushed


@torch.no_grad()
def newton_schulz_orthogonalize(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5 步 Newton-Schulz 矩陣正交化（Muon 核心）。"""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        x = a * x + (b * a_mat + c * (a_mat @ a_mat)) @ x
    return x.T if transposed else x


@torch.no_grad()
def per_head_muon_update(
    param: torch.Tensor,
    grad: torch.Tensor,
    momentum_buf: torch.Tensor,
    lr: float,
    beta: float = 0.95,
    num_heads: int = 1,
    split_dim: int = 0,
    nesterov: bool = True,
) -> None:
    """
    Kimi K3 Per-Head Muon / GLM-5 Muon Split：
      - split_dim=0 適用 Q/K/V 投影 [n_heads * head_dim, d_model]
      - split_dim=1 適用輸出投影 Wo [d_model, n_heads * head_dim]
      - 套用標準 RMS 長寬比縮放 0.2 * sqrt(max(rows, cols))，避免不同形狀矩陣更新幅度失衡
    """
    momentum_buf.mul_(beta).add_(grad, alpha=1.0 - beta)
    update_in = grad.lerp(momentum_buf, beta) if nesterov else momentum_buf

    if num_heads > 1 and param.ndim == 2 and param.size(split_dim) % num_heads == 0:
        chunks = update_in.chunk(num_heads, dim=split_dim)
        ortho_chunks = []
        for ch in chunks:
            scale = 0.2 * math.sqrt(max(ch.size(0), ch.size(1)))
            ortho_chunks.append(newton_schulz_orthogonalize(ch) * scale)
        ortho = torch.cat(ortho_chunks, dim=split_dim)
    else:
        scale = 0.2 * math.sqrt(max(update_in.size(0), update_in.size(1)))
        ortho = newton_schulz_orthogonalize(update_in) * scale

    param.add_(ortho.to(param.dtype), alpha=-lr)


def smoke_test() -> None:
    torch.manual_seed(42)
    b, t, d = 2, 32, 128
    # 刻意製造重複 N-gram 以驗證同 Batch 梯度聚合邏輯
    x_ids = torch.randint(0, 64, (b, t))
    emb = nn.Embedding(64, d)
    attn = SharedKVAttention(d_model=d, n_q_heads=4, n_kv_heads=2, rope_fraction=0.25)
    attn_res = BlockAttnRes(d_model=d, max_blocks=4)
    engram = ToyEngramMemTable(num_slots=4096, d_model=d, dropout=0.0)

    proj_opt = torch.optim.AdamW(list(engram.wk.parameters()) + list(engram.out_proj.parameters()), lr=1e-2)
    mom_q = torch.zeros_like(attn.wq.weight)
    mom_o = torch.zeros_like(attn.wo.weight)

    last_loss = 0.0
    updated = 0
    flushed = 0

    # 跑 2 步：Step 1 因 out_proj 零初始化讓 out_proj 先獲得非零權重；Step 2 驗證 e_vecs.grad 真實非零回傳
    for step in (1, 2):
        proj_opt.zero_grad()
        attn.zero_grad()
        emb.zero_grad()

        h0 = emb(x_ids)
        h1, e_vecs = engram(h0, x_ids)
        h2 = attn_res([h0], h1)
        h3 = h2 + attn(h2)
        loss = h3.pow(2).mean()
        loss.backward()

        if step == 2:
            grad_norm = float(e_vecs.grad.abs().sum().item())
            assert grad_norm > 0.0, "Step 2 e_vecs.grad 不應為 0！"

        proj_opt.step()
        updated = engram.sparse_memtable_step(engram.hash_2gram(x_ids), e_vecs.grad, step_idx=step)
        per_head_muon_update(attn.wq.weight, attn.wq.weight.grad, mom_q, lr=1e-3, num_heads=4, split_dim=0)
        per_head_muon_update(attn.wo.weight, attn.wo.weight.grad, mom_o, lr=1e-3, num_heads=4, split_dim=1)
        last_loss = loss.item()

    flushed = engram.flush_sorted_to_backing()
    # 驗證 Flush 後優化器狀態已持久化而非歸零
    assert int(engram.backing_updates.max().item()) >= 2, "Flush 後 backing_updates 不應歸零！"
    assert float(engram.backing_v.abs().sum().item()) > 0.0, "Flush 後 backing_v 應保留二階動量！"
    print(
        f"[Smoke Test PASS] step2_loss={last_loss:.4f}, unique_memtable_updated={updated}, "
        f"flushed={flushed}, max_slot_updates={int(engram.backing_updates.max().item())}"
    )


if __name__ == "__main__":
    smoke_test()
