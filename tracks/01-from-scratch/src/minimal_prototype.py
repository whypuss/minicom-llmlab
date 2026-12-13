#!/usr/bin/env python3
"""
minicom-llmlab — Track 1 最小架構參考原型 (PyTorch)

集中演示四個 2025–2026 核心省算力模組的精簡實作，供學習與 30M–150M A/B 對照：
  1. BlockAttnRes (Kimi K3): 深度維度輕量 Softmax 注意力殘差，消除 PreNorm 稀釋
  2. SharedKVAttention (Google Gemma 4 / MiniMax MSA2 思想): K = V 單向量複用
  3. PerHeadMuon (Kimi K3 / GLM-5 Muon Split): 逐頭 Newton-Schulz 正交化優化器
  4. ToyEngramWithMemTable (DeepSeek Engram + RAM Write-Back + Meta TF-IDF 遮罩介面)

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
    """Kimi K3 風格：在網路深度維度上用輕量 Query 動態檢索先前各層狀態。"""

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.depth_query = nn.Parameter(torch.zeros(d_model))

    def forward(self, history: List[torch.Tensor]) -> torch.Tensor:
        # history: list of [B, T, D]
        stacked = torch.stack(history, dim=0)  # [L, B, T, D]
        keys = self.norm(stacked)
        scores = torch.einsum("d,lbtd->lbt", self.depth_query, keys) / math.sqrt(keys.size(-1))
        weights = F.softmax(scores, dim=0).unsqueeze(-1)  # [L, B, T, 1]
        return (weights * stacked).sum(dim=0)


class SharedKVAttention(nn.Module):
    """Gemma 4 / MSA2 思想：全局層直接以 K 向量兼任 V（K = V），砍半 KV 佔用。"""

    def __init__(self, d_model: int, n_q_heads: int, n_kv_heads: int):
        super().__init__()
        assert d_model % n_q_heads == 0 and n_q_heads % n_kv_heads == 0
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_q_heads
        self.wq = nn.Linear(d_model, n_q_heads * self.head_dim, bias=False)
        self.wkv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.n_q_heads, self.head_dim).transpose(1, 2)
        kv = self.wkv(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        repeat = self.n_q_heads // self.n_kv_heads
        k = kv.repeat_interleave(repeat, dim=1)
        v = k  # K = V 複用
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(out.transpose(1, 2).contiguous().view(b, t, -1))


class ToyEngramMemTable(nn.Module):
    """
    DeepSeek Engram + RAM Write-Back MemTable + Meta TF-IDF 稀疏更新遮罩概念示範。
    真實 Tier 1A NVMe 版本會將 backing_store 置於 O_DIRECT 4KiB 裸檔並以 io_uring 異步預取。
    """

    def __init__(self, num_slots: int, d_model: int, dropout: float = 0.12):
        super().__init__()
        self.num_slots = num_slots
        self.d_model = d_model
        # Backing store（示範版存於主記憶體；生產版為 4KiB 對齊 NVMe 檔）
        self.register_buffer("backing_store", torch.randn(num_slots, d_model) * 0.02)
        # RAM Write-Back MemTable: slot_id -> (weight, m, v, step_version)
        self.memtable: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = {}
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)  # DeepSeek 零初始化防起步震盪
        self.drop = nn.Dropout(dropout)
        self.q_norm = RMSNorm(d_model)
        self.k_norm = RMSNorm(d_model)

    def hash_2gram(self, input_ids: torch.Tensor) -> torch.Tensor:
        prev = F.pad(input_ids[:, :-1], (1, 0), value=0)
        return ((prev * 1315423911) ^ (input_ids * 2654435761)) % self.num_slots

    def lookup(self, slot_ids: torch.Tensor) -> torch.Tensor:
        flat_ids = slot_ids.reshape(-1).tolist()
        rows = []
        for sid in flat_ids:
            if sid in self.memtable:
                rows.append(self.memtable[sid][0])
            else:
                rows.append(self.backing_store[sid])
        return torch.stack(rows, dim=0).view(*slot_ids.shape, self.d_model)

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
        """反向傳播全程在 RAM MemTable 完成稀疏 Lazy Adam，零 SSD 寫入。"""
        flat_ids = slot_ids.reshape(-1).tolist()
        flat_g = e_grad.detach().cpu().reshape(-1, self.d_model)
        updated = 0
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for sid, g in zip(flat_ids, flat_g):
            if allowed_slots is not None and sid not in allowed_slots:
                continue  # TF-IDF 截斷（stop_gradient），保護舊知識並減少髒頁
            if sid in self.memtable:
                w, m, v, last_step = self.memtable[sid]
            else:
                w = self.backing_store[sid].clone()
                m = torch.zeros_like(w)
                v = torch.zeros_like(w)
                last_step = step_idx - 1
            dt = max(1, step_idx - last_step)
            m = (beta1**dt) * m + (1 - beta1) * g
            v = (beta2**dt) * v + (1 - beta2) * (g * g)
            w = w - lr * m / (v.sqrt() + eps)
            self.memtable[sid] = (w, m, v, step_idx)
            updated += 1
        return updated

    @torch.no_grad()
    def flush_sorted_to_backing(self) -> int:
        """每 K=256–512 步按槽位（LBA）升序批量寫回，壓低 SSD 寫入放大。"""
        flushed = 0
        for sid in sorted(self.memtable.keys()):
            w, _, _, _ = self.memtable[sid]
            self.backing_store[sid].copy_(w)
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
) -> None:
    """Kimi K3 Per-Head Muon / GLM-5 Muon Split：逐注意力頭切分後各自正交化。"""
    momentum_buf.mul_(beta).add_(grad, alpha=1.0 - beta)
    if num_heads > 1 and param.ndim == 2 and param.size(0) % num_heads == 0:
        chunks = momentum_buf.chunk(num_heads, dim=0)
        ortho = torch.cat([newton_schulz_orthogonalize(ch) for ch in chunks], dim=0)
    else:
        ortho = newton_schulz_orthogonalize(momentum_buf)
    param.add_(ortho.to(param.dtype), alpha=-lr)


def smoke_test() -> None:
    torch.manual_seed(42)
    b, t, d = 2, 32, 128
    x_ids = torch.randint(0, 1000, (b, t))
    emb = nn.Embedding(1000, d)
    attn = SharedKVAttention(d_model=d, n_q_heads=4, n_kv_heads=2)
    attn_res = BlockAttnRes(d_model=d)
    engram = ToyEngramMemTable(num_slots=4096, d_model=d)

    h0 = emb(x_ids)
    h1, e_vecs = engram(h0, x_ids)
    h2 = attn_res([h0, h1])
    h3 = h2 + attn(h2)
    loss = h3.pow(2).mean()
    loss.backward()

    updated = engram.sparse_memtable_step(engram.hash_2gram(x_ids), e_vecs.grad, step_idx=1)
    flushed = engram.flush_sorted_to_backing()
    mom = torch.zeros_like(attn.wq.weight)
    per_head_muon_update(attn.wq.weight, attn.wq.weight.grad, mom, lr=1e-3, num_heads=4)
    print(f"[Smoke Test PASS] loss={loss.item():.4f}, memtable_updated={updated}, flushed={flushed}")


if __name__ == "__main__":
    smoke_test()
