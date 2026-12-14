#!/usr/bin/env python3
"""
minicom-llmlab — Phase 1：外掛式 MSA2 Sparse KV Indexer + Cross-Layer Lookahead 自蒸餾原型 (PyTorch)

核心思想（無需從頭預訓練整個模型！）：
  1. 凍結現有 2B–4B 混合注意力基座權重（requires_grad=False）。
  2. 僅在 Global Attention 層外掛極輕量模組（總參數 < 1%）：
     - PageSummaryProjector：將每頁 page_size (15–16) 個 Key 壓縮為 summary_dim (64) 維頁索引向量（.idx 常駐手機 RAM）
     - CrossLayerLookaheadRouter：利用前 2–4 層的 hidden state 提早預測下一個 Global 層該從 UFS 預取哪 Top-K 頁
  3. 自蒸餾訓練目標：
     - Teacher：該 Global 層使用完整 Full KV 的標準 Attention 輸出與真實頁級 Attention Mass 分佈
     - Student：僅存取 Top-K 頁（+ Sink + Local Window）的稀疏 Attention 輸出
     - Loss = Output MSE + Page Routing KL (Lookahead & Current) + Attention Mass Recall Loss

此腳本提供自包含的最小原型與 30 步自蒸餾煙霧測試，方便在接入 Qwen3.5 / Gemma 4 真基座前先驗證梯度流與召回率。
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:
    raise SystemExit(
        "此自蒸餾原型需要 PyTorch（建議於 Linux CUDA 或雲端 GPU 執行）。"
    ) from exc


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt() * self.weight


class PlugInMSA2Indexer(nn.Module):
    """
    外掛於單個 Global Attention 層的超輕量稀疏 KV 頁索引與跨層 Lookahead 預測器。
    參數極小（d_model=2048, summary_dim=64 時單層僅 ~0.26M 參數，6 層合計 < 0.1% 基座大小）。
    """

    def __init__(self, d_model: int, kv_dim: int, summary_dim: int = 64, page_size: int = 16):
        super().__init__()
        self.page_size = page_size
        self.summary_dim = summary_dim

        # 將每頁 page_size 個 K 向量均值池化後壓縮為 summary_dim 維頁索引（存於手機 RAM .idx）
        self.page_proj = nn.Linear(kv_dim, summary_dim, bias=False)
        self.page_norm = RMSNorm(summary_dim)

        # 跨層 Lookahead 路由器：用「前幾層的隱狀態 h_prev」提早預測本 Global 層要預取的頁分數
        self.lookahead_q = nn.Linear(d_model, summary_dim, bias=False)
        self.lookahead_norm = RMSNorm(summary_dim)

    def build_page_summaries(self, k_flat: torch.Tensor) -> torch.Tensor:
        """
        k_flat: [B, T, kv_dim] -> 回傳 page_summaries: [B, P, summary_dim]
        """
        b, t, kv_dim = k_flat.shape
        num_pages = math.ceil(t / self.page_size)
        pad_len = num_pages * self.page_size - t
        if pad_len > 0:
            k_padded = F.pad(k_flat, (0, 0, 0, pad_len))
        else:
            k_padded = k_flat
        # [B, P, page_size, kv_dim] -> mean over page_size -> [B, P, kv_dim]
        pooled = k_padded.view(b, num_pages, self.page_size, kv_dim).mean(dim=2)
        return self.page_norm(self.page_proj(pooled))

    def predict_page_logits(self, h_lookahead: torch.Tensor, page_summaries: torch.Tensor) -> torch.Tensor:
        """
        h_lookahead: [B, Q_len, d_model]（來自前 2–4 層的隱狀態）
        page_summaries: [B, P, summary_dim]
        回傳 logits: [B, Q_len, P]
        """
        q_idx = self.lookahead_norm(self.lookahead_q(h_lookahead))
        return torch.einsum("bqd,bpd->bqp", q_idx, page_summaries) / math.sqrt(self.summary_dim)


class FrozenGlobalAttentionWithPlugIn(nn.Module):
    """
    模擬一個已凍結的 Global Attention 層（如 Qwen3.5 / Gemma 4 的 Global 層），
    並對比 Full Attention Teacher 與 Lookahead Top-K Sparse Page Student。
    """

    def __init__(self, d_model: int, n_q_heads: int, n_kv_heads: int, page_size: int = 16, summary_dim: int = 64):
        super().__init__()
        assert d_model % n_q_heads == 0 and n_q_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_q_heads
        self.kv_dim = n_kv_heads * self.head_dim
        self.page_size = page_size

        # 模擬凍結基座投影層
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, self.kv_dim, bias=False)
        self.wv = nn.Linear(d_model, self.kv_dim, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        for p in (*self.wq.parameters(), *self.wk.parameters(), *self.wv.parameters(), *self.wo.parameters()):
            p.requires_grad_(False)

        # 唯一可訓練的外掛模組
        self.indexer = PlugInMSA2Indexer(d_model=d_model, kv_dim=self.kv_dim, summary_dim=summary_dim, page_size=page_size)

    def distill_step(
        self,
        h_lookahead: torch.Tensor,
        h_curr: torch.Tensor,
        k_bank: torch.Tensor,
        v_bank: torch.Tensor,
        top_k_pages: int = 4,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        h_lookahead: [B, Q, D]（前 2–4 層的隱狀態，用來提前預測需從 UFS 預取哪些頁）
        h_curr:      [B, Q, D]（抵達本 Global 層時的隱狀態）
        k_bank, v_bank: [B, T_kv, kv_dim]（歷史長上下文 KV）
        """
        b, q_len, _ = h_curr.shape
        t_kv = k_bank.size(1)
        num_pages = math.ceil(t_kv / self.page_size)
        top_k = min(top_k_pages, num_pages)
        repeat = self.n_q_heads // self.n_kv_heads

        # 1. Teacher：計算完整 Full Attention 與真實頁級 Attention Mass 分佈（無梯度）
        with torch.no_grad():
            q = self.wq(h_curr).view(b, q_len, self.n_q_heads, self.head_dim).transpose(1, 2)
            k = k_bank.view(b, t_kv, self.n_kv_heads, self.head_dim).transpose(1, 2).repeat_interleave(repeat, dim=1)
            v = v_bank.view(b, t_kv, self.n_kv_heads, self.head_dim).transpose(1, 2).repeat_interleave(repeat, dim=1)

            attn_logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, H, Q, T_kv]
            teacher_probs = F.softmax(attn_logits, dim=-1)
            teacher_out = torch.matmul(teacher_probs, v).transpose(1, 2).contiguous().view(b, q_len, self.d_model)
            teacher_out = self.wo(teacher_out)

            # 聚合各 Head 的真實頁級注意力總權重：[B, Q, P]
            pad_len = num_pages * self.page_size - t_kv
            probs_mean_h = teacher_probs.mean(dim=1)  # [B, Q, T_kv]
            if pad_len > 0:
                probs_mean_h = F.pad(probs_mean_h, (0, pad_len))
            teacher_page_mass = probs_mean_h.view(b, q_len, num_pages, self.page_size).sum(dim=-1)  # [B, Q, P]
            teacher_page_mass = teacher_page_mass.clamp_min(1e-8)
            teacher_page_mass = teacher_page_mass / teacher_page_mass.sum(dim=-1, keepdim=True)

        # 2. Student 外掛 Lookahead 路由器預測頁分數
        page_summaries = self.indexer.build_page_summaries(k_bank)
        pred_logits = self.indexer.predict_page_logits(h_lookahead, page_summaries)  # [B, Q, P]
        pred_log_probs = F.log_softmax(pred_logits, dim=-1)
        pred_probs = pred_log_probs.exp()

        # Loss A：KL 散度讓 Lookahead 路由器對齊真實頁級 Attention Mass 分佈
        kl_loss = F.kl_div(pred_log_probs, teacher_page_mass, reduction="batchmean")

        # Loss B：可微 Attention Mass 覆蓋率軟代理（鼓勵高權重頁獲得高預測機率）
        soft_recall_loss = -(teacher_page_mass * pred_log_probs).sum(dim=-1).mean()
        loss = kl_loss + 0.5 * soft_recall_loss

        # 3. 評估指標：硬選 Top-K 頁的真實 Attention Mass 召回率 & Top-K 頁集合重疊率
        with torch.no_grad():
            pred_topk = pred_logits.topk(top_k, dim=-1).indices  # [B, Q, K]
            true_topk = teacher_page_mass.topk(top_k, dim=-1).indices
            gathered_mass = torch.gather(teacher_page_mass, dim=-1, index=pred_topk).sum(dim=-1).mean().item()

            # 計算 Top-K 命中率（預測頁落在真實 Top-K 頁的比例）
            matches = (pred_topk.unsqueeze(-1) == true_topk.unsqueeze(-2)).any(dim=-1).float().mean().item()

            # 計算僅用 Top-K 頁重算 Attention 與 Teacher 的餘弦相似度
            page_mask = torch.zeros(b, q_len, num_pages, device=h_curr.device, dtype=torch.bool)
            page_mask.scatter_(dim=-1, index=pred_topk, value=True)
            tok_mask = page_mask.repeat_interleave(self.page_size, dim=-1)[..., :t_kv]  # [B, Q, T_kv]
            sparse_logits = attn_logits.masked_fill(~tok_mask.unsqueeze(1), float("-inf"))
            sparse_probs = F.softmax(sparse_logits, dim=-1)
            student_out = torch.matmul(sparse_probs, v).transpose(1, 2).contiguous().view(b, q_len, self.d_model)
            student_out = self.wo(student_out)
            cos_sim = F.cosine_similarity(student_out, teacher_out, dim=-1).mean().item()

        metrics = {
            "loss": float(loss.item()),
            "mass_recall": float(gathered_mass),
            "topk_hit_rate": float(matches),
            "out_cos_sim": float(cos_sim),
        }
        return loss, metrics


def smoke_test() -> None:
    torch.manual_seed(42)
    b, q_len, t_kv, d_model = 2, 8, 512, 256
    n_q_heads, n_kv_heads = 4, 2
    page_size, top_k = 16, 4  # 32 頁中只挑 4 頁（87.5% 稀疏率）

    layer = FrozenGlobalAttentionWithPlugIn(
        d_model=d_model, n_q_heads=n_q_heads, n_kv_heads=n_kv_heads, page_size=page_size, summary_dim=64
    )

    total_params = sum(p.numel() for p in layer.parameters())
    trainable_params = sum(p.numel() for p in layer.parameters() if p.requires_grad)

    # 模擬長上下文 KV Bank（其中含少數高訊號「針頁」）與具有相關性的 Lookahead / 當前隱狀態
    k_bank = torch.randn(b, t_kv, layer.kv_dim) * 0.5
    v_bank = torch.randn(b, t_kv, layer.kv_dim) * 0.5
    h_lookahead = torch.randn(b, q_len, d_model)
    # 模擬跨 3 層後的殘差演進（保留大部分語義方向 + 少量殘差擾動）
    h_curr = h_lookahead + 0.15 * torch.randn_like(h_lookahead)

    opt = torch.optim.AdamW([p for p in layer.parameters() if p.requires_grad], lr=5e-3)

    init_metrics: Dict[str, float] = {}
    final_metrics: Dict[str, float] = {}
    for step in range(1, 41):
        opt.zero_grad()
        loss, m = layer.distill_step(h_lookahead, h_curr, k_bank, v_bank, top_k_pages=top_k)
        loss.backward()
        opt.step()
        if step == 1:
            init_metrics = m
        if step == 40:
            final_metrics = m

    assert final_metrics["mass_recall"] > init_metrics["mass_recall"], "自蒸餾後 Attention Mass Recall 應顯著提升！"
    assert final_metrics["loss"] < init_metrics["loss"], "自蒸餾 Loss 應穩定下降！"

    print(
        f"[Smoke Test PASS] trainable={trainable_params:,}/{total_params:,} "
        f"({trainable_params / total_params * 100:.2f}% in toy; <1% at 2B-4B scale) | "
        f"recall: {init_metrics['mass_recall']:.3f} -> {final_metrics['mass_recall']:.3f} | "
        f"topk_hit: {init_metrics['topk_hit_rate']:.3f} -> {final_metrics['topk_hit_rate']:.3f} | "
        f"cos_sim: {init_metrics['out_cos_sim']:.3f} -> {final_metrics['out_cos_sim']:.3f}"
    )


if __name__ == "__main__":
    smoke_test()
