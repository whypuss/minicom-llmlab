#!/usr/bin/env python3
"""
minicom-llmlab — First-Principles Hardware Budget Calculator
估算不同硬體配置下的顯存/統一記憶體、NVMe IOPS、TBW 磨損、GPU 利用率與總訓練時間。
無需第三方套件（Python 3 標準函式庫即可執行）。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict


@dataclass
class Scenario:
    name: str
    mode: str  # "pretrain_full" | "qlora_4bit" | "dense_nvme_offload" | "engram_nvme"
    params_b: float
    total_tokens_b: float
    micro_batch_tokens: int
    optimizer: str  # "adamw" | "muon"
    vram_or_unified_gb: float
    is_unified_memory: bool
    sustained_tflops: float
    # NVMe Engram / Offload parameters
    engram_params_b: float = 0.0
    nvme_iops_4k: float = 150_000.0
    nvme_sustained_gbps: float = 2.0
    nvme_tbw_rating: float = 1200.0
    ram_hit_rate: float = 0.80
    flush_every_steps: int = 256
    memtable_flush_gb: float = 8.0


PRESETS: Dict[str, Scenario] = {
    "m1-8gb-qlora": Scenario(
        name="Tier 0: M1 8GB Mac — 1.5B 4-bit MLX QLoRA (5M 精選蒸餾 Token)",
        mode="qlora_4bit",
        params_b=1.5,
        total_tokens_b=0.005,
        micro_batch_tokens=1024,
        optimizer="adamw",
        vram_or_unified_gb=8.0,
        is_unified_memory=True,
        sustained_tflops=1.2,
    ),
    "m1-8gb-toy-50m": Scenario(
        name="Tier 0: M1 8GB Mac — 50M 純記憶體架構玩具實驗 (20M Token)",
        mode="pretrain_full",
        params_b=0.05,
        total_tokens_b=0.02,
        micro_batch_tokens=2048,
        optimizer="muon",
        vram_or_unified_gb=8.0,
        is_unified_memory=True,
        sustained_tflops=1.5,
    ),
    "m1-8gb-pretrain-1b": Scenario(
        name="Tier 0: M1 8GB Mac — 1B 從頭預訓練 100B Token（反面教材示範）",
        mode="pretrain_full",
        params_b=1.0,
        total_tokens_b=100.0,
        micro_batch_tokens=2048,
        optimizer="muon",
        vram_or_unified_gb=8.0,
        is_unified_memory=True,
        sustained_tflops=1.5,
    ),
    "linux-12gb-dense-nvme": Scenario(
        name="Tier 1A: RTX 3080 Ti 12GB — 7B 稠密全參 NVMe Offload（反面教材）",
        mode="dense_nvme_offload",
        params_b=7.0,
        total_tokens_b=0.32,
        micro_batch_tokens=4096,
        optimizer="adamw",
        vram_or_unified_gb=12.0,
        is_unified_memory=False,
        sustained_tflops=60.0,
        nvme_sustained_gbps=2.0,
        nvme_tbw_rating=1200.0,
    ),
    "linux-12gb-engram": Scenario(
        name="Tier 1A: RTX 3080 Ti 12GB + 64GB RAM — 1.5B Muon 骨幹 + 20B NVMe Engram",
        mode="engram_nvme",
        params_b=1.5,
        total_tokens_b=10.0,
        micro_batch_tokens=4096,
        optimizer="muon",
        vram_or_unified_gb=12.0,
        is_unified_memory=False,
        sustained_tflops=60.0,
        engram_params_b=20.0,
        nvme_iops_4k=150_000.0,
        nvme_sustained_gbps=2.0,
        nvme_tbw_rating=1200.0,
        ram_hit_rate=0.80,
        flush_every_steps=256,
        memtable_flush_gb=8.0,
    ),
    "mac-64gb-unified": Scenario(
        name="Tier 2: Mac 64GB (M4 Max / M5) — 0.8B 骨幹 + 4B 活躍 Engram 常駐統一記憶體",
        mode="pretrain_full",
        params_b=0.8,
        total_tokens_b=5.0,
        micro_batch_tokens=4096,
        optimizer="muon",
        vram_or_unified_gb=64.0,
        is_unified_memory=True,
        sustained_tflops=18.0,
        engram_params_b=4.0,
    ),
}


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} 秒"
    if seconds < 3600:
        return f"{seconds / 60:.1f} 分鐘"
    if seconds < 86400:
        return f"{seconds / 3600:.1f} 小時"
    if seconds < 86400 * 365:
        return f"{seconds / 86400:.1f} 天"
    return f"{seconds / (86400 * 365.25):.2f} 年"


def evaluate(sc: Scenario) -> None:
    print("=" * 72)
    print(f"情境：{sc.name}")
    print("=" * 72)

    # 1. Active memory estimate (GB)
    if sc.mode == "qlora_4bit":
        # 4-bit base (~0.55 B/param) + LoRA + 8-bit Adam + activations (~1.8 GB)
        active_mem_gb = sc.params_b * 0.65 + 1.8
    elif sc.mode == "dense_nvme_offload":
        active_mem_gb = min(sc.vram_or_unified_gb * 0.88, 10.5)
    else:
        # BF16 weights (2B) + BF16 grads (2B) + optimizer (Muon BF16 ~2B vs AdamW FP32 ~8B)
        # 註：若骨幹啟用 FP32 Master Weights 需再加 4B/param；純 BF16 訓練須搭配 Stochastic Rounding
        bytes_per_param = 6.0 if sc.optimizer == "muon" else 12.0
        # 估算激活 + 詞表輸出 Logits（以 ~1.2 GB/B 參數 + micro_batch_tokens 線性項保守估算）
        logits_and_act_gb = max(0.5, sc.params_b * 1.2 + (sc.micro_batch_tokens / 4096.0) * 1.0)
        active_mem_gb = sc.params_b * bytes_per_param + logits_and_act_gb
        if sc.is_unified_memory and sc.engram_params_b > 0:
            # 訓練期統一記憶體 Engram 須存可更新 BF16 權重 + 8-bit/4-bit 優化器狀態（~3.8 B/param，非推論 2-bit）
            active_mem_gb += sc.engram_params_b * 3.8

    safe_limit = sc.vram_or_unified_gb * (0.75 if sc.is_unified_memory else 0.92)
    mem_status = "PASS" if active_mem_gb <= safe_limit else "FAIL (超載 / 觸發 OOM 或 Swap 雪崩)"

    # 2. Compute time per step & total wall-clock
    flops_coeff = 4.0 if sc.mode == "qlora_4bit" else 6.0
    flops_per_step = flops_coeff * (sc.params_b * 1e9) * sc.micro_batch_tokens
    t_compute_s = flops_per_step / (sc.sustained_tflops * 1e12)

    total_steps = (sc.total_tokens_b * 1e9) / sc.micro_batch_tokens

    # 3. NVMe I/O & TBW analysis
    t_io_s = 0.0
    total_tbw = 0.0
    io_overlap_ok = True

    if sc.mode == "dense_nvme_offload":
        state_gb = sc.params_b * 16.0  # mixed precision + AdamW
        io_per_step_gb = state_gb * 1.875  # read ~16N + write ~14N
        t_io_s = io_per_step_gb / sc.nvme_sustained_gbps
        write_per_step_gb = state_gb * 0.89
        # Include conservative TLC WAF = 1.8x
        total_tbw = (total_steps * write_per_step_gb / 1024.0) * 1.8
        io_overlap_ok = False
    elif sc.mode == "engram_nvme":
        # 2 layers x 2 heads, 45% in-batch dedup, then RAM hit rate
        raw_lookups = sc.micro_batch_tokens * 4
        unique_lookups = raw_lookups * 0.55
        nvme_misses = unique_lookups * (1.0 - sc.ram_hit_rate)
        t_io_s = nvme_misses / sc.nvme_iops_4k
        io_overlap_ok = t_io_s < t_compute_s * 0.5
        amortized_write_gb_per_step = sc.memtable_flush_gb / sc.flush_every_steps
        # Append-only SSTable/WAL 採保守 WAF=1.5x（若採原地 4K 覆寫 WAF 會達 2.5-4x）
        total_tbw = (total_steps * amortized_write_gb_per_step / 1024.0) * 1.5

    if sc.mode == "dense_nvme_offload":
        step_time_s = t_compute_s + t_io_s
    elif sc.mode == "engram_nvme":
        # 計入 PCIe 傳輸、CPU Lazy Adam 與分攤後的 MemTable Flush 停頓（保守 +12% 系統開銷）
        flush_amortized_s = (sc.memtable_flush_gb / sc.nvme_sustained_gbps) / sc.flush_every_steps
        step_time_s = max(t_compute_s, t_io_s) * 1.12 + flush_amortized_s
    else:
        # 計入 Kernel Launch、梯度同步與端側熱管理等真實框架開銷（保守 +15%）
        step_time_s = t_compute_s * 1.15

    gpu_util = (t_compute_s / step_time_s) * 100.0 if step_time_s > 0 else 0.0
    total_time_s = total_steps * step_time_s

    print(f"• 模式 / 優化器      : {sc.mode} / {sc.optimizer}")
    print(f"• 骨幹參數 / 語料量  : {sc.params_b:.3f}B params / {sc.total_tokens_b:.4f}B tokens ({int(total_steps):,} steps)")
    print(f"• 預估活躍記憶體     : {active_mem_gb:.2f} GB / 安全上限 {safe_limit:.2f} GB  --> [{mem_status}]")
    print(f"• 單步 GPU 計算耗時  : {t_compute_s * 1000:.1f} ms")
    if t_io_s > 0:
        print(f"• 單步 NVMe I/O 耗時 : {t_io_s * 1000:.1f} ms (是否可被計算隱藏: {'是' if io_overlap_ok else '否'})")
    print(f"• 預估 GPU 利用率    : {gpu_util:.1f}%")
    print(f"• 預估總訓練時間     : {format_duration(total_time_s)}")
    if total_tbw > 0:
        wear_pct = (total_tbw / sc.nvme_tbw_rating) * 100.0
        print(f"• 預估 SSD NAND 磨損 : {total_tbw:.2f} TBW（佔標稱 {sc.nvme_tbw_rating:.0f} TBW 的 {wear_pct:.2f}%）")

    # Verdict
    verdicts = []
    if active_mem_gb > safe_limit:
        verdicts.append("記憶體超限：請縮減參數量、改用 4-bit QLoRA，或升級硬體。")
    if total_time_s > 86400 * 30:
        verdicts.append("時間不可行：預估超過 30 天，建議改走「方向二：基座後訓練 + OPD 蒸餾」或租雲端卡。")
    if total_tbw > sc.nvme_tbw_rating * 0.2:
        verdicts.append("SSD 壽命高危：單次訓練消耗超過 20% TBW，嚴禁在消費級或焊死 SSD 上執行！")
    if gpu_util < 20.0:
        verdicts.append("I/O 嚴重瓶頸：GPU 利用率低於 20%，算力幾乎全在空等磁盤。")

    print("-" * 72)
    if not verdicts:
        print("總評：[可行] 資源、時間與壽命皆落在合理工程區間內。")
    else:
        print("總評：[不建議 / 不可行]")
        for v in verdicts:
            print(f"  - {v}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="minicom-llmlab 硬體預算與可行性第一性原理試算器")
    parser.add_argument(
        "--preset",
        choices=list(PRESETS.keys()) + ["all"],
        default="all",
        help="選擇預設情境，或使用 all 一次輸出全部對比",
    )
    parser.add_argument("--params-b", type=float, help="覆寫骨幹參數量 (單位: B)")
    parser.add_argument("--tokens-b", type=float, help="覆寫總訓練 Token 數 (單位: B)")
    parser.add_argument("--mem-gb", type=float, help="覆寫 VRAM 或統一記憶體大小 (GB)")
    parser.add_argument("--tflops", type=float, help="覆寫持續算力 (TFLOPS)")
    args = parser.parse_args()

    keys = list(PRESETS.keys()) if args.preset == "all" else [args.preset]
    for k in keys:
        sc = Scenario(**PRESETS[k].__dict__)
        if args.params_b is not None:
            sc.params_b = args.params_b
        if args.tokens_b is not None:
            sc.total_tokens_b = args.tokens_b
        if args.mem_gb is not None:
            sc.vram_or_unified_gb = args.mem_gb
        if args.tflops is not None:
            sc.sustained_tflops = args.tflops
        evaluate(sc)


if __name__ == "__main__":
    main()
