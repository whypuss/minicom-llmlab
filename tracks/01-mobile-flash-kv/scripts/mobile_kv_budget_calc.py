#!/usr/bin/env python3
"""
minicom-llmlab — Mobile 512K–1M Flash KV 第一性原理硬體試算器

估算不同手機硬體、混合注意力基座與上下文長度下的：
  1. Flash .kv4k 持久化檔案大小（GB）
  2. 常駐 RAM 頁摘要索引 (.idx) 大小（MB）
  3. App 總記憶體佔用 vs. iOS Jetsam / Android LMK 安全上限
  4. 單 Token 解碼實讀 4KiB 頁數、UFS 4.0 I/O 延遲與 Lookahead 隱藏率
  5. Chunked Prefill 入庫寫入量與 Flash 壽命影響

零第三方依賴（Python 3 標準函式庫即可執行）。
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Dict


@dataclass
class MobileScenario:
    name: str
    params_b: float
    weight_bits: float
    global_layers: int
    context_tokens: int
    tokens_per_4k_page: int
    summary_bytes_per_page: int
    top_k_pages: int
    ram_hot_cache_mb: float
    ram_hit_rate: float
    app_ram_ceiling_gb: float
    ufs_4k_randread_iops: float
    sustained_decode_tok_s: float
    runtime_overhead_gb: float = 0.45  # Metal/Vulkan runtime + activations + pinned sink/window


PRESETS: Dict[str, MobileScenario] = {
    "d9400-128k-pure-ram": MobileScenario(
        name="對照基線：天璣 9400 (12GB) — Qwen3.5-2B (6 Global 層) + 128K 純 RAM 4-bit KV（免碰硬碟）",
        params_b=2.0,
        weight_bits=4.5,
        global_layers=6,
        context_tokens=131_072,
        tokens_per_4k_page=15,
        summary_bytes_per_page=0,
        top_k_pages=0,
        ram_hot_cache_mb=210.0,
        ram_hit_rate=1.0,
        app_ram_ceiling_gb=4.0,
        ufs_4k_randread_iops=65_000.0,
        sustained_decode_tok_s=45.0,
    ),
    "d9400-512k-2b": MobileScenario(
        name="主力檔：天璣 9400 (12GB + UFS 4.0) — Qwen3.5-2B (6 Global 層) + 512K Pre-RoPE Flash KV",
        params_b=2.0,
        weight_bits=4.5,
        global_layers=6,
        context_tokens=524_288,
        tokens_per_4k_page=15,
        summary_bytes_per_page=64,
        top_k_pages=32,
        ram_hot_cache_mb=192.0,
        ram_hit_rate=0.65,
        app_ram_ceiling_gb=4.0,
        ufs_4k_randread_iops=65_000.0,
        sustained_decode_tok_s=45.0,
    ),
    "d9400-1m-4b": MobileScenario(
        name="頂配檔：天璣 9400 (16GB + UFS 4.0) — Qwen3.5-4B (6 Global 層) + 1M Pre-RoPE Flash KV",
        params_b=4.0,
        weight_bits=4.5,
        global_layers=6,
        context_tokens=1_048_576,
        tokens_per_4k_page=15,
        summary_bytes_per_page=64,
        top_k_pages=32,
        ram_hot_cache_mb=256.0,
        ram_hit_rate=0.65,
        app_ram_ceiling_gb=5.5,
        ufs_4k_randread_iops=70_000.0,
        sustained_decode_tok_s=28.0,
    ),
    "android-1m-full24-bad": MobileScenario(
        name="反面教材：舊 UFS 3.1 手機 — 傳統 24 層全注意力 3B + 1M Flash KV（無混合架構）",
        params_b=3.0,
        weight_bits=4.5,
        global_layers=24,
        context_tokens=1_048_576,
        tokens_per_4k_page=15,
        summary_bytes_per_page=64,
        top_k_pages=64,
        ram_hot_cache_mb=256.0,
        ram_hit_rate=0.45,
        app_ram_ceiling_gb=3.5,
        ufs_4k_randread_iops=25_000.0,
        sustained_decode_tok_s=25.0,
    ),
}


def evaluate(sc: MobileScenario) -> None:
    print("=" * 74)
    print(f"情境：{sc.name}")
    print("=" * 74)

    pages_per_layer = math.ceil(sc.context_tokens / sc.tokens_per_4k_page)
    total_pages = pages_per_layer * sc.global_layers
    kv_disk_gb = (total_pages * 4096) / (1024**3)
    idx_ram_mb = (total_pages * sc.summary_bytes_per_page) / (1024**2)

    weights_gb = (sc.params_b * 1e9 * (sc.weight_bits / 8.0)) / (1024**3)
    app_ram_gb = weights_gb + (sc.ram_hot_cache_mb + idx_ram_mb) / 1024.0 + sc.runtime_overhead_gb

    # Decode compute window vs Flash 4K random read I/O
    compute_ms = 1000.0 / sc.sustained_decode_tok_s
    raw_pages_per_tok = sc.global_layers * sc.top_k_pages
    miss_pages_per_tok = raw_pages_per_tok * (1.0 - sc.ram_hit_rate)
    io_read_kb = miss_pages_per_tok * 4.0
    io_ms = (miss_pages_per_tok / sc.ufs_4k_randread_iops) * 1000.0 if miss_pages_per_tok > 0 else 0.0

    # With 3–5 layer lookahead prefetch, I/O is overlapped with compute window
    io_hidden = io_ms <= compute_ms * 0.35
    effective_tok_ms = max(compute_ms, io_ms) * (1.05 if miss_pages_per_tok > 0 else 1.0)
    effective_tok_s = 1000.0 / effective_tok_ms

    mem_ok = app_ram_gb <= sc.app_ram_ceiling_gb

    print(f"• 基座 / Global 層數 : {sc.params_b:.1f}B ({sc.weight_bits:.1f}-bit) / {sc.global_layers} 層需 Flash KV")
    print(f"• 目標上下文長度     : {sc.context_tokens:,} tokens ({pages_per_layer:,} 頁/層 × {sc.global_layers} 層)")
    print(f"• Flash .kv4k 佔用   : {kv_disk_gb:.2f} GB（Append-only 寫入，跨會話可復用）")
    print(f"• 常駐 RAM .idx 索引 : {idx_ram_mb:.1f} MB + Hot Cache {sc.ram_hot_cache_mb:.0f} MB")
    print(
        f"• 預估 App 總 RAM    : {app_ram_gb:.2f} GB / 安全上限 {sc.app_ram_ceiling_gb:.2f} GB  --> "
        f"[{'PASS' if mem_ok else 'FAIL (觸發 Jetsam / LMK 殺 App)'}]"
    )
    print(f"• 單 Token 計算窗口  : {compute_ms:.1f} ms ({sc.sustained_decode_tok_s:.1f} tok/s)")
    if miss_pages_per_tok > 0:
        print(
            f"• 單 Token UFS 實讀  : {miss_pages_per_tok:.1f} 頁 ({io_read_kb:.0f} KiB) -> "
            f"{io_ms:.2f} ms (Lookahead 可隱藏: {'是' if io_hidden else '否'})"
        )
    else:
        print("• 單 Token UFS 實讀  : 0 頁（純 RAM，零 Flash I/O）")
    print(f"• 預估實際解碼速度   : {effective_tok_s:.1f} tok/s")

    verdicts = []
    if not mem_ok:
        verdicts.append("App 記憶體超標：會觸發 iOS Jetsam / Android LMK，請縮減模型規模、減少 Global 層或壓低 Hot Cache。")
    if not io_hidden:
        verdicts.append("UFS 讀取延遲過高：單 Token I/O 超過計算窗口 35%，請換用混合注意力基座（3:1/5:1）或降低 Top-K 頁數。")
    if kv_disk_gb > 12.0:
        verdicts.append("單會話硬碟檔過大（> 12 GB）：Chunked Prefill 耗時與儲存負擔過高。")

    print("-" * 74)
    if not verdicts:
        print("總評：[可行] 記憶體、硬碟佔用與 Lookahead I/O 隱藏皆落在手機安全區間。")
    else:
        print("總評：[不建議 / 高風險]")
        for v in verdicts:
            print(f"  - {v}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="minicom-llmlab 手機端 512K–1M Flash KV 第一性原理試算器")
    parser.add_argument("--preset", choices=list(PRESETS.keys()) + ["all"], default="all")
    parser.add_argument("--context", type=int, help="覆寫上下文 Token 數（例如 524288 或 1048576）")
    parser.add_argument("--global-layers", type=int, help="覆寫需要 Flash KV 的 Global 層數")
    parser.add_argument("--top-k", type=int, help="覆寫每層召回的 4KiB 頁數")
    parser.add_argument("--iops", type=float, help="覆寫手機實測 4K 隨機讀 IOPS")
    args = parser.parse_args()

    keys = list(PRESETS.keys()) if args.preset == "all" else [args.preset]
    for k in keys:
        sc = MobileScenario(**PRESETS[k].__dict__)
        if args.context is not None:
            sc.context_tokens = args.context
        if args.global_layers is not None:
            sc.global_layers = args.global_layers
        if args.top_k is not None:
            sc.top_k_pages = args.top_k
        if args.iops is not None:
            sc.ufs_4k_randread_iops = args.iops
        evaluate(sc)


if __name__ == "__main__":
    main()
