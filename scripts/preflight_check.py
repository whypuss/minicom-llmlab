#!/usr/bin/env python3
"""
minicom-llmlab — Step 0 自動硬體與環境體檢腳本 (Preflight Check)

設計目標：讓任何人類或低階 AI 模型執行一條指令，即可得到無歧義的硬體分級（Tier）、
磁碟安全狀態、可用外接磁碟、工具安裝狀態與下一步精確指令。
零第三方依賴（Python 3 標準函式庫即可執行）。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def run_cmd(cmd: List[str]) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=5)
        return out.strip()
    except Exception:
        return ""


def detect_memory_gb() -> float:
    system = platform.system()
    if system == "Darwin":
        raw = run_cmd(["sysctl", "-n", "hw.memsize"])
        if raw.isdigit():
            return round(int(raw) / (1024**3), 1)
    elif system == "Linux":
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024**2), 1)
        except Exception:
            pass
    return 0.0


def detect_nvidia_vram_gb() -> Optional[float]:
    if not shutil.which("nvidia-smi"):
        return None
    raw = run_cmd(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"])
    if not raw:
        return None
    try:
        mb = float(raw.splitlines()[0].strip())
        return round(mb / 1024.0, 1)
    except Exception:
        return None


def detect_apple_chip() -> str:
    if platform.system() != "Darwin":
        return ""
    return run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])


def detect_disk_free_gb(path: str = ".") -> float:
    usage = shutil.disk_usage(path)
    return round(usage.free / (1024**3), 2)


def detect_external_volumes() -> List[Dict[str, Any]]:
    volumes: List[Dict[str, Any]] = []
    if platform.system() == "Darwin":
        vol_root = Path("/Volumes")
        if vol_root.exists():
            for child in sorted(vol_root.iterdir()):
                if not child.is_dir() or child.is_symlink():
                    continue
                if child.name in ("Macintosh HD", "Macintosh HD - Data"):
                    continue
                try:
                    u = shutil.disk_usage(child)
                    total_gb = round(u.total / (1024**3), 1)
                    free_gb = round(u.free / (1024**3), 1)
                    # Filter tiny mounted DMG installers (< 5 GB)
                    if total_gb >= 5.0:
                        volumes.append({"path": str(child), "total_gb": total_gb, "free_gb": free_gb})
                except Exception:
                    continue
    return volumes


def detect_unmounted_external_disks_macos() -> List[str]:
    if platform.system() != "Darwin":
        return []
    raw = run_cmd(["diskutil", "list", "external", "physical"])
    disks = []
    for line in raw.splitlines():
        if line.startswith("/dev/disk"):
            disks.append(line.strip())
    return disks


def check_python_module(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def classify_tier(system: str, arch: str, ram_gb: float, vram_gb: Optional[float]) -> Dict[str, Any]:
    is_apple_silicon = system == "Darwin" and arch == "arm64"

    if is_apple_silicon:
        if ram_gb <= 10.0:
            return {
                "tier": "TIER_0_APPLE_8GB",
                "safe_memory_gb": round(ram_gb * 0.70, 1),
                "recommended_framework": "mlx (native)",
                "track1_max_params": "M1 local MLX streaming MSA2 distill (<=2.5GB RAM) + NDK cross-compile -> Dimensity 9400",
                "track1_config": "tracks/01-mobile-flash-kv/configs/mobile_flagship_512k.yaml",
                "track2_max_params": "0.5B-3B (4-bit QLoRA, best at Qwen3.5-2B / Gemma 4 E2B)",
                "track2_config": "tracks/02-base-model-posttrain/configs/mlx_m1_8gb_qlora.yaml",
                "allow_nvme_engram": False,
            }
        if ram_gb <= 52.0:
            return {
                "tier": "TIER_1B_APPLE_16_48GB",
                "safe_memory_gb": round(ram_gb * 0.75, 1),
                "recommended_framework": "mlx (native)",
                "track1_max_params": "C++ FlashKVPager bench + small MSA2 Lookahead distill prototype",
                "track1_config": "tracks/01-mobile-flash-kv/configs/mobile_flagship_512k.yaml",
                "track2_max_params": "3B-14B (4-bit QLoRA / GRPO / QAT)",
                "track2_config": "tracks/02-base-model-posttrain/configs/mlx_m1_8gb_qlora.yaml (raise seq/batch)",
                "allow_nvme_engram": False,
            }
        return {
            "tier": "TIER_2_APPLE_64GB_PLUS",
            "safe_memory_gb": round(ram_gb * 0.75, 1),
            "recommended_framework": "mlx (native)",
            "track1_max_params": "2B-4B frozen backbone + plug-in MSA2 Lookahead distill (512K-1M spec)",
            "track1_config": "tracks/01-mobile-flash-kv/configs/mobile_ultra_1m.yaml",
            "track2_max_params": "14B-32B+ (QLoRA / QAT / GRPO / TB5 JACCL)",
            "track2_config": "tracks/02-base-model-posttrain/configs/mlx_m1_8gb_qlora.yaml (scale up)",
            "allow_nvme_engram": False,
        }

    if system == "Linux" and vram_gb is not None:
        if vram_gb < 10.0:
            return {
                "tier": "TIER_0_LINUX_LOW_VRAM",
                "safe_memory_gb": round(vram_gb * 0.85, 1),
                "recommended_framework": "pytorch_cuda + unsloth/trl (4-bit QLoRA)",
                "track1_max_params": "MSA2 Lookahead plug-in distill toy (freeze 2B backbone, short context)",
                "track1_config": "tracks/01-mobile-flash-kv/configs/mobile_flagship_512k.yaml",
                "track2_max_params": "1.5B-3B (4-bit QLoRA; 7B requires tight seq_len <= 512)",
                "track2_config": "Use Unsloth / Hugging Face TRL 4-bit QLoRA (batch_size=1, grad_checkpoint=True)",
                "allow_nvme_engram": False,
            }
        if vram_gb <= 16.0:
            return {
                "tier": "TIER_1A_LINUX_12GB_GPU",
                "safe_memory_gb": round(vram_gb * 0.90, 1),
                "recommended_framework": "pytorch_cuda + unsloth/trl (Track 2) or io_uring (Track 1)",
                "track1_max_params": "2B frozen backbone + plug-in MSA2 Lookahead distill (up to 32K ctx)",
                "track1_config": "tracks/01-mobile-flash-kv/configs/mobile_flagship_512k.yaml",
                "track2_max_params": "7B-8B (4-bit QLoRA)",
                "track2_config": "Use Unsloth / Hugging Face TRL 4-bit QLoRA",
                "allow_nvme_engram": ram_gb >= 48.0,
            }
        return {
            "tier": "TIER_2_LINUX_24GB_PLUS_GPU",
            "safe_memory_gb": round(vram_gb * 0.90, 1),
            "recommended_framework": "pytorch_cuda + trl/vllm",
            "track1_max_params": "2B-4B frozen backbone + 32K-128K MSA2 Lookahead self-distillation",
            "track1_config": "tracks/01-mobile-flash-kv/configs/mobile_ultra_1m.yaml",
            "track2_max_params": "14B-32B+ (QLoRA / Full SFT / GRPO)",
            "track2_config": "Use Unsloth / Hugging Face TRL",
            "allow_nvme_engram": ram_gb >= 64.0,
        }

    return {
        "tier": "CPU_ONLY_UNSUPPORTED_FOR_TRAINING",
        "safe_memory_gb": round(ram_gb * 0.60, 1),
        "recommended_framework": "Rent cloud GPU or use inference-only",
        "track1_max_params": "<= 15M toy only",
        "track1_config": "N/A",
        "track2_max_params": "Not recommended on CPU-only",
        "track2_config": "N/A",
        "allow_nvme_engram": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="minicom-llmlab Step 0 硬體與環境自動體檢")
    parser.add_argument("--json", action="store_true", help="輸出機器可讀 JSON 格式")
    args = parser.parse_args()

    system = platform.system()
    arch = platform.machine()
    ram_gb = detect_memory_gb()
    vram_gb = detect_nvidia_vram_gb()
    free_disk_gb = detect_disk_free_gb(".")
    hf_home = os.environ.get("HF_HOME", "")
    hf_disk_free_gb = detect_disk_free_gb(hf_home) if hf_home and os.path.exists(hf_home) else free_disk_gb
    ext_vols = detect_external_volumes()
    unmounted_ext = detect_unmounted_external_disks_macos()

    tier_info = classify_tier(system, arch, ram_gb, vram_gb)

    tools = {
        "python3": sys.version.split()[0],
        "uv": bool(shutil.which("uv")),
        "git": bool(shutil.which("git")),
        "fio": bool(shutil.which("fio")),
        "mlx_installed": check_python_module("mlx"),
        "mlx_lm_installed": check_python_module("mlx_lm"),
        "torch_installed": check_python_module("torch"),
        "datasets_installed": check_python_module("datasets"),
    }

    # Dual disk gate:
    # 1) Cache disk (HF_HOME or default) must have >= 15 GB for weights/datasets
    # 2) Working directory disk (internal SSD) must have >= 5 GB for .venv, ./data, ./adapters
    block_reasons: List[str] = []
    fix_commands: List[str] = []

    if hf_disk_free_gb < 15.0:
        block_reasons.append(
            f"目前快取磁碟剩餘空間僅 {hf_disk_free_gb:.2f} GB（安全門檻 >= 15 GB），下載模型會爆盤。"
        )
        if ext_vols:
            best_vol = max(ext_vols, key=lambda v: v["free_gb"])
            fix_commands.append(
                f"source tracks/02-base-model-posttrain/scripts/setup_external_cache.sh \"{best_vol['path']}\""
            )
        elif unmounted_ext:
            fix_commands.append(
                f"偵測到未掛載外接碟 ({', '.join(unmounted_ext)})，請先在磁碟工具程式或執行 `diskutil mountDisk <disk>` 掛載後，再執行 setup_external_cache.sh"
            )
        else:
            fix_commands.append("請先清理至少 15–20 GB 內建空間，或接上外接 SSD 並執行 setup_external_cache.sh")

    if free_disk_gb < 5.0:
        block_reasons.append(
            f"目前工作目錄所在磁碟剩餘空間僅 {free_disk_gb:.2f} GB（安全門檻 >= 5 GB），建立 .venv / ./data / ./adapters 仍有爆盤風險。"
        )
        fix_commands.append(
            "請清理至少 5 GB 本機空間，或將專案目錄與 --adapter-path / --output 移至外接碟（$MINICOM_OUTPUT_DIR）。"
        )

    disk_status = "PASS" if not block_reasons else "BLOCKED"

    result = {
        "system": system,
        "arch": arch,
        "chip": detect_apple_chip(),
        "ram_gb": ram_gb,
        "nvidia_vram_gb": vram_gb,
        "internal_disk_free_gb": free_disk_gb,
        "active_cache_dir": hf_home or "(default ~/.cache)",
        "active_cache_free_gb": hf_disk_free_gb,
        "mounted_external_volumes": ext_vols,
        "unmounted_external_disks": unmounted_ext,
        "tools": tools,
        "classification": tier_info,
        "disk_status": disk_status,
        "block_reasons": block_reasons,
        "fix_commands": fix_commands,
        "next_runbooks": {
            "mobile_flash_kv_track1": "tracks/01-mobile-flash-kv/RUNBOOK.md",
            "usable_model_track2": "tracks/02-base-model-posttrain/RUNBOOK.md",
        },
    }

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        sys.exit(0 if disk_status == "PASS" else 2)

    print("=" * 72)
    print("minicom-llmlab — Step 0 硬體與環境體檢報告")
    print("=" * 72)
    print(f"作業系統 / 架構  : {system} ({arch}) {result['chip']}")
    print(f"系統記憶體 (RAM) : {ram_gb} GB" + (f" | NVIDIA VRAM: {vram_gb} GB" if vram_gb else ""))
    print(f"內建剩餘磁碟空間 : {free_disk_gb} GB")
    print(f"目前快取路徑空間 : {result['active_cache_dir']} ({hf_disk_free_gb} GB 可用)")
    print(f"自動判讀硬體檔位 : {tier_info['tier']}")
    print(f"安全活躍記憶體上限: {tier_info['safe_memory_gb']} GB")
    print(f"強制推薦框架     : {tier_info['recommended_framework']}")
    print("-" * 72)
    print(f"方向一 (手機FlashKV): {tier_info['track1_max_params']}")
    print(f"  -> 建議規格藍圖: {tier_info['track1_config']}")
    print(f"方向二 (基座後訓練): {tier_info['track2_max_params']}")
    print(f"  -> 建議設定檔  : {tier_info['track2_config']}")
    print("-" * 72)
    print(
        "已安裝工具狀態   : "
        + ", ".join(f"{k}={'YES' if v else 'NO'}" for k, v in tools.items() if k != "python3")
        + f" (python={tools['python3']})"
    )
    print(f"磁碟安全閘門     : [{disk_status}]")
    if block_reasons:
        for r in block_reasons:
            print(f"  [!] 阻塞原因   : {r}")
        for c in fix_commands:
            print(f"  [>] 修復指令   : {c}")
    else:
        print("  [OK] 空間充足，可直接進入 Runbook！")
    print("-" * 72)
    print("下一步閱讀並逐條執行（二選一）：")
    print("  • 攻克「手機 512K–1M 硬碟 KV」 -> tracks/01-mobile-flash-kv/RUNBOOK.md")
    print("  • 練出「手機可用 2B–4B 小模型」 -> tracks/02-base-model-posttrain/RUNBOOK.md")
    print("=" * 72)

    sys.exit(0 if disk_status == "PASS" else 2)


if __name__ == "__main__":
    main()
