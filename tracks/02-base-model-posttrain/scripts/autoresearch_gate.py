#!/usr/bin/env python3
"""
autoresearch_gate.py — 雙軌防遺忘自動 Keep / Revert 實驗閘門（零外部依賴）

靈感來自 Karpathy autoresearch 與 minicom-llmlab 真機踩坑實測：
  1. 開訓前強制跑 Baseline（Before）雙軌評測：
       - task_score   : 目標任務分數（0~100）
       - anchor_score : 通用對話／基礎推理防遺忘錨點分數（0~100）
  2. 若原版 task_score 已達 --already-optimal（預設 99.0），直接跳過無效訓練並輸出 SKIP。
  3. 否則在 --timeout-sec 固定時間預算內執行 --train-cmd（預設 600 秒 = 10 分鐘）。
  4. 訓練後重跑 --eval-cmd 取得 After 分數：
       - 只有「task 提升 >= --min-gain」且「anchor 掉分 <= --max-anchor-drop」才裁決 KEEP；
       - 否則自動執行 REVERT（刪除 --adapter-dir 或執行 --revert-cmd），徹底防止把小模型智商訓壞！

評測腳本約定：stdout 最後一行（或任一行以 RESULT_JSON: 開頭）輸出 JSON：
  {"task_score": 85.0, "anchor_score": 96.0}
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def parse_eval_json(stdout: str) -> dict:
    lines = [l.strip() for l in stdout.splitlines() if l.strip()]
    for line in reversed(lines):
        cand = line[len("RESULT_JSON:"):].strip() if line.startswith("RESULT_JSON:") else line
        if cand.startswith("{") and cand.endswith("}"):
            try:
                data = json.loads(cand)
                if "task_score" in data:
                    data.setdefault("anchor_score", 100.0)
                    return data
            except json.JSONDecodeError:
                continue
    raise ValueError(f"無法從評測輸出解析含 task_score 的 JSON：\n{stdout[-600:]}")


def run_eval(cmd: str) -> dict:
    t0 = time.time()
    proc = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"評測指令失敗 (rc={proc.returncode}):\n{proc.stderr[-600:]}")
    res = parse_eval_json(proc.stdout)
    res["eval_seconds"] = round(time.time() - t0, 2)
    return res


def decide_gate(
    before: dict,
    after: dict,
    min_gain: float,
    max_anchor_drop: float,
) -> tuple[str, str]:
    task_delta = float(after["task_score"]) - float(before["task_score"])
    anchor_drop = float(before["anchor_score"]) - float(after["anchor_score"])
    if anchor_drop > max_anchor_drop:
        return (
            "REVERT",
            f"偵測到災難性遺忘：anchor_score 下降 {anchor_drop:.2f} 分（超過容忍上限 {max_anchor_drop:.2f}）",
        )
    if task_delta < min_gain:
        return (
            "REVERT",
            f"目標任務提升不足：task_delta={task_delta:+.2f}（低於門檻 +{min_gain:.2f}）",
        )
    return (
        "KEEP",
        f"雙軌通過：task_delta={task_delta:+.2f}，anchor_drop={anchor_drop:.2f}",
    )


def run_self_test() -> int:
    cases = [
        ("已達滿分跳過", {"task_score": 100.0, "anchor_score": 98.0}, None, "SKIP_ALREADY_OPTIMAL"),
        ("正常提分且無遺忘", {"task_score": 72.0, "anchor_score": 95.0}, {"task_score": 88.0, "anchor_score": 94.0}, "KEEP"),
        ("提升不足自動回退", {"task_score": 90.0, "anchor_score": 95.0}, {"task_score": 90.5, "anchor_score": 95.0}, "REVERT"),
        ("高分但遺忘崩潰(如Gemma270M)", {"task_score": 60.0, "anchor_score": 95.0}, {"task_score": 98.0, "anchor_score": 40.0}, "REVERT"),
    ]
    for name, before, after, expect in cases:
        if after is None:
            decision = "SKIP_ALREADY_OPTIMAL" if before["task_score"] >= 99.0 else "TRAIN"
            reason = "原版基座已達滿分門檻"
        else:
            decision, reason = decide_gate(before, after, min_gain=2.0, max_anchor_drop=2.0)
        assert decision == expect, f"測試失敗 [{name}]: 預期 {expect}，實得 {decision}"
        print(f"[PASS] {name}: {decision} — {reason}")
    print("\n[OK] autoresearch_gate.py 全部 4 項閘門邏輯自測通過！")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="雙軌防遺忘自動 Keep / Revert 實驗閘門")
    ap.add_argument("--self-test", action="store_true", help="執行內建閘門邏輯自測（零下載）")
    ap.add_argument("--eval-cmd", help="評測指令（輸出 JSON 含 task_score 與 anchor_score）")
    ap.add_argument("--train-cmd", help="訓練指令")
    ap.add_argument("--adapter-dir", help="訓練輸出的 Adapter 目錄（REVERT 時自動刪除）")
    ap.add_argument("--revert-cmd", help="自訂 REVERT 指令（優先於刪除 adapter-dir）")
    ap.add_argument("--timeout-sec", type=int, default=600, help="單輪訓練時間上限秒數（預設 600s）")
    ap.add_argument("--already-optimal", type=float, default=99.0, help="Baseline 達此分數即跳過訓練")
    ap.add_argument("--min-gain", type=float, default=2.0, help="KEEP 所需的最小 task_score 提升")
    ap.add_argument("--max-anchor-drop", type=float, default=2.0, help="允許的最大通用能力(anchor)掉分")
    ap.add_argument("--report", default="autoresearch_gate_report.json", help="輸出 JSON 裁決報告路徑")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.eval_cmd or not args.train_cmd:
        ap.error("正式執行必須同時指定 --eval-cmd 與 --train-cmd（或使用 --self-test）")

    print("[1/3] 執行 Baseline (Before) 雙軌盲測…")
    before = run_eval(args.eval_cmd)
    print(f"      Before: task={before['task_score']:.2f}, anchor={before['anchor_score']:.2f}")

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "before": before,
        "after": None,
        "train_seconds": 0.0,
        "timed_out": False,
        "decision": "",
        "reason": "",
    }

    if float(before["task_score"]) >= args.already_optimal:
        report["decision"] = "SKIP_ALREADY_OPTIMAL"
        report["reason"] = f"Baseline 已達 {before['task_score']:.2f} >= {args.already_optimal:.2f}，無須微調，保留原基座。"
        Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[SKIP] {report['reason']}")
        return 0

    print(f"[2/3] 啟動限時訓練（上限 {args.timeout_sec}s）…")
    t0 = time.time()
    try:
        proc = subprocess.run(args.train_cmd, shell=True, timeout=args.timeout_sec)
        if proc.returncode != 0:
            print(f"[WARN] 訓練指令以非零碼結束 (rc={proc.returncode})，仍進入 After 驗證與回退判定。")
    except subprocess.TimeoutExpired:
        report["timed_out"] = True
        print(f"[INFO] 達到 {args.timeout_sec}s 時間預算，停止訓練並以現有檢查點評測。")
    report["train_seconds"] = round(time.time() - t0, 2)

    print("[3/3] 執行訓練後 (After) 雙軌盲測…")
    after = run_eval(args.eval_cmd)
    report["after"] = after
    print(f"      After : task={after['task_score']:.2f}, anchor={after['anchor_score']:.2f}")

    decision, reason = decide_gate(before, after, args.min_gain, args.max_anchor_drop)
    report["decision"] = decision
    report["reason"] = reason

    if decision == "REVERT":
        if args.revert_cmd:
            subprocess.run(args.revert_cmd, shell=True)
        elif args.adapter_dir and os.path.exists(args.adapter_dir):
            shutil.rmtree(args.adapter_dir)
            print(f"[REVERT] 已刪除未達標 Adapter：{args.adapter_dir}")

    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[{decision}] {reason}（報告已寫入 {args.report}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
