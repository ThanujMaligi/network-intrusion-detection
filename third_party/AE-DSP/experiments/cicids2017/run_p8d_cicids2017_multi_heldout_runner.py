#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_p8d_cicids2017_multi_heldout_runner.py

P8-D: CICIDS2017 multi-heldout unattended runner.

Purpose
-------
Run several CICIDS2017 held-out attack categories automatically by calling the
existing full AE-DSP engine:

    run_p8a_cicids2017_heldout_validation.py

This is NOT a replacement for P8-A. It is a safe wrapper for long unattended
runs. It uses the P8-B-style balanced configuration that fixed PortScan and is
more suitable for CICIDS2017 than the original P8-A configuration.

Recommended next held-outs
--------------------------
FTP_Patator, SSH_Patator, Bot, DoS_GoldenEye, DoS_slowloris, DoS_Slowhttptest

Why this config?
----------------
- Original P8-A config was too narrow for CICIDS2017 scanning/low-volume classes.
- P8-B config fixed PortScan by using larger top-k, hybrid DSP, and relaxed FPR.
- P8-C is DoS_Hulk-specific, too expensive, and did not improve DoS_Hulk, so it
  should NOT be used as the default for new classes.

This script:
  1. Runs one held-out class at a time.
  2. Writes each class into a separate subdirectory.
  3. Logs stdout/stderr into p8d_logs/.
  4. Skips finished classes by default.
  5. Merges all finished results into P8-D summary CSV files.

Example
-------
cd /root/CICIDS2017_EXP
conda activate xids

python -u run_p8d_cicids2017_multi_heldout_runner.py \
  --p8a_script /root/CICIDS2017_EXP/run_p8a_cicids2017_heldout_validation.py \
  --raw_dir /root/CICIDS2017_EXP/data/raw \
  --output_dir /root/CICIDS2017_EXP/results/p8d_cicids2017_more_classes \
  --heldout_attacks FTP_Patator SSH_Patator Bot DoS_GoldenEye DoS_slowloris DoS_Slowhttptest \
  --epochs 60 \
  --seeds 42 \
  --max_train 120000 \
  --max_val 40000 \
  --max_test 80000 \
  --shap_batch_size 5000

A faster version for first verification:
python -u run_p8d_cicids2017_multi_heldout_runner.py \
  --p8a_script /root/CICIDS2017_EXP/run_p8a_cicids2017_heldout_validation.py \
  --raw_dir /root/CICIDS2017_EXP/data/raw \
  --output_dir /root/CICIDS2017_EXP/results/p8d_cicids2017_more_classes_fast \
  --heldout_attacks FTP_Patator SSH_Patator Bot \
  --epochs 40 \
  --max_train 80000 \
  --max_val 30000 \
  --max_test 60000 \
  --topks 60 80 \
  --proto_ks 8 12 \
  --alphas 0.8 1.0 \
  --gammas 1.2 1.5 \
  --threshold_fprs 0.06 0.08 0.10 \
  --scale_modes std robust_iqr \
  --dsp_score_modes proto hybrid
"""

import os
import sys
import json
import time
import shutil
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

import pandas as pd


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def safe_name(x: str) -> str:
    import re
    x = str(x).strip()
    x = re.sub(r"[^A-Za-z0-9_\-]+", "_", x)
    return x or "unknown"


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def build_p8a_command(args, heldout: str, class_out_dir: str) -> List[str]:
    cmd = [
        sys.executable, "-u", args.p8a_script,
        "--raw_dir", args.raw_dir,
        "--output_dir", class_out_dir,
        "--heldout_attacks", heldout,
        "--epochs", str(args.epochs),
        "--max_train", str(args.max_train),
        "--max_val", str(args.max_val),
        "--max_test", str(args.max_test),
        "--shap_batch_size", str(args.shap_batch_size),
        "--topks", *[str(x) for x in args.topks],
        "--proto_ks", *[str(x) for x in args.proto_ks],
        "--alphas", *[str(x) for x in args.alphas],
        "--gammas", *[str(x) for x in args.gammas],
        "--threshold_fprs", *[str(x) for x in args.threshold_fprs],
        "--std_floors", *[str(x) for x in args.std_floors],
        "--delta_clips", *[str(x) for x in args.delta_clips],
        "--scale_modes", *args.scale_modes,
        "--suppress_modes", *args.suppress_modes,
        "--dsp_score_modes", *args.dsp_score_modes,
        "--seeds", *[str(x) for x in args.seeds],
    ]

    if args.fast:
        cmd.append("--fast")
    if args.keep_ports:
        cmd.append("--keep_ports")
    if args.device:
        cmd += ["--device", args.device]

    return cmd


def is_class_finished(class_out_dir: str) -> bool:
    required = [
        "p8a_all_summary_results.csv",
        "p8a_best_per_heldout_by_constraint.csv",
        "p8a_heldout_overview.csv",
    ]
    for f in required:
        path = os.path.join(class_out_dir, f)
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return False

    try:
        df = pd.read_csv(os.path.join(class_out_dir, "p8a_all_summary_results.csv"))
        return len(df) > 0
    except Exception:
        return False


def run_one_class(args, heldout: str) -> Dict[str, Any]:
    class_name = safe_name(heldout)
    class_out_dir = os.path.join(args.output_dir, class_name)
    log_dir = os.path.join(args.output_dir, "p8d_logs")
    ensure_dir(class_out_dir)
    ensure_dir(log_dir)

    status = {
        "heldout_eval": heldout,
        "class_out_dir": class_out_dir,
        "start_time": now_str(),
        "end_time": "",
        "elapsed_sec": None,
        "return_code": None,
        "status": "unknown",
        "log_file": "",
    }

    if is_class_finished(class_out_dir) and not args.force:
        status["status"] = "skipped_finished"
        status["end_time"] = now_str()
        status["elapsed_sec"] = 0.0
        print(f"[{now_str()}] SKIP finished: {heldout} -> {class_out_dir}", flush=True)
        return status

    cmd = build_p8a_command(args, heldout, class_out_dir)
    log_file = os.path.join(log_dir, f"{class_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    status["log_file"] = log_file

    print("\n" + "=" * 120, flush=True)
    print(f"[{now_str()}] START heldout={heldout}", flush=True)
    print("Output:", class_out_dir, flush=True)
    print("Log:", log_file, flush=True)
    print("Command:", " ".join(cmd), flush=True)
    print("=" * 120, flush=True)

    t0 = time.time()
    with open(log_file, "w", encoding="utf-8") as lf:
        lf.write("=" * 120 + "\n")
        lf.write(f"START {now_str()} heldout={heldout}\n")
        lf.write("Command:\n" + " ".join(cmd) + "\n")
        lf.write("=" * 120 + "\n")
        lf.flush()

        proc = subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            cwd=args.work_dir,
            text=True,
            bufsize=1,
        )
        ret = proc.wait()

        lf.write("\n" + "=" * 120 + "\n")
        lf.write(f"END {now_str()} heldout={heldout} return_code={ret}\n")
        lf.write("=" * 120 + "\n")

    elapsed = time.time() - t0
    status["end_time"] = now_str()
    status["elapsed_sec"] = elapsed
    status["return_code"] = ret

    if ret == 0 and is_class_finished(class_out_dir):
        status["status"] = "finished"
        print(f"[{now_str()}] FINISHED heldout={heldout} elapsed={elapsed/3600:.2f}h", flush=True)
    elif ret == 0:
        status["status"] = "returned_no_complete_outputs"
        print(f"[{now_str()}] WARNING heldout={heldout} returned 0 but outputs incomplete", flush=True)
    else:
        status["status"] = "failed"
        print(f"[{now_str()}] FAILED heldout={heldout} return_code={ret}", flush=True)

    return status


def read_if_exists(path: str) -> pd.DataFrame:
    if os.path.exists(path) and os.path.getsize(path) > 0:
        try:
            return pd.read_csv(path)
        except Exception as e:
            print(f"[WARN] failed to read {path}: {e}", flush=True)
    return pd.DataFrame()


def merge_outputs(args) -> None:
    print("\n" + "=" * 120, flush=True)
    print(f"[{now_str()}] MERGE finished class outputs", flush=True)
    print("=" * 120, flush=True)

    summary_parts = []
    best_parts = []
    overview_parts = []
    per_attack_parts = []

    for heldout in args.heldout_attacks:
        class_name = safe_name(heldout)
        class_out_dir = os.path.join(args.output_dir, class_name)

        summary = read_if_exists(os.path.join(class_out_dir, "p8a_all_summary_results.csv"))
        best = read_if_exists(os.path.join(class_out_dir, "p8a_best_per_heldout_by_constraint.csv"))
        overview = read_if_exists(os.path.join(class_out_dir, "p8a_heldout_overview.csv"))
        per_attack = read_if_exists(os.path.join(class_out_dir, "p8a_all_per_attack_recall.csv"))

        if not summary.empty:
            summary["p8d_source_dir"] = class_out_dir
            summary_parts.append(summary)
        if not best.empty:
            best["p8d_source_dir"] = class_out_dir
            best_parts.append(best)
        if not overview.empty:
            overview["p8d_source_dir"] = class_out_dir
            overview_parts.append(overview)
        if not per_attack.empty:
            per_attack["p8d_source_dir"] = class_out_dir
            per_attack_parts.append(per_attack)

    all_summary = pd.concat(summary_parts, ignore_index=True) if summary_parts else pd.DataFrame()
    all_best = pd.concat(best_parts, ignore_index=True) if best_parts else pd.DataFrame()
    all_overview = pd.concat(overview_parts, ignore_index=True) if overview_parts else pd.DataFrame()
    all_per_attack = pd.concat(per_attack_parts, ignore_index=True) if per_attack_parts else pd.DataFrame()

    all_summary_path = os.path.join(args.output_dir, "p8d_all_summary_results.csv")
    all_rank_new_path = os.path.join(args.output_dir, "p8d_all_rank_by_new_recall.csv")
    all_rank_f1_path = os.path.join(args.output_dir, "p8d_all_rank_by_f1.csv")
    all_best_path = os.path.join(args.output_dir, "p8d_best_per_heldout_by_constraint.csv")
    all_overview_path = os.path.join(args.output_dir, "p8d_heldout_overview.csv")
    all_per_attack_path = os.path.join(args.output_dir, "p8d_all_per_attack_recall.csv")

    all_summary.to_csv(all_summary_path, index=False, encoding="utf-8-sig")
    all_best.to_csv(all_best_path, index=False, encoding="utf-8-sig")
    all_overview.to_csv(all_overview_path, index=False, encoding="utf-8-sig")
    all_per_attack.to_csv(all_per_attack_path, index=False, encoding="utf-8-sig")

    if not all_summary.empty:
        all_summary.sort_values(
            ["heldout_eval", "new_attack_recall", "f1", "fpr"],
            ascending=[True, False, False, True],
        ).to_csv(all_rank_new_path, index=False, encoding="utf-8-sig")

        all_summary.sort_values(
            ["heldout_eval", "f1", "new_attack_recall", "fpr"],
            ascending=[True, False, False, True],
        ).to_csv(all_rank_f1_path, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame().to_csv(all_rank_new_path, index=False, encoding="utf-8-sig")
        pd.DataFrame().to_csv(all_rank_f1_path, index=False, encoding="utf-8-sig")

    print("Merged outputs saved:", flush=True)
    for p in [
        all_summary_path,
        all_rank_new_path,
        all_rank_f1_path,
        all_best_path,
        all_overview_path,
        all_per_attack_path,
    ]:
        print("  ", p, flush=True)

    if not all_summary.empty:
        print("\nQuick overview by heldout:", flush=True)
        quick = []
        for heldout, df_h in all_summary.groupby("heldout_eval"):
            fpr13 = df_h[df_h["fpr"] <= 0.13]
            fpr15 = df_h[df_h["fpr"] <= 0.15]
            best_f1 = df_h.sort_values(["f1", "new_attack_recall", "fpr"], ascending=[False, False, True]).head(1)
            best_new13 = fpr13.sort_values(["new_attack_recall", "f1", "fpr"], ascending=[False, False, True]).head(1)
            best_new15 = fpr15.sort_values(["new_attack_recall", "f1", "fpr"], ascending=[False, False, True]).head(1)

            row = {"heldout_eval": heldout, "num_configs": len(df_h)}
            for name, one in [("best_f1", best_f1), ("best_new_fpr13", best_new13), ("best_new_fpr15", best_new15)]:
                if len(one):
                    r = one.iloc[0]
                    row[f"{name}_f1"] = r["f1"]
                    row[f"{name}_new"] = r["new_attack_recall"]
                    row[f"{name}_fpr"] = r["fpr"]
                    row[f"{name}_config"] = r["config_id"] if "config_id" in r else ""
                else:
                    row[f"{name}_f1"] = None
                    row[f"{name}_new"] = None
                    row[f"{name}_fpr"] = None
                    row[f"{name}_config"] = ""
            quick.append(row)
        quick_df = pd.DataFrame(quick)
        quick_path = os.path.join(args.output_dir, "p8d_quick_best_overview.csv")
        quick_df.to_csv(quick_path, index=False, encoding="utf-8-sig")
        print(quick_df.to_string(index=False), flush=True)
        print("  ", quick_path, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="P8-D CICIDS2017 multi-heldout unattended runner")

    p.add_argument("--p8a_script", type=str, default="/root/CICIDS2017_EXP/run_p8a_cicids2017_heldout_validation.py")
    p.add_argument("--work_dir", type=str, default="/root/CICIDS2017_EXP")
    p.add_argument("--raw_dir", type=str, default="/root/CICIDS2017_EXP/data/raw")
    p.add_argument("--output_dir", type=str, default="/root/CICIDS2017_EXP/results/p8d_cicids2017_more_classes")
    p.add_argument(
        "--heldout_attacks",
        type=str,
        nargs="+",
        default=["FTP_Patator", "SSH_Patator", "Bot", "DoS_GoldenEye", "DoS_slowloris", "DoS_Slowhttptest"],
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42])

    # P8-B-style balanced config.
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--max_train", type=int, default=120000)
    p.add_argument("--max_val", type=int, default=40000)
    p.add_argument("--max_test", type=int, default=80000)
    p.add_argument("--shap_batch_size", type=int, default=5000)

    p.add_argument("--topks", type=int, nargs="+", default=[60, 80, 100])
    p.add_argument("--proto_ks", type=int, nargs="+", default=[8, 12])
    p.add_argument("--alphas", type=float, nargs="+", default=[0.8, 1.0])
    p.add_argument("--gammas", type=float, nargs="+", default=[1.0, 1.2, 1.5])
    p.add_argument("--threshold_fprs", type=float, nargs="+", default=[0.06, 0.08, 0.10, 0.12])
    p.add_argument("--std_floors", type=float, nargs="+", default=[0.0001, 0.001])
    p.add_argument("--delta_clips", type=float, nargs="+", default=[8, 10])
    p.add_argument("--scale_modes", type=str, nargs="+", default=["std", "robust_iqr"], choices=["std", "robust_iqr", "mad"])
    p.add_argument("--suppress_modes", type=str, nargs="+", default=["none"])
    p.add_argument("--dsp_score_modes", type=str, nargs="+", default=["proto", "hybrid"], choices=["proto", "normal", "hybrid"])

    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--fast", action="store_true")
    p.add_argument("--keep_ports", action="store_true")
    p.add_argument("--force", action="store_true", help="rerun even if class output already exists")
    p.add_argument("--no_merge", action="store_true")

    return p.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    ensure_dir(os.path.join(args.output_dir, "p8d_logs"))

    if not os.path.exists(args.p8a_script):
        raise FileNotFoundError(f"Cannot find P8-A script: {args.p8a_script}")
    if not os.path.exists(args.raw_dir):
        raise FileNotFoundError(f"Cannot find raw_dir: {args.raw_dir}")

    config_path = os.path.join(args.output_dir, "p8d_runner_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    print("=" * 120, flush=True)
    print("P8-D CICIDS2017 multi-heldout unattended runner", flush=True)
    print("=" * 120, flush=True)
    print("Start:", now_str(), flush=True)
    print("P8-A engine:", args.p8a_script, flush=True)
    print("Raw dir:", args.raw_dir, flush=True)
    print("Output dir:", args.output_dir, flush=True)
    print("Heldouts:", args.heldout_attacks, flush=True)
    print("Config saved:", config_path, flush=True)

    statuses = []
    for heldout in args.heldout_attacks:
        status = run_one_class(args, heldout)
        statuses.append(status)

        status_df = pd.DataFrame(statuses)
        status_df.to_csv(os.path.join(args.output_dir, "p8d_run_status.csv"), index=False, encoding="utf-8-sig")

        # Merge after each class so already-completed classes are visible even if later one fails.
        if not args.no_merge:
            merge_outputs(args)

    status_df = pd.DataFrame(statuses)
    status_path = os.path.join(args.output_dir, "p8d_run_status.csv")
    status_df.to_csv(status_path, index=False, encoding="utf-8-sig")

    if not args.no_merge:
        merge_outputs(args)

    print("\n" + "=" * 120, flush=True)
    print("P8-D runner completed.", flush=True)
    print("Status file:", status_path, flush=True)
    print(status_df.to_string(index=False), flush=True)
    print("=" * 120, flush=True)


if __name__ == "__main__":
    main()
