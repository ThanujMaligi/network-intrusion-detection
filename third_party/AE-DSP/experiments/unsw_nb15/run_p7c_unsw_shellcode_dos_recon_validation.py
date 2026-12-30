"""
run_p7c_unsw_three_more_heldout_validation.py

P7-C: UNSW-NB15 additional three held-out category validation

Purpose:
    Validate whether the AE-DSP framework is effective across multiple held-out
    zero-day attack categories on UNSW-NB15. This script orchestrates P7-A3
    adaptation runs for three held-out categories by default:
        Shellcode, DoS, Reconnaissance

    It does NOT redefine a new method. It reuses the P7-A3 UNSW-adaptive search
    script and runs it once per held-out category, using separate output folders.
    Then it merges the results into cross-heldout summary CSV files.

Prerequisite:
    Put run_p7a3_unsw_topk_dspk_fusion_adaptation.py in the same project root.

Recommended smoke test:
    python -u run_p7c_unsw_three_more_heldout_validation.py ^
      --train_path data/raw/UNSW_NB15_training-set.csv ^
      --test_path data/raw/UNSW_NB15_testing-set.csv ^
      --epochs 3 --fast --max_train 10000 --max_val 3000 --max_test 5000 ^
      --shap_batch_size 2000 ^
      --topks 30 40 --proto_ks 8 12 --alphas 0.8 1.0 --gammas 1.2 1.8 ^
      --threshold_fprs 0.04 0.045

Recommended 8GB lightweight run:
    python -u run_p7c_unsw_three_more_heldout_validation.py ^
      --train_path data/raw/UNSW_NB15_training-set.csv ^
      --test_path data/raw/UNSW_NB15_testing-set.csv ^
      --epochs 60 --seeds 42 --max_train 40000 --max_val 10000 --max_test 20000 ^
      --shap_batch_size 2000 ^
      --topks 40 50 60 --proto_ks 8 12 16 ^
      --alphas 0.8 1.0 --gammas 1.2 1.5 1.8 ^
      --std_floors 0.0001 0.001 --delta_clips 8 10 --suppress_modes none

If your PC can handle it, use the fuller P7-A3 search range:
    python -u run_p7c_unsw_three_more_heldout_validation.py ^
      --train_path data/raw/UNSW_NB15_training-set.csv ^
      --test_path data/raw/UNSW_NB15_testing-set.csv ^
      --epochs 80 --seeds 42 --max_train 60000 --max_val 15000 --max_test 30000 ^
      --shap_batch_size 3000

Outputs:
    results/p7c_unsw_shellcode_dos_recon_validation/
      Shellcode/...
      Backdoor/...
      Analysis/...
      p7c_all_summary_results.csv
      p7c_all_rank_by_new_recall.csv
      p7c_all_rank_by_f1.csv
      p7c_all_best_by_constraints.csv
      p7c_best_per_heldout_by_constraint.csv
      p7c_heldout_overview.csv
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def safe_name(x: str) -> str:
    x = str(x).strip()
    x = re.sub(r"[^A-Za-z0-9_\-]+", "_", x)
    return x or "unknown"


def list_to_args(flag: str, vals: Optional[List]) -> List[str]:
    if vals is None or len(vals) == 0:
        return []
    return [flag] + [str(v) for v in vals]


def read_csv_if_exists(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception as e:
            print(f"[WARN] 读取失败：{path} | {e}")
    return pd.DataFrame()


def choose_best_per_heldout(summary: pd.DataFrame) -> pd.DataFrame:
    """Pick interpretable best rows under several constraints from all summary rows."""
    if summary.empty:
        return pd.DataFrame()

    rows = []
    constraints = [
        ("new>=0.85_fpr<=0.13", 0.85, 0.13),
        ("new>=0.85_fpr<=0.15", 0.85, 0.15),
        ("new>=0.80_fpr<=0.13", 0.80, 0.13),
        ("new>=0.75_fpr<=0.13", 0.75, 0.13),
        ("best_f1_any", None, None),
        ("best_new_any", None, None),
    ]

    for heldout, df_h in summary.groupby("heldout_eval"):
        for cname, min_new, max_fpr in constraints:
            df = df_h.copy()
            if cname == "best_f1_any":
                if len(df) > 0:
                    best = df.sort_values(["f1", "new_attack_recall", "fpr"], ascending=[False, False, True]).head(1).copy()
                    best.insert(0, "selection_rule", cname)
                    rows.append(best)
                continue
            if cname == "best_new_any":
                if len(df) > 0:
                    best = df.sort_values(["new_attack_recall", "f1", "fpr"], ascending=[False, False, True]).head(1).copy()
                    best.insert(0, "selection_rule", cname)
                    rows.append(best)
                continue

            if min_new is not None:
                df = df[df["new_attack_recall"] >= min_new]
            if max_fpr is not None:
                df = df[df["fpr"] <= max_fpr]
            if len(df) == 0:
                continue
            best = df.sort_values(["new_attack_recall", "f1", "fpr"], ascending=[False, False, True]).head(1).copy()
            best.insert(0, "selection_rule", cname)
            rows.append(best)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def make_heldout_overview(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    rows = []
    for heldout, df in summary.groupby("heldout_eval"):
        best_f1 = df.sort_values(["f1", "new_attack_recall", "fpr"], ascending=[False, False, True]).head(1)
        best_new_fpr13 = df[df["fpr"] <= 0.13].sort_values(["new_attack_recall", "f1", "fpr"], ascending=[False, False, True]).head(1)
        best_new_fpr15 = df[df["fpr"] <= 0.15].sort_values(["new_attack_recall", "f1", "fpr"], ascending=[False, False, True]).head(1)
        best_low_fpr = df.sort_values(["fpr", "new_attack_recall", "f1"], ascending=[True, False, False]).head(1)

        row = {"heldout_eval": heldout, "num_configs": len(df)}
        for prefix, one in [
            ("best_f1", best_f1),
            ("best_new_fpr13", best_new_fpr13),
            ("best_new_fpr15", best_new_fpr15),
            ("lowest_fpr", best_low_fpr),
        ]:
            if len(one) == 0:
                row.update({
                    f"{prefix}_f1": None,
                    f"{prefix}_known_recall": None,
                    f"{prefix}_new_recall": None,
                    f"{prefix}_fpr": None,
                    f"{prefix}_config": None,
                })
            else:
                r = one.iloc[0]
                cfg_parts = []
                for c in ["topk", "proto_k", "alpha", "gamma", "scale_mode", "std_floor", "delta_clip", "suppress_mode", "dsp_score_mode", "threshold_mode"]:
                    if c in r.index:
                        cfg_parts.append(f"{c}={r[c]}")
                row.update({
                    f"{prefix}_f1": r.get("f1"),
                    f"{prefix}_known_recall": r.get("known_attack_recall"),
                    f"{prefix}_new_recall": r.get("new_attack_recall"),
                    f"{prefix}_fpr": r.get("fpr"),
                    f"{prefix}_config": ";".join(cfg_parts),
                })
        rows.append(row)
    return pd.DataFrame(rows)


def parse_args():
    p = argparse.ArgumentParser(description="P7-B UNSW three held-out category validation wrapper around P7-A3")

    p.add_argument("--p7a3_script", type=str, default="run_p7a3_unsw_topk_dspk_fusion_adaptation.py")
    p.add_argument("--train_path", type=str, default="data/raw/UNSW_NB15_training-set.csv")
    p.add_argument("--test_path", type=str, default="data/raw/UNSW_NB15_testing-set.csv")
    p.add_argument("--output_dir", type=str, default="results/p7c_unsw_shellcode_dos_recon_validation")

    p.add_argument("--heldout_attacks", type=str, nargs="+", default=["Shellcode", "DoS", "Reconnaissance"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--max_train", type=int, default=40000)
    p.add_argument("--max_val", type=int, default=10000)
    p.add_argument("--max_test", type=int, default=20000)
    p.add_argument("--shap_batch_size", type=int, default=2000)
    p.add_argument("--fast", action="store_true")

    # P7-A3 adaptation search ranges. Defaults are intentionally lighter than full P7-A3 for 8GB RAM.
    p.add_argument("--topks", type=int, nargs="+", default=[40, 50, 60])
    p.add_argument("--proto_ks", type=int, nargs="+", default=[8, 12, 16])
    p.add_argument("--alphas", type=float, nargs="+", default=[0.8, 1.0])
    p.add_argument("--gammas", type=float, nargs="+", default=[1.2, 1.5, 1.8])
    p.add_argument("--threshold_fprs", type=float, nargs="+", default=[0.035, 0.04, 0.045, 0.05])
    p.add_argument("--std_floors", type=float, nargs="+", default=[1e-4, 1e-3])
    p.add_argument("--delta_clips", type=float, nargs="+", default=[8, 10])
    p.add_argument("--suppress_modes", type=str, nargs="+", default=["none"])
    p.add_argument("--scale_modes", type=str, nargs="+", default=["std"])
    p.add_argument("--dsp_score_modes", type=str, nargs="+", default=["proto"])

    p.add_argument("--continue_on_error", action="store_true", help="If one heldout run fails, continue to the next one.")
    p.add_argument("--skip_existing", action="store_true", help="Skip heldout run if p7a3_summary_results.csv already exists.")
    return p.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)

    if not os.path.exists(args.p7a3_script):
        raise FileNotFoundError(
            f"找不到 P7-A3 脚本：{args.p7a3_script}\n"
            f"请确认 run_p7a3_unsw_topk_dspk_fusion_adaptation.py 在当前项目根目录，"
            f"或者用 --p7a3_script 指定完整路径。"
        )

    print("=" * 120)
    print("P7-C: UNSW additional three held-out zero-day validation")
    print("=" * 120)
    print("Held-out attacks:", args.heldout_attacks)
    print("Output dir:", args.output_dir)

    for heldout in args.heldout_attacks:
        hname = safe_name(heldout)
        subdir = os.path.join(args.output_dir, hname)
        ensure_dir(subdir)
        summary_path = os.path.join(subdir, "p7a3_summary_results.csv")

        if args.skip_existing and os.path.exists(summary_path):
            print(f"\n[SKIP] {heldout}: already exists -> {summary_path}")
            continue

        cmd = [
            sys.executable, "-u", args.p7a3_script,
            "--train_path", args.train_path,
            "--test_path", args.test_path,
            "--output_dir", subdir,
            "--heldout_attacks", heldout,
            "--epochs", str(args.epochs),
            "--max_train", str(args.max_train),
            "--max_val", str(args.max_val),
            "--max_test", str(args.max_test),
            "--shap_batch_size", str(args.shap_batch_size),
        ]
        if args.fast:
            cmd.append("--fast")

        cmd += list_to_args("--seeds", args.seeds)
        cmd += list_to_args("--topks", args.topks)
        cmd += list_to_args("--proto_ks", args.proto_ks)
        cmd += list_to_args("--alphas", args.alphas)
        cmd += list_to_args("--gammas", args.gammas)
        cmd += list_to_args("--threshold_fprs", args.threshold_fprs)
        cmd += list_to_args("--std_floors", args.std_floors)
        cmd += list_to_args("--delta_clips", args.delta_clips)
        cmd += list_to_args("--suppress_modes", args.suppress_modes)
        cmd += list_to_args("--scale_modes", args.scale_modes)
        cmd += list_to_args("--dsp_score_modes", args.dsp_score_modes)

        print("\n" + "-" * 120)
        print(f"Running heldout={heldout}")
        print("Output:", subdir)
        print("Command:")
        print(" ".join([f'\"{x}\"' if ' ' in str(x) else str(x) for x in cmd]))
        print("-" * 120)

        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] heldout={heldout} failed with return code {e.returncode}")
            if not args.continue_on_error:
                raise

    # Merge outputs
    all_summary = []
    all_rank_new = []
    all_rank_f1 = []
    all_constraints = []
    all_per_attack = []

    for heldout in args.heldout_attacks:
        hname = safe_name(heldout)
        subdir = os.path.join(args.output_dir, hname)
        files = {
            "summary": os.path.join(subdir, "p7a3_summary_results.csv"),
            "rank_new": os.path.join(subdir, "p7a3_rank_by_new_recall.csv"),
            "rank_f1": os.path.join(subdir, "p7a3_rank_by_f1.csv"),
            "constraints": os.path.join(subdir, "p7a3_best_by_constraints.csv"),
            "per_attack": os.path.join(subdir, "p7a3_per_attack_recall.csv"),
        }
        for key, path in files.items():
            df = read_csv_if_exists(path)
            if not df.empty:
                df.insert(0, "heldout_eval", heldout)
                df.insert(1, "heldout_output_dir", subdir)
                if key == "summary":
                    all_summary.append(df)
                elif key == "rank_new":
                    all_rank_new.append(df)
                elif key == "rank_f1":
                    all_rank_f1.append(df)
                elif key == "constraints":
                    all_constraints.append(df)
                elif key == "per_attack":
                    all_per_attack.append(df)

    def save_concat(parts, filename):
        if parts:
            df = pd.concat(parts, ignore_index=True)
        else:
            df = pd.DataFrame()
        path = os.path.join(args.output_dir, filename)
        df.to_csv(path, index=False, encoding="utf-8-sig")
        return df, path

    summary, summary_path = save_concat(all_summary, "p7c_all_summary_results.csv")
    rank_new, rank_new_path = save_concat(all_rank_new, "p7c_all_rank_by_new_recall.csv")
    rank_f1, rank_f1_path = save_concat(all_rank_f1, "p7c_all_rank_by_f1.csv")
    constraints, constraints_path = save_concat(all_constraints, "p7c_all_best_by_constraints.csv")
    per_attack, per_attack_path = save_concat(all_per_attack, "p7c_all_per_attack_recall.csv")

    best_per = choose_best_per_heldout(summary)
    best_per_path = os.path.join(args.output_dir, "p7c_best_per_heldout_by_constraint.csv")
    best_per.to_csv(best_per_path, index=False, encoding="utf-8-sig")

    overview = make_heldout_overview(summary)
    overview_path = os.path.join(args.output_dir, "p7c_heldout_overview.csv")
    overview.to_csv(overview_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 120)
    print("P7-C completed. Merged outputs:")
    print("  summary:      ", summary_path)
    print("  rank_new:     ", rank_new_path)
    print("  rank_f1:      ", rank_f1_path)
    print("  constraints:  ", constraints_path)
    print("  per_attack:   ", per_attack_path)
    print("  best_per:     ", best_per_path)
    print("  overview:     ", overview_path)

    if not overview.empty:
        print("\nOverview:")
        cols = [
            "heldout_eval", "num_configs",
            "best_new_fpr13_new_recall", "best_new_fpr13_fpr", "best_new_fpr13_f1",
            "best_f1_f1", "best_f1_new_recall", "best_f1_fpr",
        ]
        cols = [c for c in cols if c in overview.columns]
        print(overview[cols].to_string(index=False))


if __name__ == "__main__":
    main()
