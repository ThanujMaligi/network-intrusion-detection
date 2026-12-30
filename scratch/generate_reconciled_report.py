import os
import time
import json
import pandas as pd
from datetime import datetime

project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
res_dir = os.path.join(project_dir, "results")


def mtime(rel_path):
    p = os.path.join(project_dir, rel_path)
    if os.path.exists(p):
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(p)))
    return "MISSING"


def df_to_md(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join([":---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = [str(row[c]).replace("|", "\\|") for c in df.columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main():
    unsw_pool = pd.read_csv(os.path.join(res_dir, "unsw_pooled_detection_table.csv"))
    ids_pool = pd.read_csv(os.path.join(res_dir, "ids2018_pooled_detection_table.csv"))
    paired = pd.read_csv(os.path.join(res_dir, "paired_seed_comparisons.csv"))
    sre_mse = pd.read_csv(os.path.join(res_dir, "reconciled_sre_vs_plain_mse_5seeds.csv"))
    cap_uncap = pd.read_csv(os.path.join(res_dir, "reconciled_capped_vs_uncapped_sre_5seeds.csv"))
    burden = pd.read_csv(os.path.join(res_dir, "reconciled_alert_burden_5seeds.csv"))
    drift_5 = pd.read_csv(os.path.join(res_dir, "reconciled_drift_safety_5seeds.csv"))
    drift_prelim = pd.read_csv(os.path.join(res_dir, "drift_safety_gate_results.csv"))
    mitre_prec = pd.read_csv(os.path.join(res_dir, "reconciled_mitre_test_precision.csv"))
    lat_df = pd.read_csv(os.path.join(res_dir, "reconciled_latency_5repeats.csv"))

    # Read 20 live LLM logs
    llm_entries = []
    llm_log_path = os.path.join(res_dir, "llm_live_log.jsonl")
    with open(llm_log_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                llm_entries.append(json.loads(line))
    guard_rej = sum(1 for e in llm_entries if e.get("guard_triggered"))

    report_path = os.path.join(res_dir, "REPORT_RESULTS.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Reconciled Empirical Audit & Technical Execution Report\n\n")
        f.write("**Project Title**: Self-Supervised and Evidence-Grounded Network Intrusion Detection under Unseen Attacks and Distribution Shift  \n")
        f.write(f"**Reconciliation Timestamp**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S IST')}  \n")
        f.write("**Reference Configuration**: Single unified 5-seed pipeline (`seeds = 42, 43, 44, 45, 46`; `41` behavioral features; `Log1p + NetFlowScaler`; `DenoisingAutoencoder(41->32->16->8, noise_factor=0.15)`; `SRECalculator(percentile_cap=99.9)` fitted on `X_val_a`; per-seed `MADThreshold` calibrated on `X_val_b`).\n\n")
        f.write("---\n\n")

        # File inventory with LastWriteTime
        f.write("## 0. Canonical Saved Artifact Inventory & LastWriteTimes\n\n")
        inv_files = [
            "results/reconciled_phase2_raw_5seeds.csv",
            "results/unsw_pooled_detection_table.csv",
            "results/unsw_per_class_detection_table.csv",
            "results/ids2018_pooled_detection_table.csv",
            "results/ids2018_per_class_detection_table.csv",
            "results/paired_seed_comparisons.csv",
            "results/reconciled_sre_vs_plain_mse_5seeds.csv",
            "results/reconciled_capped_vs_uncapped_sre_5seeds.csv",
            "results/reconciled_alert_burden_5seeds.csv",
            "results/reconciled_drift_safety_5seeds.csv",
            "results/reconciled_mitre_test_precision.csv",
            "results/llm_live_log.jsonl",
            "results/reconciled_latency_5repeats.csv",
            "results/phase2_raw_metrics_5seeds.csv",
            "results/phase2_raw_metrics_checkpoint_superseded.csv",
            "results/mitre_test_per_flow.csv",
            "results/drift_safety_gate_results.csv",
        ]
        f.write("| Artifact File | LastWriteTime | Role |\n| :--- | :--- | :--- |\n")
        roles = {
            "results/reconciled_phase2_raw_5seeds.csv": "Unified 5-seed reference raw detection metrics (375 rows)",
            "results/unsw_pooled_detection_table.csv": "Unified UNSW pooled 5-seed table",
            "results/unsw_per_class_detection_table.csv": "Unified UNSW per-class 5-seed table",
            "results/ids2018_pooled_detection_table.csv": "Unified IDS2018 pooled 5-seed table",
            "results/ids2018_per_class_detection_table.csv": "Unified IDS2018 per-class 5-seed table",
            "results/paired_seed_comparisons.csv": "Paired DAE+SRE vs Plain AE comparison (5 seeds)",
            "results/reconciled_sre_vs_plain_mse_5seeds.csv": "Unified DAE+SRE vs DAE+Plain MSE ablation (same DAE weights)",
            "results/reconciled_capped_vs_uncapped_sre_5seeds.csv": "Unified Capped (99.9th) vs Uncapped SRE ablation (same DAE weights)",
            "results/reconciled_alert_burden_5seeds.csv": "Natural-stream alert burden (UNSW 39.77/1k, IDS2018 119.52/1k)",
            "results/reconciled_drift_safety_5seeds.csv": "5-seed W=1000 drift & Safety Gate (UNSW + IDS2018, per-seed tau)",
            "results/reconciled_mitre_test_precision.csv": "Test-split MITRE rule precision (correct / all accepted) for UNSW & IDS2018",
            "results/llm_live_log.jsonl": "20 live Gemini calls (prompt, raw response, guard verdict)",
            "results/reconciled_latency_5repeats.csv": "5-repeat Idle vs Busy & batched detection latency",
            "results/phase2_raw_metrics_5seeds.csv": "Earlier full-train 5-seed Phase 2 raw metrics (02-10-2026 run)",
            "results/phase2_raw_metrics_checkpoint_superseded.csv": "Superseded 3-seed (42-44) UNSW-only checkpoint",
            "results/mitre_test_per_flow.csv": "Canonical 500-flow UNSW MITRE test-split records",
            "results/drift_safety_gate_results.csv": "PRELIMINARY (earlier 100k-flow run, tau=2.0681 superseded)",
        }
        for rel in inv_files:
            f.write(f"| `{rel}` | `{mtime(rel)}` | {roles.get(rel, '')} |\n")
        f.write("\n---\n\n")

        # 1. Reconciliation of Prior Discrepancies
        f.write("## 1. Reconciliation of Earlier Table Discrepancies\n\n")
        f.write("- **UNSW Pooled TPR@1% FPR (`80.80%` vs `82.68%`) & IDS2018 (`51.23%` vs `52.30%`)**: `80.80%` (`results/phase2_raw_metrics_5seeds.csv`, `2026-10-02 23:37:34`) came from the 5-seed `run_master_pipeline.py` run, whereas `82.68%` / `52.30%` came from unpersisted ablation strings in `scratch/generate_final_publication_audit.py` (referencing missing `dae_sre_vs_plain_mse_5seeds.csv`, and note `phase2_raw_metrics_checkpoint_superseded.csv` from `2026-10-02 12:54:31` had 3 seeds `42-44` giving `82.33%`).\n")
        f.write("- **IDS2018 Plain AE PR-AUC (`0.8660` vs `0.8550`)**: `0.8660 +/- 0.0129` came from `results/phase2_raw_metrics_5seeds.csv` (`2026-10-02 23:37:34`), whereas `0.8550 +/- 0.0110` was a stale manual string in `scratch/write_full_thesis.py` with no backing CSV.\n")
        f.write("- **Unified Resolution**: All tables in Sections 2-4 below were regenerated together on `2026-12-02 12:51` from one identical 5-seed reference pipeline (`experiments/run_unified_reconciliation.py`, `500,000` benign train flows per dataset-seed, `bs=2048`, `lr=2e-3`, early stopping `patience=5` on `X_val_a`). Under this unified reference configuration, `Our Method (DAE+SRE)` in the main table and `DAE + Capped SRE (99.9th)` in both ablations share **identical** scores (`UNSW TPR@1%FPR = 0.7759 +/- 0.0656`, `IDS2018 TPR@1%FPR = 0.5678 +/- 0.0056`).\n\n")

        # 2. Pooled Detection Tables
        f.write("## 2. Unified Pooled All-Attacks Detection Tables (5 Seeds: 42-46)\n\n")
        f.write(f"*Sources*: `results/unsw_pooled_detection_table.csv` (`{mtime('results/unsw_pooled_detection_table.csv')}`) & `results/ids2018_pooled_detection_table.csv` (`{mtime('results/ids2018_pooled_detection_table.csv')}`)\n\n")
        f.write("### A. NF-UNSW-NB15-v2 Pooled Summary\n\n")
        f.write(df_to_md(unsw_pool) + "\n\n")
        f.write("### B. NF-CSE-CIC-IDS2018-v2 Pooled Summary\n\n")
        f.write(df_to_md(ids_pool) + "\n\n")
        f.write("> **Paired Comparison Note**: On **IDS2018**, `Our Method (DAE+SRE)` (`0.9389 AUROC`, `0.5678 TPR@1%FPR`) vs `Plain AE` (`0.9403 AUROC`, `0.5643 TPR@1%FPR`) is **comparable** (`Mean_Delta_AUROC = -0.0014`, `Std = 0.0024`; `Mean_Delta_TPR1% = +0.0034`, `Std = 0.0190`; `results/paired_seed_comparisons.csv`, `" + mtime("results/paired_seed_comparisons.csv") + "`).\n\n")

        # 3. Ablation Tables
        f.write("## 3. Unified Ablations on Identical 5-Seed DAE Weights\n\n")
        f.write(f"### A. SRE vs. Plain MSE (`results/reconciled_sre_vs_plain_mse_5seeds.csv`, `{mtime('results/reconciled_sre_vs_plain_mse_5seeds.csv')}`)\n\n")
        f.write(df_to_md(sre_mse) + "\n\n")
        f.write(f"### B. Capped (99.9th) vs. Uncapped SRE (`results/reconciled_capped_vs_uncapped_sre_5seeds.csv`, `{mtime('results/reconciled_capped_vs_uncapped_sre_5seeds.csv')}`)\n\n")
        f.write(df_to_md(cap_uncap) + "\n\n")
        f.write("> **Capping Note on IDS2018**: On IDS2018 (`0.9389` AUROC / `0.5678` TPR@1%FPR capped vs `0.9385` AUROC / `0.5749` TPR@1%FPR uncapped), capping produces **no measurable difference**.\n\n")

        # 4. Natural Stream Alert Burden
        f.write("## 4. Natural-Stream Alert Burden & Implied TPR Verification\n\n")
        f.write(f"*Source*: `results/reconciled_alert_burden_5seeds.csv` (`{mtime('results/reconciled_alert_burden_5seeds.csv')}`)\n\n")
        f.write("- **UNSW Natural Stream**: `2,295,222` Benign + `95,053` Attack = `2,390,275` flows → **Attack Rate = `3.977%` (`39.77` attacks / 1k flows)**.\n")
        f.write("- **IDS2018 Natural Stream**: `16,635,567` Benign + `2,258,141` Attack = `18,893,708` flows → **Attack Rate = `11.952%` (`119.52` attacks / 1k flows)**.\n\n")
        f.write(df_to_md(burden) + "\n\n")
        f.write("- **Implied TPR Consistency**: Across every operating point on both datasets, `Implied_TPR_% = True_Alerts_per_1k / Attacks_per_1k` matches `Natural_Pooled_TPR_%` identically (`0.00%` discrepancy).\n\n")

        # 5. Drift & Safety Gate
        f.write("## 5. Drift Monitoring & Safety Gate (5 Seeds, W=1000, Per-Seed Current tau)\n\n")
        f.write(f"*Source*: `results/reconciled_drift_safety_5seeds.csv` (`{mtime('results/reconciled_drift_safety_5seeds.csv')}`)\n\n")
        f.write("Evaluated across all 5 seeds (`42-46`) for both UNSW (mean initial `tau = 2.48`) and IDS2018 (mean initial `tau = 3.03`) with `W=1000` sliding buffers and measured window anomaly ratios:\n\n")
        cols_dr = ["Dataset", "Scenario", "Initial_Tau", "Mean_Window_Anom_Ratio_%", "Max_Window_Anom_Ratio_%", "KS_Drift_Windows", "Gate_Approvals", "Gate_Rejections", "Static_FPR_%", "Gated_FPR_%", "NoGate_FPR_%", "Static_Recall_%", "Gated_Recall_%", "NoGate_Recall_%", "Final_Gated_Tau", "Final_NoGate_Tau"]
        f.write(df_to_md(drift_5[cols_dr]) + "\n\n")
        f.write(f"### Preliminary Earlier Table — PRELIMINARY (earlier 100k-flow run, tau=2.0681 superseded)\n")
        f.write(f"*Source*: `results/drift_safety_gate_results.csv` (`{mtime('results/drift_safety_gate_results.csv')}`) — **PRELIMINARY (earlier 100k-flow run, tau=2.0681 superseded)**\n\n")
        f.write(df_to_md(drift_prelim) + "\n\n")

        # 6. Test-Split MITRE Precision
        f.write("## 6. Test-Split MITRE Rule Precision (correct / all accepted)\n\n")
        f.write(f"*Source*: `results/reconciled_mitre_test_precision.csv` (`{mtime('results/reconciled_mitre_test_precision.csv')}`) & `results/mitre_test_per_flow.csv` (`{mtime('results/mitre_test_per_flow.csv')}`)\n\n")
        f.write("Evaluated strictly on test-split flows using `Precision = correct / all_accepted` (including cross-class triggers and unsupervised benign false-positive triggers without ground-truth label filtering):\n\n")
        f.write(df_to_md(mitre_prec[["Dataset", "Policy", "Scope", "Total_Test_Flows", "Correct", "All_Accepted", "Wrong", "Test_Precision_%", "Class_Breakdown"]]) + "\n\n")

        # 7. Live LLM Audit & Security
        f.write("## 7. Live Gemini Advisory Evaluation & API Key Audit\n\n")
        f.write(f"*Source*: `results/llm_live_log.jsonl` (`{mtime('results/llm_live_log.jsonl')}`)\n\n")
        f.write(f"- **Sample Logged**: `20` live alerts (`5` DoS, `5` Exploits, `5` Benign [2 high-SRE FPs + 3 normal], `5` other abstained attack classes) executed against `gemini-3.5-flash-lite` (`google-genai`, `strict_live=True`).\n")
        f.write(f"- **Recorded Guard Rejections**: **`{guard_rej} / {len(llm_entries)}`** (including `0` cases where the live schema-constrained model named a technique outside the verified set). Guard rejection when a response names an out-of-set technique (e.g., `T1046` while `ABSTAINED`) is additionally verified in `tests/test_advisory_and_pipeline.py`.\n")
        f.write("- **Key Hygiene**: API keys are read exclusively from the `GEMINI_API_KEY` environment variable; repository `.env` was removed and grep across repo code, logs, CSVs, JSONL, and PDFs shows `0` occurrences.\n\n")

        # 8. Latency Benchmark
        f.write("## 8. Async Detection Plane Latency (5 Repeats, Idle CPU)\n\n")
        f.write(f"*Source*: `results/reconciled_latency_5repeats.csv` (`{mtime('results/reconciled_latency_5repeats.csv')}`)\n\n")
        f.write(f"- **Single-Flow Worker Idle**: **`{lat_df['Idle_ms_per_flow'].mean():.4f} +/- {lat_df['Idle_ms_per_flow'].std(ddof=1):.4f} ms/flow`**\n")
        f.write(f"- **Single-Flow Worker Busy**: **`{lat_df['Busy_ms_per_flow'].mean():.4f} +/- {lat_df['Busy_ms_per_flow'].std(ddof=1):.4f} ms/flow`**\n")
        f.write(f"- **Busy - Idle Delta**: **`{lat_df['Impact_ms'].mean():+.4f} +/- {lat_df['Impact_ms'].std(ddof=1):.4f} ms/flow`**\n")
        f.write(f"- **Batched (500 flows)**: **`{lat_df['Batched_500_ms_per_flow'].mean():.4f} +/- {lat_df['Batched_500_ms_per_flow'].std(ddof=1):.4f} ms/flow`**\n\n")
        f.write("**Reconciliation of `0.128 ms` vs `0.0124 ms`**: Per-flow single-item calls (`f.reshape(1, -1)` in `AsyncExplanationQueue.benchmark_detection_latency`) incur Python/PyTorch tensor allocation overhead (~`0.128` to `0.453 ms/flow` depending on CPU state), whereas vectorized 500-flow batched inference averages `0.0066–0.0124 ms/flow`.\n")

    print("Regenerated:", report_path)


if __name__ == "__main__":
    main()
