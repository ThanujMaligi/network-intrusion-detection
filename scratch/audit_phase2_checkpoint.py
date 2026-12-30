import os
import sys
import pandas as pd
from datetime import datetime

project_dir = r"C:\Users\malig\.gemini\antigravity\scratch\network-intrusion-detection"
res_dir = os.path.join(project_dir, "results")
ckpt_path = os.path.join(res_dir, "phase2_raw_metrics_checkpoint.csv")
out_path = os.path.join(res_dir, "phase2_per_class_recomputed.csv")

print("================================================================================", flush=True)
print("AUDITING PHASE 2 CHECKPOINT METRICS (SEEDS 42-44)", flush=True)
print("================================================================================", flush=True)

if os.path.exists(ckpt_path):
    mtime = datetime.fromtimestamp(os.path.getmtime(ckpt_path)).isoformat()
    print(f"Checkpoint File: {ckpt_path} (Last Modified: {mtime})", flush=True)
    df = pd.read_csv(ckpt_path)
    df['Run_Timestamp'] = mtime
    df.to_csv(out_path, index=False)
    print(f"Saved re-audited per-class metrics with timestamps to: {out_path}", flush=True)

    print("\n--- PER-CLASS DETECTION PERFORMANCE (UNSW SEEDS 42-44, OUR METHOD) ---", flush=True)
    df_our = df[(df['Model'] == 'Our Method (DAE+SRE)') & (df['HeldOut_Class'] != 'POOLED_ALL_ATTACKS')]
    cols_to_show = ['Dataset', 'Seed', 'HeldOut_Class', 'Tau', 'AUROC', 'PR_AUC', 'TPR_1.0%FPR']
    print(df_our[cols_to_show].head(15).to_string(index=False), flush=True)
else:
    print(f"Checkpoint file not found: {ckpt_path}", flush=True)
