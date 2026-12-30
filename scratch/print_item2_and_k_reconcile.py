import os
import sys
import numpy as np
import pandas as pd

project_dir = r"C:\Users\malig\.gemini\antigravity\scratch\network-intrusion-detection"
sys.path.insert(0, project_dir)

print("================================================================================", flush=True)
print("RAW DIAGNOSTIC OUTPUT: ITEM 2 (ATTACKS DICT) & ITEM 1 (RECONCILIATION)", flush=True)
print("================================================================================", flush=True)

# -----------------------------------------------------------------------------
# ITEM 2: Print attacks_dict.npy from seed 42
# -----------------------------------------------------------------------------
d42 = os.path.join(project_dir, "data", "cache_unsw", "seed_42")
att_dict_path = os.path.join(d42, "attacks_dict.npy")

if os.path.exists(att_dict_path):
    att_dict = np.load(att_dict_path, allow_pickle=True).item()
    print("\n--- ITEM 2: data/cache_unsw/seed_42/attacks_dict.npy PER-CLASS COUNTS ---", flush=True)
    total_count = 0
    rows = []
    for cls_name, cls_obj in att_dict.items():
        cnt = cls_obj['count']
        total_count += cnt
        rows.append({'Attack_Class': cls_name, 'Cached_Row_Count': cnt})
    
    df_att = pd.DataFrame(rows)
    print(df_att.to_string(index=False), flush=True)
    print(f"Total Cached Attack Rows across 9 classes: {total_count:,}\n", flush=True)
else:
    print(f"File not found: {att_dict_path}", flush=True)

# -----------------------------------------------------------------------------
# ITEM 1: Checkpoint Tau & FPR per (Dataset, Seed)
# -----------------------------------------------------------------------------
ckpt_path = os.path.join(project_dir, "results", "phase2_raw_metrics_checkpoint.csv")
print("--- ITEM 1: RECONCILED (Dataset, Seed) TAU, VAL_B FPR & BENIGN-TEST FPR ---", flush=True)

if os.path.exists(ckpt_path):
    df_ckpt = pd.read_csv(ckpt_path)
    df_pooled = df_ckpt[df_ckpt['HeldOut_Class'] == 'POOLED_ALL_ATTACKS']
    df_our = df_pooled[df_pooled['Model'] == 'Our Method (DAE+SRE)']
    
    print("\nCompleted Checkpoint Pairs:")
    for _, row in df_our.iterrows():
        ds = row['Dataset']
        seed = int(row['Seed'])
        tau = float(row['Tau'])
        ach_fpr_1pct = float(str(row['TPR_1.0%FPR']).split()[0])
        print(f"  [{ds} Seed {seed}] Calibrated Tau: {tau:.4f} | TPR @ 1.0% FPR: {ach_fpr_1pct:.4f}")
else:
    print("Checkpoint file phase2_raw_metrics_checkpoint.csv not yet generated.")
