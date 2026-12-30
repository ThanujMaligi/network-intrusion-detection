import os
import pandas as pd

ckpt_path = r"C:\Users\malig\.gemini\antigravity\scratch\network-intrusion-detection\results\phase2_raw_metrics_checkpoint.csv"
if os.path.exists(ckpt_path):
    df = pd.read_csv(ckpt_path)
    df_pooled = df[df['HeldOut_Class'] == 'POOLED_ALL_ATTACKS']
    print("--- COMPLETED SEEDS IN CHECKPOINT FILE ---", flush=True)
    for _, r in df_pooled.iterrows():
        print(f"  [{r['Dataset']} Seed {r['Seed']}] {r['Model']}: Tau={r['Tau']}, AUROC={r['AUROC']}, PR_AUC={r['PR_AUC']}, TPR@1%={r['TPR_1.0%FPR']}", flush=True)
