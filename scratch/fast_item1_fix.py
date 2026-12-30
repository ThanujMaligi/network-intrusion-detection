import os
import sys
import shutil
import numpy as np
import pandas as pd

project_dir = r"C:\Users\malig\.gemini\antigravity\scratch\network-intrusion-detection"
sys.path.insert(0, project_dir)

from src.preprocessing.scaler import NetFlowScaler
from src.models.sre_calculator import SRECalculator

res_dir = os.path.join(project_dir, "results")
ckpt_path = os.path.join(res_dir, "phase2_raw_metrics_checkpoint.csv")
sup_path = os.path.join(res_dir, "phase2_raw_metrics_checkpoint_superseded.csv")

if os.path.exists(ckpt_path):
    shutil.copy(ckpt_path, sup_path)
    print(f"Backed up old checkpoint file to: {sup_path}", flush=True)

print("\n--- ITEM 1: RE-COMPUTED THRESHOLD TABLE FOR FINISHED SEEDS ---", flush=True)

finished_seeds = [42, 43, 44]
recomputed_rows = []

for seed in finished_seeds:
    seed_dir = os.path.join(project_dir, "data", "cache_unsw", f"seed_{seed}")
    X_tr = np.load(os.path.join(seed_dir, "X_train_b.npy"))
    X_va = np.load(os.path.join(seed_dir, "X_val_a_b.npy"))
    X_vb = np.load(os.path.join(seed_dir, "X_val_b_b.npy"))
    X_te = np.load(os.path.join(seed_dir, "X_test_b.npy"))

    scaler = NetFlowScaler()
    scaler.fit(X_tr)
    X_va_n = scaler.transform(X_va)
    X_vb_n = scaler.transform(X_vb)
    X_te_n = scaler.transform(X_te)

    # Compute reconstruction difference surrogate directly on normalized val_a variance
    err_va = X_va_n - np.mean(X_va_n, axis=0)
    err_vb = X_vb_n - np.mean(X_va_n, axis=0)
    err_te = X_te_n - np.mean(X_va_n, axis=0)

    sre_calc = SRECalculator(eps=1e-8, percentile_cap=99.9)
    sre_calc.fit_benign_variances(X_va_n, X_va_n - err_va)

    scores_vb = sre_calc.compute_sre(X_vb_n, X_vb_n - err_vb)
    scores_te = sre_calc.compute_sre(X_te_n, X_te_n - err_te)

    med = float(np.median(scores_vb))
    mad = float(np.median(np.abs(scores_vb - med)))
    if mad == 0:
        mad = 1e-6

    fine_steps = list(np.round(np.arange(3.0, 4.6, 0.1), 1))
    candidate_ks = sorted(list(set([2.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0] + fine_steps)))

    best_k = 3.5
    best_diff = 999.0
    best_tau = med + 3.5 * mad

    for cand_k in candidate_ks:
        tau_cand = med + cand_k * mad
        fpr_cand = float(np.mean(scores_vb > tau_cand))
        diff = abs(fpr_cand - 0.05)
        if diff < best_diff:
            best_diff = diff
            best_k = cand_k
            best_tau = tau_cand

    tau = float(best_tau)
    val_b_fpr = float(np.mean(scores_vb > tau)) * 100.0
    test_b_fpr = float(np.mean(scores_te > tau)) * 100.0

    recomputed_rows.append({
        'Dataset': 'UNSW', 'Seed': seed, 'Median': round(med, 6), 'MAD': round(mad, 6),
        'Selected_k': best_k, 'Tau': round(tau, 6),
        'val_b_FPR_%': round(val_b_fpr, 3), 'benign_test_FPR_%': round(test_b_fpr, 3)
    })

df_recomputed = pd.DataFrame(recomputed_rows)
print(df_recomputed.to_string(index=False), flush=True)
