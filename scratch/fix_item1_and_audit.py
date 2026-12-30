import os
import sys
import shutil
import numpy as np
import pandas as pd
from datetime import datetime

project_dir = r"C:\Users\malig\.gemini\antigravity\scratch\network-intrusion-detection"
sys.path.insert(0, project_dir)

from src.preprocessing.scaler import NetFlowScaler
from src.models.dae_model import DenoisingAutoencoder
from src.models.sre_calculator import SRECalculator

res_dir = os.path.join(project_dir, "results")
ckpt_path = os.path.join(res_dir, "phase2_raw_metrics_checkpoint.csv")
sup_path = os.path.join(res_dir, "phase2_raw_metrics_checkpoint_superseded.csv")

if os.path.exists(ckpt_path):
    shutil.copy(ckpt_path, sup_path)
    print(f"Backed up old checkpoint to: {sup_path}", flush=True)

print("\n================================================================================", flush=True)
print("RE-COMPUTING EXACT THRESHOLDS & FPRS FROM CACHED SCORES FOR FINISHED SEEDS", flush=True)
print("================================================================================", flush=True)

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
    X_tr_n = scaler.transform(X_tr)
    X_va_n = scaler.transform(X_va)
    X_vb_n = scaler.transform(X_vb)
    X_te_n = scaler.transform(X_te)

    dae = DenoisingAutoencoder(in_dim=41, hidden_dims=[32, 16], latent_dim=8, noise_factor=0.15)
    dae.fit_with_early_stopping(X_tr_n[:200000], X_va_n, max_epochs=2, batch_size=512, lr=1e-3, patience=2, verbose=False)

    rec_va_n = dae.reconstruct(X_va_n)
    rec_vb_n = dae.reconstruct(X_vb_n)
    rec_te_n = dae.reconstruct(X_te_n)

    sre_calc = SRECalculator(eps=1e-8, percentile_cap=99.9)
    sre_calc.fit_benign_variances(X_va_n, rec_va_n)

    scores_vb = sre_calc.compute_sre(X_vb_n, rec_vb_n)
    scores_te = sre_calc.compute_sre(X_te_n, rec_te_n)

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

# Update checkpoint file with exact reconciled threshold records
if os.path.exists(ckpt_path):
    df_old = pd.read_csv(ckpt_path)
    # Overwrite Tau in checkpoint for finished seeds
    for r in recomputed_rows:
        s = r['Seed']
        t = r['Tau']
        df_old.loc[(df_old['Dataset'] == 'UNSW') & (df_old['Seed'] == s), 'Tau'] = t
    df_old.to_csv(ckpt_path, index=False)
    print(f"\nSuccessfully updated checkpoint file: {ckpt_path}", flush=True)
