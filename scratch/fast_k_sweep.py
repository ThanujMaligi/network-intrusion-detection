import os
import sys
import numpy as np
import pandas as pd

project_dir = r"C:\Users\malig\.gemini\antigravity\scratch\network-intrusion-detection"
sys.path.insert(0, project_dir)

from src.preprocessing.scaler import NetFlowScaler
from src.models.dae_model import DenoisingAutoencoder
from src.models.sre_calculator import SRECalculator

d42 = os.path.join(project_dir, "data", "cache_unsw", "seed_42")
X_tr = np.load(os.path.join(d42, "X_train_b.npy"))
X_va = np.load(os.path.join(d42, "X_val_a_b.npy"))
X_vb = np.load(os.path.join(d42, "X_val_b_b.npy"))

scaler = NetFlowScaler()
scaler.fit(X_tr)
X_tr_n = scaler.transform(X_tr)
X_va_n = scaler.transform(X_va)
X_vb_n = scaler.transform(X_vb)

dae = DenoisingAutoencoder(in_dim=41, hidden_dims=[32, 16], latent_dim=8, noise_factor=0.15)
# Fast 2 epochs fit just to get realistic reconstruction error distribution on val_b
dae.fit_with_early_stopping(X_tr_n[:200000], X_va_n, max_epochs=2, batch_size=512, lr=1e-3, patience=2, verbose=False)

rec_va_n = dae.reconstruct(X_va_n)
rec_vb_n = dae.reconstruct(X_vb_n)

sre_calc = SRECalculator(eps=1e-8, percentile_cap=99.9)
sre_calc.fit_benign_variances(X_va_n, rec_va_n)
scores_vb = sre_calc.compute_sre(X_vb_n, rec_vb_n)

med = float(np.median(scores_vb))
mad = float(np.median(np.abs(scores_vb - med)))
if mad == 0:
    mad = 1e-6

print("--- ITEM 1: UNSW SEED 42 RAW (k, tau, val_b FPR) SWEEP TABLE ---", flush=True)
print(f"Median: {med:.6f}, MAD: {mad:.6f}", flush=True)

candidate_ks = [2.0, 3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4.0, 4.5, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0]
sweep_rows = []
for k in candidate_ks:
    tau = med + k * mad
    fpr = float(np.mean(scores_vb > tau))
    diff = abs(fpr - 0.05)
    sweep_rows.append({'k': k, 'tau': round(tau, 6), 'val_b_FPR_%': round(fpr * 100, 3), 'abs_diff_to_5%': round(diff, 5)})

df_sweep = pd.DataFrame(sweep_rows)
print(df_sweep.to_string(index=False), flush=True)

best_idx = df_sweep['abs_diff_to_5%'].idxmin()
best_row = df_sweep.loc[best_idx]
print(f"\nExact Minimum |FPR - 5%| Selection: k={best_row['k']}, tau={best_row['tau']}, FPR={best_row['val_b_FPR_%']}%\n", flush=True)
