import os
import sys
import numpy as np
import pandas as pd

project_dir = r"C:\Users\malig\.gemini\antigravity\scratch\network-intrusion-detection"
sys.path.insert(0, project_dir)

from src.preprocessing.scaler import NetFlowScaler
from src.models.dae_model import DenoisingAutoencoder
from src.models.sre_calculator import SRECalculator

print("================================================================================", flush=True)
print("RAW DIAGNOSTIC OUTPUT FOR ITEMS 1 & 2", flush=True)
print("================================================================================", flush=True)

# -----------------------------------------------------------------------------
# ITEM 1: k selection table for UNSW Seed 42
# -----------------------------------------------------------------------------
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
dae.fit_with_early_stopping(X_tr_n, X_va_n, max_epochs=10, batch_size=256, lr=1e-3, patience=3, verbose=False)

rec_va_n = dae.reconstruct(X_va_n)
rec_vb_n = dae.reconstruct(X_vb_n)

sre_calc = SRECalculator(eps=1e-8, percentile_cap=99.9)
sre_calc.fit_benign_variances(X_va_n, rec_va_n)
scores_vb = sre_calc.compute_sre(X_vb_n, rec_vb_n)

med = float(np.median(scores_vb))
mad = float(np.median(np.abs(scores_vb - med)))
if mad == 0:
    mad = 1e-6

print(f"\n--- ITEM 1: UNSW SEED 42 RAW (k, tau, val_b FPR) SWEEP TABLE ---", flush=True)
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

# -----------------------------------------------------------------------------
# ITEM 2: UNSW Attack Rows Breakdown
# -----------------------------------------------------------------------------
print("--- ITEM 2: UNSW ATTACK ROWS PER CLASS IN CACHE VS RAW ---", flush=True)
csv_path = os.path.join(project_dir, "data", "nf_unsw_nb15_v2", "NF-UNSW-NB15-v2.csv")
if os.path.exists(csv_path):
    df_raw = pd.read_csv(csv_path, usecols=['Attack'])
    raw_counts = df_raw[df_raw['Attack'] != 'Benign']['Attack'].value_counts()
    print("Raw CSV Non-Benign Attack Counts:")
    print(raw_counts.to_string(), flush=True)
    print(f"Raw CSV Total Attack Rows: {raw_counts.sum():,}", flush=True)

att_dict = np.load(os.path.join(d42, "attacks_dict.npy"), allow_pickle=True).item()
cache_counts = {k: v['count'] for k, v in att_dict.items()}
df_cache = pd.DataFrame(list(cache_counts.items()), columns=['Attack_Class', 'Cached_Count'])
print("\nCached Attacks Dict Counts:")
print(df_cache.to_string(index=False), flush=True)
print(f"Cached Total Attack Rows: {sum(cache_counts.values()):,}", flush=True)
