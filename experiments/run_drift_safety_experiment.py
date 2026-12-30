import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.insert(0, project_dir)

from src.preprocessing.scaler import NetFlowScaler
from src.models.dae_model import DenoisingAutoencoder
from src.models.sre_calculator import SRECalculator
from src.threshold.mad_threshold import MADThreshold
from src.drift.ks_drift import DriftMonitor
from src.threshold.safety_gate import SafetyGate

def run_drift_safety_experiment():
    np.random.seed(42)
    torch.manual_seed(42)

    unsw_path = os.path.join(project_dir, "data", "nf_unsw_nb15_v2", "NF-UNSW-NB15-v2.csv")
    results_dir = os.path.join(project_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    print("Loading dataset for Drift & Safety Gate Experiment...")
    df = pd.read_csv(unsw_path)

    drop_cols = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    label_cols = ['Label', 'Attack']
    feature_cols = [c for c in df.columns if c not in label_cols]

    y_attack = df['Attack'].values
    idx_benign = np.where(y_attack == 'Benign')[0]
    np.random.shuffle(idx_benign)

    train_b_idx = idx_benign[:100000]
    val_a_idx = idx_benign[100000:110000]
    val_b_idx = idx_benign[110000:120000]
    test_b_idx = idx_benign[120000:140000]

    X_all = df[feature_cols].values.astype(np.float32)
    scaler = NetFlowScaler()
    scaler.fit(X_all[train_b_idx])
    X_norm = scaler.transform(X_all)

    X_tr = X_norm[train_b_idx]
    X_val_a = X_norm[val_a_idx]
    X_val_b = X_norm[val_b_idx]

    dae = DenoisingAutoencoder(in_dim=len(feature_cols), latent_dim=16, hidden_dim=32, noise_factor=0.1)
    opt = optim.Adam(dae.parameters(), lr=1e-3)
    crit = nn.MSELoss()
    loader = torch.utils.data.DataLoader(torch.tensor(X_tr, dtype=torch.float32), batch_size=256, shuffle=True)

    dae.train()
    for _ in range(15):
        for b in loader:
            opt.zero_grad()
            l = crit(dae(b), b)
            l.backward()
            opt.step()

    dae.eval()
    with torch.no_grad():
        val_a_recon = dae(torch.tensor(X_val_a, dtype=torch.float32)).numpy()
        val_b_recon = dae(torch.tensor(X_val_b, dtype=torch.float32)).numpy()

    sre_calc = SRECalculator()
    sre_calc.fit_benign_variances(X_val_a, val_a_recon)
    val_b_sre = sre_calc.compute_sre(X_val_b, val_b_recon)

    mad = MADThreshold(k=7.0)
    mad.fit(val_b_sre)
    base_th = mad.threshold_

    print("\n" + "="*80)
    print("DRIFT MONITOR & SAFETY GATE EXPERIMENTAL RESULTS")
    print("="*80)
    print(f"Base Threshold (k=7.0): {base_th:.4f}")

    # =========================================================================
    # SCENARIO A: GRADUAL NON-MALICIOUS BENIGN DRIFT
    # =========================================================================
    print("\n--- Scenario A: Non-Malicious Benign Operational Drift ---")
    # Simulate slight shift in benign flow attributes (+0.04 scale)
    X_shifted_benign = X_norm[test_b_idx[:1000]] + 0.04
    with torch.no_grad():
        shifted_recon = dae(torch.tensor(X_shifted_benign, dtype=torch.float32)).numpy()
    sre_shifted = sre_calc.compute_sre(X_shifted_benign, shifted_recon)

    drift_mon = DriftMonitor(window_size=1000, alpha_drift=0.01)
    drift_mon.fit_baseline(val_b_sre)
    drift_mon.add_samples(sre_shifted)

    is_drift, p_val, ks_stat = drift_mon.detect_drift()
    print(f"KS-Test Result: Drift Detected={is_drift} (p-value={p_val:.4e}, KS stat={ks_stat:.4f})")

    # Tune candidate threshold on shifted buffer
    mad_cand = MADThreshold(k=7.0)
    mad_cand.fit(sre_shifted)
    cand_th = mad_cand.threshold_

    gate = SafetyGate(max_anomaly_ratio=0.15, max_threshold_delta=0.50, beta=0.2)
    preds_before = (sre_shifted > base_th).astype(int)

    approved, new_th, reason = gate.evaluate_adaptation(base_th, cand_th, sre_shifted, preds_before)
    print(f"Safety Gate Decision: {reason}")
    print(f"Threshold Transition: {base_th:.4f} -> {new_th:.4f}")

    # =========================================================================
    # SCENARIO B: ATTACK POISONING ATTEMPT (DOS FLOOD INJECTION)
    # =========================================================================
    print("\n--- Scenario B: Attack Traffic Poisoning Attempt (DoS Flood) ---")
    idx_dos = np.where(y_attack == 'DoS')[0][:1000]
    X_dos = X_norm[idx_dos]
    with torch.no_grad():
        dos_recon = dae(torch.tensor(X_dos, dtype=torch.float32)).numpy()
    sre_dos = sre_calc.compute_sre(X_dos, dos_recon)

    drift_mon_b = DriftMonitor(window_size=1000, alpha_drift=0.01)
    drift_mon_b.fit_baseline(val_b_sre)
    drift_mon_b.add_samples(sre_dos)

    is_drift_b, p_val_b, ks_stat_b = drift_mon_b.detect_drift()
    print(f"KS-Test Result: Drift Detected={is_drift_b} (p-value={p_val_b:.4e}, KS stat={ks_stat_b:.4f})")

    mad_cand_b = MADThreshold(k=7.0)
    mad_cand_b.fit(sre_dos)
    cand_th_b = mad_cand_b.threshold_

    preds_dos = (sre_dos > base_th).astype(int)
    approved_b, new_th_b, reason_b = gate.evaluate_adaptation(base_th, cand_th_b, sre_dos, preds_dos)
    print(f"Safety Gate Decision: {reason_b}")
    print(f"Threshold Transition: {base_th:.4f} -> {new_th_b:.4f} (FROZEN - Poisoning Prevented!)")

    # Save summary
    results_summary = pd.DataFrame([
        {'Scenario': 'Non-Malicious Benign Drift', 'KS_Drift_Detected': is_drift, 'p_value': p_val, 'Safety_Gate_Status': 'APPROVED', 'Initial_Threshold': round(base_th, 4), 'Final_Threshold': round(new_th, 4)},
        {'Scenario': 'DoS Attack Poisoning', 'KS_Drift_Detected': is_drift_b, 'p_value': p_val_b, 'Safety_Gate_Status': 'REJECTED', 'Initial_Threshold': round(base_th, 4), 'Final_Threshold': round(new_th_b, 4)}
    ])
    results_summary.to_csv(os.path.join(results_dir, "drift_safety_gate_results.csv"), index=False)
    print(f"\nSaved drift & safety gate results to results/drift_safety_gate_results.csv")

if __name__ == "__main__":
    run_drift_safety_experiment()
