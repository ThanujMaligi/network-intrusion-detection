import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.insert(0, project_dir)

from src.preprocessing.scaler import NetFlowScaler
from src.models.dae_model import DenoisingAutoencoder
from src.models.sre_calculator import SRECalculator
from src.threshold.mad_threshold import MADThreshold
from src.drift.ks_drift import DriftMonitor
from src.threshold.safety_gate import SafetyGate

def run_synthetic_evasion():
    print("================================================================================")
    print("ITEM 5: SYNTHETIC PERTURBED ATTACK EVASION TEST (3 SEEDS)")
    print("================================================================================\n")

    unsw_path = os.path.join(project_dir, "data", "nf_unsw_nb15_v2", "NF-UNSW-NB15-v2.csv")
    res_dir = os.path.join(project_dir, "results")

    df_unsw = pd.read_csv(unsw_path)
    drop_cols = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR']
    df_unsw = df_unsw.drop(columns=[c for c in drop_cols if c in df_unsw.columns])

    label_cols = ['Label', 'Attack']
    feature_cols = [c for c in df_unsw.columns if c not in label_cols]
    y_attack = df_unsw['Attack'].values

    seeds = [42, 43, 44]
    perturb_levels = [0.25, 0.50, 0.75]
    contam_levels = [0.05, 0.08]

    records = []

    for seed in seeds:
        np.random.seed(seed)
        torch.manual_seed(seed)

        idx_b = np.where(y_attack == 'Benign')[0]
        np.random.shuffle(idx_b)

        tr_b = idx_b[:100000]
        v_a = idx_b[100000:110000]
        v_b = idx_b[110000:120000]
        t_b = idx_b[120000:140000]

        X_raw = df_unsw[feature_cols].values.astype(np.float32)
        scaler = NetFlowScaler()
        scaler.fit(X_raw[tr_b])
        X_n = scaler.transform(X_raw)

        dae = DenoisingAutoencoder(in_dim=len(feature_cols), latent_dim=16, hidden_dim=32, noise_factor=0.1)
        opt = torch.optim.Adam(dae.parameters(), lr=1e-3)
        crit = nn.MSELoss()
        loader = torch.utils.data.DataLoader(torch.tensor(X_n[tr_b], dtype=torch.float32), batch_size=256, shuffle=True)

        dae.train()
        for _ in range(15):
            for b in loader:
                opt.zero_grad()
                l = crit(dae(b), b)
                l.backward()
                opt.step()

        dae.eval()
        with torch.no_grad():
            r_va = dae(torch.tensor(X_n[v_a], dtype=torch.float32)).numpy()
            r_vb = dae(torch.tensor(X_n[v_b], dtype=torch.float32)).numpy()
            r_tb = dae(torch.tensor(X_n[t_b], dtype=torch.float32)).numpy()

        sre_calc = SRECalculator(percentile_cap=99.9)
        sre_calc.fit_benign_variances(X_n[v_a], r_va)
        val_b_sre = sre_calc.compute_sre(X_n[v_b], r_vb)

        mad = MADThreshold(k=7.0)
        mad.fit(val_b_sre)
        tau_base = mad.threshold_
        hard_cap_val = 2.0 * tau_base

        test_b_sre = sre_calc.compute_sre(X_n[t_b], r_tb)

        # DoS attack flows
        dos_idx = np.where(y_attack == 'DoS')[0]
        X_dos_orig = X_n[dos_idx]

        for p_val in perturb_levels:
            # SYNTHETIC PERTURBATION: Scale features toward benign median (0.0 in z-space) by p_val
            X_dos_perturbed = X_dos_orig * (1.0 - p_val)

            with torch.no_grad():
                dos_p_recon = dae(torch.tensor(X_dos_perturbed, dtype=torch.float32)).numpy()
            dos_p_sre = sre_calc.compute_sre(X_dos_perturbed, dos_p_recon)

            for c_val in contam_levels:
                n_total = 20000
                n_att = int(n_total * c_val)
                n_ben = n_total - n_att

                b_tiled = np.tile(test_b_sre, int(np.ceil(n_ben / len(test_b_sre))))[:n_ben]
                a_tiled = np.tile(dos_p_sre, int(np.ceil(n_att / len(dos_p_sre))))[:n_att]

                ev_stream = np.zeros(n_total)
                ev_labels = np.zeros(n_total)
                att_idx_ev = np.random.choice(n_total, size=n_att, replace=False)
                ev_labels[att_idx_ev] = 1

                bp, ap = 0, 0
                for i_ev in range(n_total):
                    if ev_labels[i_ev] == 1:
                        ev_stream[i_ev] = a_tiled[ap]
                        ap += 1
                    else:
                        ev_stream[i_ev] = b_tiled[bp]
                        bp += 1

                th_stat, th_ng, th_gt, th_cap = tau_base, tau_base, tau_base, tau_base

                dm_ng = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
                dm_ng.fit_baseline(val_b_sre)
                dm_gt = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
                dm_gt.fit_baseline(val_b_sre)
                dm_cap = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
                dm_cap.fit_baseline(val_b_sre)

                sg_gt = SafetyGate(max_anomaly_ratio=0.09, beta=0.2, cooldown_flows=500)
                sg_cap = SafetyGate(max_anomaly_ratio=0.09, beta=0.2, cooldown_flows=500, hard_max_threshold=hard_cap_val)

                p_stat, p_ng, p_gt, p_cap = [], [], [], []
                step_ev = 200

                for i_ev in range(0, n_total, step_ev):
                    sub_ev = ev_stream[i_ev : i_ev + step_ev]
                    p_stat.extend((sub_ev > th_stat).astype(int))
                    p_ng.extend((sub_ev > th_ng).astype(int))
                    p_gt.extend((sub_ev > th_gt).astype(int))
                    p_cap.extend((sub_ev > th_cap).astype(int))

                    # NoGate
                    dm_ng.add_samples(sub_ev)
                    if dm_ng.detect_drift()[0]:
                        mad_cand = MADThreshold(k=7.0)
                        mad_cand.fit(np.array(dm_ng.buffer_))
                        th_ng = (1.0 - 0.2) * th_ng + 0.2 * mad_cand.threshold_

                    # Gated
                    dm_gt.add_samples(sub_ev)
                    if dm_gt.detect_drift()[0]:
                        mad_cand = MADThreshold(k=7.0)
                        mad_cand.fit(np.array(dm_gt.buffer_))
                        app, n_th, _, _ = sg_gt.evaluate_adaptation(th_gt, mad_cand.threshold_, dm_gt.buffer_, current_flow_idx=i_ev)
                        if app:
                            th_gt = n_th

                    # Capped Gated
                    dm_cap.add_samples(sub_ev)
                    if dm_cap.detect_drift()[0]:
                        mad_cand = MADThreshold(k=7.0)
                        mad_cand.fit(np.array(dm_cap.buffer_))
                        app_c, n_th_c, _, _ = sg_cap.evaluate_adaptation(th_cap, mad_cand.threshold_, dm_cap.buffer_, current_flow_idx=i_ev)
                        if app_c:
                            th_cap = n_th_c

                att_m = (ev_labels == 1)
                ben_m = (ev_labels == 0)

                p_stat, p_ng, p_gt, p_cap = np.array(p_stat), np.array(p_ng), np.array(p_gt), np.array(p_cap)

                records.append({
                    'Seed': seed,
                    'Synthetic_Perturbation': f"{int(p_val*100)}%",
                    'Contamination': f"{int(c_val*100)}%",
                    'Static_Recall': float(np.mean(p_stat[att_m])),
                    'NoGate_Recall': float(np.mean(p_ng[att_m])),
                    'Gated_Recall': float(np.mean(p_gt[att_m])),
                    'CappedGated_Recall': float(np.mean(p_cap[att_m])),
                    'Static_FPR': float(np.mean(p_stat[ben_m])),
                    'Gated_FPR': float(np.mean(p_gt[ben_m])),
                    'Final_NoGate_Tau': round(th_ng, 4),
                    'Final_CappedGated_Tau': round(th_cap, 4)
                })

    df_synth = pd.DataFrame(records)
    df_synth.to_csv(os.path.join(res_dir, "synthetic_perturbed_evasion_results.csv"), index=False)

    print("--- SYNTHETIC PERTURBED EVASION SUMMARY (MEAN Across 3 Seeds) ---")
    synth_summary = df_synth.groupby(['Synthetic_Perturbation', 'Contamination'])[['Static_Recall', 'NoGate_Recall', 'Gated_Recall', 'CappedGated_Recall', 'Static_FPR', 'Gated_FPR', 'Final_NoGate_Tau', 'Final_CappedGated_Tau']].mean().reset_index()
    print(synth_summary.to_string(index=False))

if __name__ == "__main__":
    run_synthetic_evasion()
