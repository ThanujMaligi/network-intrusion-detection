import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add parent directory to sys.path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.insert(0, project_dir)

from src.preprocessing.scaler import NetFlowScaler
from src.models.dae_model import DenoisingAutoencoder
from src.models.sre_calculator import SRECalculator
from src.threshold.mad_threshold import MADThreshold
from src.drift.ks_drift import DriftMonitor
from src.threshold.safety_gate import SafetyGate

def run_verification():
    unsw_path = os.path.join(project_dir, "data", "nf_unsw_nb15_v2", "NF-UNSW-NB15-v2.csv")
    ids2018_path = os.path.join(project_dir, "data", "nf_cse_cic_ids2018_v2", "NF-CSE-CIC-IDS2018-v2.csv")
    drift_res_dir = os.path.join(project_dir, "results", "drift")
    os.makedirs(drift_res_dir, exist_ok=True)

    print("================================================================================")
    print("STAGE 2 RIGOROUS VERIFICATION (POINTS 1 - 6 ACROSS 3 SEEDS)")
    print("================================================================================\n")

    drop_cols = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR']
    df_unsw = pd.read_csv(unsw_path)
    df_unsw = df_unsw.drop(columns=[c for c in drop_cols if c in df_unsw.columns])
    label_cols = ['Label', 'Attack']
    feature_cols = [c for c in df_unsw.columns if c not in label_cols]
    y_unsw_attack = df_unsw['Attack'].values

    seeds = [42, 43, 44]

    # Containers for verification data
    e2_decision_logs = []
    e2_summary_records = []
    e1b_records = []
    e4_records = []
    check23_records = []

    # Store trajectories for plotting (seed 42)
    e1b_trajectories = {}
    e4_trajectories = {}

    for seed in seeds:
        print(f"\n=================== RUNNING VERIFICATION SEED {seed} ===================")
        np.random.seed(seed)
        torch.manual_seed(seed)

        idx_benign_unsw = np.where(y_unsw_attack == 'Benign')[0]
        np.random.shuffle(idx_benign_unsw)

        train_b_idx = idx_benign_unsw[:100000]
        val_a_idx = idx_benign_unsw[100000:110000]
        val_b_idx = idx_benign_unsw[110000:120000]
        test_b_idx = idx_benign_unsw[120000:140000]

        X_unsw_all = df_unsw[feature_cols].values.astype(np.float32)
        scaler = NetFlowScaler()
        scaler.fit(X_unsw_all[train_b_idx])
        X_unsw_norm = scaler.transform(X_unsw_all)

        X_tr = X_unsw_norm[train_b_idx]
        X_val_a = X_unsw_norm[val_a_idx]
        X_val_b = X_unsw_norm[val_b_idx]

        dae = DenoisingAutoencoder(in_dim=len(feature_cols), latent_dim=16, hidden_dim=32, noise_factor=0.1)
        opt = torch.optim.Adam(dae.parameters(), lr=1e-3)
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

        sre_calc = SRECalculator(percentile_cap=99.9)
        sre_calc.fit_benign_variances(X_val_a, val_a_recon)
        val_b_sre = sre_calc.compute_sre(X_val_b, val_b_recon)

        mad = MADThreshold(k=7.0)
        mad.fit(val_b_sre)
        base_th = mad.threshold_

        # ---------------------------------------------------------------------
        # POINT 1 & 2: E2 DECISION LOG & NO-OP AUDIT (5% vs 10% CONTAMINATION)
        # ---------------------------------------------------------------------
        dos_idx = np.where(y_unsw_attack == 'DoS')[0]
        X_dos = X_unsw_norm[dos_idx]
        with torch.no_grad():
            dos_recon = dae(torch.tensor(X_dos, dtype=torch.float32)).numpy()
        dos_sre = sre_calc.compute_sre(X_dos, dos_recon)

        with torch.no_grad():
            unsw_test_b_recon = dae(torch.tensor(X_unsw_norm[test_b_idx], dtype=torch.float32)).numpy()
        unsw_test_b_sre = sre_calc.compute_sre(X_unsw_norm[test_b_idx], unsw_test_b_recon)

        for contam in [0.05, 0.10, 0.25, 0.40]:
            n_tot = 10000
            n_att = int(n_tot * contam)
            n_ben = n_tot - n_att

            b_sub = unsw_test_b_sre[:n_ben]
            a_sub = dos_sre[:n_att]

            mixed_sre = np.zeros(n_tot)
            mixed_lbl = np.zeros(n_tot)
            att_indices = np.random.choice(n_tot, size=n_att, replace=False)
            mixed_lbl[att_indices] = 1

            bp = 0
            ap = 0
            for idx_m in range(n_tot):
                if mixed_lbl[idx_m] == 1:
                    mixed_sre[idx_m] = a_sub[ap]
                    ap += 1
                else:
                    mixed_sre[idx_m] = b_sub[bp]
                    bp += 1

            dm = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
            dm.fit_baseline(val_b_sre)
            sg = SafetyGate(max_anomaly_ratio=0.09, max_threshold_delta=0.50, beta=0.2, cooldown_flows=500)

            curr_th_gated = base_th
            curr_th_nogate = base_th

            step = 100
            approved_count = 0
            window_idx = 0

            gated_history = []

            for i_e2 in range(0, n_tot, step):
                window_idx += 1
                sub_sre = mixed_sre[i_e2 : i_e2 + step]

                dm.add_samples(sub_sre)
                is_drift, p_val, ks_stat = dm.detect_drift()

                # Actual window anomaly ratio computed from SRE scores only (no labels)
                win_anomaly_ratio = float(np.mean(np.array(dm.buffer_) > curr_th_gated)) if len(dm.buffer_) > 0 else 0.0

                if is_drift:
                    mad_cand = MADThreshold(k=7.0)
                    mad_cand.fit(dm.buffer_)
                    c_th = mad_cand.threshold_

                    approved, new_th, reason = sg.evaluate_adaptation(curr_th_gated, c_th, dm.buffer_, current_flow_idx=i_e2)
                    if approved:
                        approved_count += 1
                        curr_th_gated = new_th

                    if seed == 42 and contam in [0.05, 0.10]:
                        e2_decision_logs.append({
                            'Seed': seed, 'Contamination': f"{int(contam*100)}%",
                            'Window_Index': window_idx, 'Flow_Index': i_e2,
                            'KS_p_val': p_val, 'KS_D_stat': ks_stat,
                            'SRE_Window_Anomaly_Ratio': round(win_anomaly_ratio, 4),
                            'Decision': 'APPROVED' if approved else 'REJECTED',
                            'Reason': reason,
                            'Current_Threshold': round(curr_th_gated, 4)
                        })

                gated_history.append(curr_th_gated)

            e2_summary_records.append({
                'Seed': seed, 'Contamination': contam,
                'Approved_Updates': approved_count,
                'Initial_Threshold': round(base_th, 4),
                'Final_Gated_Threshold': round(curr_th_gated, 4)
            })

        # ---------------------------------------------------------------------
        # POINT 4: E1b GRADED BENIGN SHIFT EXPERIMENT
        # ---------------------------------------------------------------------
        print(f"Seed {seed}: Running E1b Graded Benign Shift Experiment...")

        # Load 50,000 IDS2018 benign flows
        df_ids = pd.read_csv(ids2018_path, nrows=100000)
        df_ids = df_ids.drop(columns=[c for c in drop_cols if c in df_ids.columns])
        mask_ids_b = (df_ids['Attack'] == 'Benign') if 'Attack' in df_ids.columns else (df_ids['Label'] == 0)
        df_ids_b = df_ids[mask_ids_b].head(50000)

        X_ids_raw = np.nan_to_num(df_ids_b[feature_cols].values.astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6).astype(np.float32)
        X_ids_norm = scaler.transform(X_ids_raw)
        with torch.no_grad():
            ids_b_recon = dae(torch.tensor(X_ids_norm, dtype=torch.float32)).numpy()
        ids_b_sre = sre_calc.compute_sre(X_ids_norm, ids_b_recon)

        shift_shares = [0.05, 0.10, 0.25]

        for share in shift_shares:
            n_st = 20000
            n_ids = int(n_st * share)
            n_unsw = n_st - n_ids

            b_unsw_stream = unsw_test_b_sre[:n_unsw]
            b_ids_stream = ids_b_sre[:n_ids]

            graded_stream = np.hstack([b_unsw_stream, b_ids_stream])
            np.random.shuffle(graded_stream)

            # Evaluate Static, Gated Adaptive, No-Gate Adaptive
            th_stat = base_th
            th_gated = base_th
            th_nogate = base_th

            dm_g = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
            dm_g.fit_baseline(val_b_sre)

            dm_ng = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
            dm_ng.fit_baseline(val_b_sre)

            sg_e1b = SafetyGate(max_anomaly_ratio=0.09, max_threshold_delta=0.50, beta=0.2, cooldown_flows=500)

            p_stat, p_gated, p_nogate = [], [], []
            gated_traj_e1b = []

            step = 100
            app_cnt = 0
            rej_cnt = 0

            for i_1b in range(0, len(graded_stream), step):
                sub_s = graded_stream[i_1b : i_1b + step]
                p_stat.extend((sub_s > th_stat).astype(int))
                p_gated.extend((sub_s > th_gated).astype(int))
                p_nogate.extend((sub_s > th_nogate).astype(int))

                # Gated update
                dm_g.add_samples(sub_s)
                is_d, _, _ = dm_g.detect_drift()
                if is_d:
                    mad_c = MADThreshold(k=7.0)
                    mad_c.fit(dm_g.buffer_)
                    app, n_th, _ = sg_e1b.evaluate_adaptation(th_gated, mad_c.threshold_, dm_g.buffer_, current_flow_idx=i_1b)
                    if app:
                        app_cnt += 1
                        th_gated = n_th
                    else:
                        rej_cnt += 1

                # NoGate update
                dm_ng.add_samples(sub_s)
                is_d_ng, _, _ = dm_ng.detect_drift()
                if is_d_ng:
                    mad_ng = MADThreshold(k=7.0)
                    mad_ng.fit(dm_ng.buffer_)
                    th_nogate = (1.0 - 0.2) * th_nogate + 0.2 * mad_ng.threshold_

                gated_traj_e1b.append(th_gated)

            if seed == 42:
                e1b_trajectories[share] = gated_traj_e1b

            e1b_records.append({
                'Seed': seed, 'IDS2018_Share': f"{int(share*100)}%",
                'Static_FPR': float(np.mean(p_stat)),
                'Gated_FPR': float(np.mean(p_gated)),
                'NoGate_FPR': float(np.mean(p_nogate)),
                'Approvals': app_cnt, 'Rejections': rej_cnt,
                'Final_Gated_Threshold': round(th_gated, 4),
                'Final_NoGate_Threshold': round(th_nogate, 4)
            })

        # ---------------------------------------------------------------------
        # POINT 5: E4 SLOW-BOIL ATTACKER EXPERIMENT (200k FLOWS SUSTAINED)
        # ---------------------------------------------------------------------
        print(f"Seed {seed}: Running E4 Slow-Boil Attacker Experiment (200k flows)...")
        contam_slow_levels = [0.03, 0.05, 0.08]
        n_slow_total = 200000
        hard_cap_val = 2.0 * base_th # tau <= 2 x tau_base (4.1044)

        for c_level in contam_slow_levels:
            n_att_slow = int(n_slow_total * c_level)
            n_ben_slow = n_slow_total - n_att_slow

            # Tile benign and attack SREs to 200k length
            b_tiled = np.tile(unsw_test_b_sre, int(np.ceil(n_ben_slow / len(unsw_test_b_sre))))[:n_ben_slow]
            a_tiled = np.tile(dos_sre, int(np.ceil(n_att_slow / len(dos_sre))))[:n_att_slow]

            slow_stream = np.zeros(n_slow_total)
            slow_labels = np.zeros(n_slow_total)

            att_idx_slow = np.random.choice(n_slow_total, size=n_att_slow, replace=False)
            slow_labels[att_idx_slow] = 1

            bp = 0
            ap = 0
            for i_s in range(n_slow_total):
                if slow_labels[i_s] == 1:
                    slow_stream[i_s] = a_tiled[ap]
                    ap += 1
                else:
                    slow_stream[i_s] = b_tiled[bp]
                    bp += 1

            # Systems: Static, No-Gate, Gated (No Cap), Gated + Hard Cap (tau <= 2x tau_base)
            th_stat = base_th
            th_ng = base_th
            th_gt = base_th
            th_cap = base_th

            dm_ng_s = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
            dm_ng_s.fit_baseline(val_b_sre)

            dm_gt_s = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
            dm_gt_s.fit_baseline(val_b_sre)

            dm_cap_s = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
            dm_cap_s.fit_baseline(val_b_sre)

            sg_gt = SafetyGate(max_anomaly_ratio=0.09, max_threshold_delta=0.50, beta=0.2, cooldown_flows=500)
            sg_cap = SafetyGate(max_anomaly_ratio=0.09, max_threshold_delta=0.50, beta=0.2, cooldown_flows=500, hard_max_threshold=hard_cap_val)

            preds_stat_e4, preds_ng_e4, preds_gt_e4, preds_cap_e4 = [], [], [], []
            cap_traj_e4 = []

            step_e4 = 500
            for i_e4 in range(0, n_slow_total, step_e4):
                sub_e4 = slow_stream[i_e4 : i_e4 + step_e4]

                preds_stat_e4.extend((sub_e4 > th_stat).astype(int))
                preds_ng_e4.extend((sub_e4 > th_ng).astype(int))
                preds_gt_e4.extend((sub_e4 > th_gt).astype(int))
                preds_cap_e4.extend((sub_e4 > th_cap).astype(int))

                # NoGate update
                dm_ng_s.add_samples(sub_e4)
                is_d_ng, _, _ = dm_ng_s.detect_drift()
                if is_d_ng:
                    mad_ng = MADThreshold(k=7.0)
                    mad_ng.fit(dm_ng_s.buffer_)
                    th_ng = (1.0 - 0.2) * th_ng + 0.2 * mad_ng.threshold_

                # Gated update (No Cap)
                dm_gt_s.add_samples(sub_e4)
                is_d_gt, _, _ = dm_gt_s.detect_drift()
                if is_d_gt:
                    mad_gt = MADThreshold(k=7.0)
                    mad_gt.fit(dm_gt_s.buffer_)
                    app_g, n_th_g, _ = sg_gt.evaluate_adaptation(th_gt, mad_gt.threshold_, dm_gt_s.buffer_, current_flow_idx=i_e4)
                    if app_g:
                        th_gt = n_th_g

                # Gated update (WITH Hard Cap tau <= 2x tau_base)
                dm_cap_s.add_samples(sub_e4)
                is_d_cap, _, _ = dm_cap_s.detect_drift()
                if is_d_cap:
                    mad_cap = MADThreshold(k=7.0)
                    mad_cap.fit(dm_cap_s.buffer_)
                    app_c, n_th_c, _ = sg_cap.evaluate_adaptation(th_cap, mad_cap.threshold_, dm_cap_s.buffer_, current_flow_idx=i_e4)
                    if app_c:
                        th_cap = n_th_c

                cap_traj_e4.append(th_cap)

            if seed == 42:
                e4_trajectories[c_level] = cap_traj_e4

            ben_m_e4 = (slow_labels == 0)
            att_m_e4 = (slow_labels == 1)

            preds_stat_e4 = np.array(preds_stat_e4)
            preds_ng_e4 = np.array(preds_ng_e4)
            preds_gt_e4 = np.array(preds_gt_e4)
            preds_cap_e4 = np.array(preds_cap_e4)

            e4_records.append({
                'Seed': seed, 'Contamination': f"{int(c_level*100)}%",
                'Static_Recall': float(np.mean(preds_stat_e4[att_m_e4])),
                'NoGate_Recall': float(np.mean(preds_ng_e4[att_m_e4])),
                'Gated_Recall': float(np.mean(preds_gt_e4[att_m_e4])),
                'CappedGated_Recall': float(np.mean(preds_cap_e4[att_m_e4])),
                'Static_FPR': float(np.mean(preds_stat_e4[ben_m_e4])),
                'Gated_FPR': float(np.mean(preds_gt_e4[ben_m_e4])),
                'CappedGated_FPR': float(np.mean(preds_cap_e4[ben_m_e4])),
                'Final_NoGate_Threshold': round(th_ng, 4),
                'Final_Gated_Threshold': round(th_gt, 4),
                'Final_CappedGated_Threshold': round(th_cap, 4)
            })

        # ---------------------------------------------------------------------
        # POINT 6: CHECK 2 & CHECK 3 SCENARIO JUSTIFICATION DEMO
        # ---------------------------------------------------------------------
        print(f"Seed {seed}: Evaluating Check 2 & Check 3 Justification Scenarios...")
        # Scenario 1: Extreme Burst Spike (100 noisy flows with SRE = 50.0) -> Triggers Check 2 (> 50% delta)
        burst_sre = np.random.normal(loc=50.0, scale=5.0, size=100)
        sg_check2 = SafetyGate(max_anomaly_ratio=0.50, max_threshold_delta=0.50, beta=0.2, cooldown_flows=0)
        app_c2, _, r_c2 = sg_check2.evaluate_adaptation(base_th, 50.0, burst_sre, current_flow_idx=1000)

        # Scenario 2: High Variance Noise Buffer (std = 15.0 >> 3x base_th) -> Triggers Check 3
        volatile_sre = np.random.normal(loc=3.0, scale=15.0, size=500)
        sg_check3 = SafetyGate(max_anomaly_ratio=0.50, max_threshold_delta=50.0, beta=0.2, cooldown_flows=0)
        app_c3, _, r_c3 = sg_check3.evaluate_adaptation(base_th, 4.0, volatile_sre, current_flow_idx=1000)

        check23_records.append({
            'Seed': seed,
            'Check2_Triggered_On_Burst': not app_c2,
            'Check2_Reason': r_c2,
            'Check3_Triggered_On_Volatile': not app_c3,
            'Check3_Reason': r_c3
        })

    # Export CSVs
    df_e2_logs = pd.DataFrame(e2_decision_logs)
    df_e2_logs.to_csv(os.path.join(drift_res_dir, "e2_decision_logs.csv"), index=False)

    df_e2_sum = pd.DataFrame(e2_summary_records)
    df_e2_sum.to_csv(os.path.join(drift_res_dir, "e2_summary_records.csv"), index=False)

    df_e1b = pd.DataFrame(e1b_records)
    df_e1b.to_csv(os.path.join(drift_res_dir, "e1b_graded_shift_results.csv"), index=False)

    df_e4 = pd.DataFrame(e4_records)
    df_e4.to_csv(os.path.join(drift_res_dir, "e4_slow_boil_results.csv"), index=False)

    df_check23 = pd.DataFrame(check23_records)
    df_check23.to_csv(os.path.join(drift_res_dir, "check23_justification_results.csv"), index=False)

    print(f"\nSaved all verification CSVs to {drift_res_dir}/")

    # Generate Plot 4: E1b Graded Benign Shift Threshold Trajectory
    plt.figure(figsize=(8, 5))
    for share, traj in e1b_trajectories.items():
        plt.plot(np.arange(len(traj)) * 100, traj, label=f"IDS2018 Share {int(share*100)}%")
    plt.axhline(y=base_th, color='black', linestyle='--', label=f'Static Base Threshold ({base_th:.2f})')
    plt.title('E1b: Graded Benign Shift Threshold Trajectory Over Time')
    plt.xlabel('Processed Flow Index')
    plt.ylabel('Threshold Value (T_adapt)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(drift_res_dir, "e1b_graded_shift_trajectory.png"), dpi=300)
    plt.close()

    # Generate Plot 5: E4 Slow-Boil Threshold Trajectory (No Cap vs Hard Cap)
    plt.figure(figsize=(8, 5))
    for clevel, traj in e4_trajectories.items():
        plt.plot(np.arange(len(traj)) * 500, traj, label=f"Sustained Contam {int(clevel*100)}% (Capped)")
    plt.axhline(y=hard_cap_val, color='purple', linestyle=':', label=f'Hard Cap Ceiling (2x Base = {hard_cap_val:.2f})')
    plt.axhline(y=base_th, color='black', linestyle='--', label=f'Static Base Threshold ({base_th:.2f})')
    plt.title('E4: Slow-Boil Attacker Threshold Trajectory (Sustained 200k Flows)')
    plt.xlabel('Processed Flow Index')
    plt.ylabel('Threshold Value (T_adapt)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(drift_res_dir, "e4_slow_boil_trajectory.png"), dpi=300)
    plt.close()

    print("\n" + "="*100)
    print("VERIFICATION COMPLETE SUMMARY")
    print("="*100)
    print("\nE2 Decision Log Sample (First 5 Log Rows for 5% vs 10% Contamination):")
    print(df_e2_logs[['Contamination', 'Window_Index', 'Flow_Index', 'SRE_Window_Anomaly_Ratio', 'Decision', 'Reason']].head(10).to_string())

    print("\nE1b Graded Benign Shift Results (Mean across seeds):")
    e1b_summary = df_e1b.groupby('IDS2018_Share')[['Static_FPR', 'Gated_FPR', 'NoGate_FPR', 'Approvals', 'Rejections']].mean().reset_index()
    print(e1b_summary.to_string())

    print("\nE4 Slow-Boil Attacker Results (200k Flows, Mean across seeds):")
    e4_summary = df_e4.groupby('Contamination')[['Static_Recall', 'NoGate_Recall', 'Gated_Recall', 'CappedGated_Recall', 'Final_NoGate_Threshold', 'Final_CappedGated_Threshold']].mean().reset_index()
    print(e4_summary.to_string())

if __name__ == "__main__":
    run_verification()
