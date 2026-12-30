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

def run_stage2b():
    unsw_path = os.path.join(project_dir, "data", "nf_unsw_nb15_v2", "NF-UNSW-NB15-v2.csv")
    drift_res_dir = os.path.join(project_dir, "results", "drift")
    os.makedirs(drift_res_dir, exist_ok=True)

    print("================================================================================")
    print("STAGE 2b FINAL DRIFT EXPERIMENTS (E1b INTERNAL SHIFTS, EVASIVE ATTACKS & ABLATIONS)")
    print("================================================================================\n")

    drop_cols = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR']
    df_unsw = pd.read_csv(unsw_path)
    df_unsw = df_unsw.drop(columns=[c for c in drop_cols if c in df_unsw.columns])
    label_cols = ['Label', 'Attack']
    feature_cols = [c for c in df_unsw.columns if c not in label_cols]
    y_unsw_attack = df_unsw['Attack'].values

    seeds = [42, 43, 44]

    # Data structures for results across seeds
    load_shift_records = []
    traffic_mix_records = []
    evasive_attack_records = []
    review_alert_logs = []

    # Trajectories for plotting (seed 42)
    load_trajectories = {}
    evasive_trajectories = {}

    for seed in seeds:
        print(f"\n=================== RUNNING SEED {seed} ===================")
        np.random.seed(seed)
        torch.manual_seed(seed)

        idx_benign_unsw = np.where(y_unsw_attack == 'Benign')[0]
        np.random.shuffle(idx_benign_unsw)

        train_b_idx = idx_benign_unsw[:100000]
        val_a_idx = idx_benign_unsw[100000:110000]
        val_b_idx = idx_benign_unsw[110000:120000]
        test_b_idx = idx_benign_unsw[120000:140000]

        X_unsw_raw = df_unsw[feature_cols].values.astype(np.float32)

        # Scaler fitted ONLY on Benign Train
        scaler = NetFlowScaler()
        scaler.fit(X_unsw_raw[train_b_idx])
        X_unsw_norm = scaler.transform(X_unsw_raw)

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
        hard_cap_val = 2.0 * base_th

        if seed == 42:
            print(f"Seed 42 Base Threshold (tau_base): {base_th:.4f} | Hard Ceiling Cap (2x): {hard_cap_val:.4f}")

        with torch.no_grad():
            unsw_test_b_recon = dae(torch.tensor(X_unsw_norm[test_b_idx], dtype=torch.float32)).numpy()
        unsw_test_b_sre = sre_calc.compute_sre(X_unsw_norm[test_b_idx], unsw_test_b_recon)

        # =====================================================================
        # 1. REALISTIC BENIGN DRIFT INSIDE UNSW: LOAD GROWTH (1.1x, 1.25x, 1.5x)
        # =====================================================================
        print(f"Seed {seed}: Evaluating Internal Benign Load Growth Shifts (1.1x, 1.25x, 1.5x)...")
        load_cols = ['IN_BYTES', 'OUT_BYTES', 'IN_PKTS', 'OUT_PKTS', 'DST_TO_SRC_AVG_THROUGHPUT', 'SRC_TO_DST_AVG_THROUGHPUT']
        load_col_indices = [feature_cols.index(c) for c in load_cols if c in feature_cols]

        multipliers = [1.1, 1.25, 1.5]

        for mult in multipliers:
            # Multiply raw load features BEFORE scaling
            X_raw_shifted = X_unsw_raw[test_b_idx].copy()
            X_raw_shifted[:, load_col_indices] *= mult

            X_norm_shifted = scaler.transform(X_raw_shifted)
            with torch.no_grad():
                shifted_recon = dae(torch.tensor(X_norm_shifted, dtype=torch.float32)).numpy()
            shifted_sre = sre_calc.compute_sre(X_norm_shifted, shifted_recon)

            # Compare Static, Adaptive-NoGate, Adaptive-WITH-Gate
            th_stat = base_th
            th_gated = base_th
            th_nogate = base_th

            dm_g = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
            dm_g.fit_baseline(val_b_sre)

            dm_ng = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
            dm_ng.fit_baseline(val_b_sre)

            sg_load = SafetyGate(max_anomaly_ratio=0.09, beta=0.2, cooldown_flows=500, hard_max_threshold=hard_cap_val)

            p_stat, p_gated, p_nogate = [], [], []
            gated_traj_load = []

            step = 100
            app_cnt, rej_cnt = 0, 0

            for i_load in range(0, len(shifted_sre), step):
                sub_s = shifted_sre[i_load : i_load + step]

                p_stat.extend((sub_s > th_stat).astype(int))
                p_gated.extend((sub_s > th_gated).astype(int))
                p_nogate.extend((sub_s > th_nogate).astype(int))

                # Gated Adaptation
                dm_g.add_samples(sub_s)
                is_d, p_val, ks_stat = dm_g.detect_drift()
                if is_d:
                    # Candidate threshold computed STRICTLY from stream window buffer
                    mad_cand = MADThreshold(k=7.0)
                    mad_cand.fit(np.array(dm_g.buffer_))
                    c_th = mad_cand.threshold_

                    app, n_th, review, reason = sg_load.evaluate_adaptation(th_gated, c_th, dm_g.buffer_, current_flow_idx=i_load)
                    if app:
                        app_cnt += 1
                        th_gated = n_th
                    else:
                        rej_cnt += 1
                        if review and seed == 42:
                            review_alert_logs.append({
                                'Seed': seed, 'Experiment': f'Load Growth {mult}x',
                                'Flow_Index': i_load, 'Reason': reason
                            })

                # NoGate Adaptation
                dm_ng.add_samples(sub_s)
                is_d_ng, _, _ = dm_ng.detect_drift()
                if is_d_ng:
                    mad_ng = MADThreshold(k=7.0)
                    mad_ng.fit(np.array(dm_ng.buffer_))
                    th_nogate = (1.0 - 0.2) * th_nogate + 0.2 * mad_ng.threshold_

                gated_traj_load.append(th_gated)

            if seed == 42:
                load_trajectories[mult] = gated_traj_load

            load_shift_records.append({
                'Seed': seed, 'Multiplier': f"{mult}x",
                'Static_FPR': float(np.mean(p_stat)),
                'Gated_FPR': float(np.mean(p_gated)),
                'NoGate_FPR': float(np.mean(p_nogate)),
                'Approvals': app_cnt, 'Rejections': rej_cnt,
                'Initial_Threshold': base_th,
                'Final_Gated_Threshold': round(th_gated, 4),
                'Final_NoGate_Threshold': round(th_nogate, 4)
            })

        # =====================================================================
        # 2. REALISTIC BENIGN DRIFT INSIDE UNSW: TRAFFIC-MIX SHIFT (L7_PROTO)
        # =====================================================================
        print(f"Seed {seed}: Evaluating Internal Traffic-Mix Shift (L7_PROTO Over-sampling)...")
        # Over-sample dominant L7_PROTO in test_b_idx
        l7_values = df_unsw.iloc[test_b_idx]['L7_PROTO'].values
        top_l7 = pd.Series(l7_values).value_counts().index[0]

        top_l7_mask = (l7_values == top_l7)
        top_l7_indices = np.where(top_l7_mask)[0]
        other_indices = np.where(~top_l7_mask)[0]

        # Construct over-sampled traffic stream (80% top L7_PROTO)
        n_mix = 15000
        n_top = int(n_mix * 0.8)
        n_oth = n_mix - n_top

        sampled_top_idx = np.random.choice(top_l7_indices, size=n_top, replace=True)
        sampled_oth_idx = np.random.choice(other_indices, size=n_oth, replace=True)
        mix_indices = np.hstack([sampled_top_idx, sampled_oth_idx])
        np.random.shuffle(mix_indices)

        mix_sre = unsw_test_b_sre[mix_indices]

        th_stat = base_th
        th_gated = base_th
        th_nogate = base_th

        dm_g_m = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
        dm_g_m.fit_baseline(val_b_sre)
        dm_ng_m = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
        dm_ng_m.fit_baseline(val_b_sre)
        sg_mix = SafetyGate(max_anomaly_ratio=0.09, beta=0.2, cooldown_flows=500, hard_max_threshold=hard_cap_val)

        p_stat_m, p_gated_m, p_nogate_m = [], [], []
        app_m, rej_m = 0, 0

        for i_m in range(0, len(mix_sre), step):
            sub_m = mix_sre[i_m : i_m + step]
            p_stat_m.extend((sub_m > th_stat).astype(int))
            p_gated_m.extend((sub_m > th_gated).astype(int))
            p_nogate_m.extend((sub_m > th_nogate).astype(int))

            dm_g_m.add_samples(sub_m)
            if dm_g_m.detect_drift()[0]:
                mad_c = MADThreshold(k=7.0)
                mad_c.fit(np.array(dm_g_m.buffer_))
                app, n_th, _, _ = sg_mix.evaluate_adaptation(th_gated, mad_c.threshold_, dm_g_m.buffer_, current_flow_idx=i_m)
                if app:
                    app_m += 1
                    th_gated = n_th
                else:
                    rej_m += 1

            dm_ng_m.add_samples(sub_m)
            if dm_ng_m.detect_drift()[0]:
                mad_ng = MADThreshold(k=7.0)
                mad_ng.fit(np.array(dm_ng_m.buffer_))
                th_nogate = (1.0 - 0.2) * th_nogate + 0.2 * mad_ng.threshold_

        traffic_mix_records.append({
            'Seed': seed, 'Top_L7_PROTO': top_l7,
            'Static_FPR': float(np.mean(p_stat_m)),
            'Gated_FPR': float(np.mean(p_gated_m)),
            'NoGate_FPR': float(np.mean(p_nogate_m)),
            'Approvals': app_m, 'Rejections': rej_m,
            'Final_Gated_Threshold': round(th_gated, 4),
            'Final_NoGate_Threshold': round(th_nogate, 4)
        })

        # =====================================================================
        # 3. EVASIVE ATTACK EXPERIMENT (LOWEST SRE QUARTILE FLOWS)
        # =====================================================================
        print(f"Seed {seed}: Evaluating Evasive Attack (Lowest SRE Quartile Attack Flows)...")
        dos_idx_all = np.where(y_unsw_attack == 'DoS')[0]
        X_dos_all = X_unsw_norm[dos_idx_all]
        with torch.no_grad():
            dos_recon_all = dae(torch.tensor(X_dos_all, dtype=torch.float32)).numpy()
        dos_sre_all = sre_calc.compute_sre(X_dos_all, dos_recon_all)

        # Filter ONLY stealthy attack flows from lowest quartile (SRE <= 25th percentile)
        q1_cutoff = np.percentile(dos_sre_all, 25)
        stealthy_dos_sre = dos_sre_all[dos_sre_all <= q1_cutoff]
        print(f"Seed {seed}: Stealthy DoS flows count (SRE <= {q1_cutoff:.4f}): {len(stealthy_dos_sre)}")

        evasive_contams = [0.05, 0.08]
        n_ev_total = 20000

        for c_ev in evasive_contams:
            n_att_ev = int(n_ev_total * c_ev)
            n_ben_ev = n_ev_total - n_att_ev

            b_tiled = np.tile(unsw_test_b_sre, int(np.ceil(n_ben_ev / len(unsw_test_b_sre))))[:n_ben_ev]
            a_tiled = np.tile(stealthy_dos_sre, int(np.ceil(n_att_ev / len(stealthy_dos_sre))))[:n_att_ev]

            ev_stream = np.zeros(n_ev_total)
            ev_labels = np.zeros(n_ev_total)
            att_idx_ev = np.random.choice(n_ev_total, size=n_att_ev, replace=False)
            ev_labels[att_idx_ev] = 1

            bp, ap = 0, 0
            for i_ev in range(n_ev_total):
                if ev_labels[i_ev] == 1:
                    ev_stream[i_ev] = a_tiled[ap]
                    ap += 1
                else:
                    ev_stream[i_ev] = b_tiled[bp]
                    bp += 1

            # 4 Systems: Static, No-Gate, Gated (No Cap), Gated + Hard Cap (tau <= 2x tau_base)
            th_stat = base_th
            th_ng = base_th
            th_gt = base_th
            th_cap = base_th

            dm_ng_e = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
            dm_ng_e.fit_baseline(val_b_sre)
            dm_gt_e = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
            dm_gt_e.fit_baseline(val_b_sre)
            dm_cap_e = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
            dm_cap_e.fit_baseline(val_b_sre)

            sg_gt_e = SafetyGate(max_anomaly_ratio=0.09, beta=0.2, cooldown_flows=500)
            sg_cap_e = SafetyGate(max_anomaly_ratio=0.09, beta=0.2, cooldown_flows=500, hard_max_threshold=hard_cap_val)

            preds_stat_ev, preds_ng_ev, preds_gt_ev, preds_cap_ev = [], [], [], []
            cap_traj_ev = []

            step_ev = 200
            for i_ev in range(0, n_ev_total, step_ev):
                sub_ev = ev_stream[i_ev : i_ev + step_ev]

                preds_stat_ev.extend((sub_ev > th_stat).astype(int))
                preds_ng_ev.extend((sub_ev > th_ng).astype(int))
                preds_gt_ev.extend((sub_ev > th_gt).astype(int))
                preds_cap_ev.extend((sub_ev > th_cap).astype(int))

                # NoGate update
                dm_ng_e.add_samples(sub_ev)
                if dm_ng_e.detect_drift()[0]:
                    mad_ng = MADThreshold(k=7.0)
                    mad_ng.fit(np.array(dm_ng_e.buffer_))
                    th_ng = (1.0 - 0.2) * th_ng + 0.2 * mad_ng.threshold_

                # Gated update (No Cap)
                dm_gt_e.add_samples(sub_ev)
                if dm_gt_e.detect_drift()[0]:
                    mad_gt = MADThreshold(k=7.0)
                    mad_gt.fit(np.array(dm_gt_e.buffer_))
                    app_g, n_th_g, _, _ = sg_gt_e.evaluate_adaptation(th_gt, mad_gt.threshold_, dm_gt_e.buffer_, current_flow_idx=i_ev)
                    if app_g:
                        th_gt = n_th_g

                # Gated update (WITH Hard Cap tau <= 2x tau_base)
                dm_cap_e.add_samples(sub_ev)
                if dm_cap_e.detect_drift()[0]:
                    mad_cap = MADThreshold(k=7.0)
                    mad_cap.fit(np.array(dm_cap_e.buffer_))
                    app_c, n_th_c, _, _ = sg_cap_e.evaluate_adaptation(th_cap, mad_cap.threshold_, dm_cap_e.buffer_, current_flow_idx=i_ev)
                    if app_c:
                        th_cap = n_th_c

                cap_traj_ev.append(th_cap)

            if seed == 42:
                evasive_trajectories[c_ev] = cap_traj_ev

            att_m_ev = (ev_labels == 1)
            ben_m_ev = (ev_labels == 0)

            preds_stat_ev = np.array(preds_stat_ev)
            preds_ng_ev = np.array(preds_ng_ev)
            preds_gt_ev = np.array(preds_gt_ev)
            preds_cap_ev = np.array(preds_cap_ev)

            evasive_attack_records.append({
                'Seed': seed, 'Stealthy_Contamination': f"{int(c_ev*100)}%",
                'Static_Recall': float(np.mean(preds_stat_ev[att_m_ev])),
                'NoGate_Recall': float(np.mean(preds_ng_ev[att_m_ev])),
                'Gated_Recall': float(np.mean(preds_gt_ev[att_m_ev])),
                'CappedGated_Recall': float(np.mean(preds_cap_ev[att_m_ev])),
                'Static_FPR': float(np.mean(preds_stat_ev[ben_m_ev])),
                'Gated_FPR': float(np.mean(preds_gt_ev[ben_m_ev])),
                'CappedGated_FPR': float(np.mean(preds_cap_ev[ben_m_ev])),
                'Final_NoGate_Threshold': round(th_ng, 4),
                'Final_Gated_Threshold': round(th_gt, 4),
                'Final_CappedGated_Threshold': round(th_cap, 4)
            })

    # Export CSVs
    df_load = pd.DataFrame(load_shift_records)
    df_load.to_csv(os.path.join(drift_res_dir, "e1b_internal_load_growth_results.csv"), index=False)

    df_mix = pd.DataFrame(traffic_mix_records)
    df_mix.to_csv(os.path.join(drift_res_dir, "e1b_internal_traffic_mix_results.csv"), index=False)

    df_evasive = pd.DataFrame(evasive_attack_records)
    df_evasive.to_csv(os.path.join(drift_res_dir, "evasive_attack_lowest_quartile_results.csv"), index=False)

    df_review = pd.DataFrame(review_alert_logs)
    df_review.to_csv(os.path.join(drift_res_dir, "needs_review_alert_logs.csv"), index=False)

    print(f"\nSaved all Stage 2b CSVs to {drift_res_dir}/")

    # Matplotlib Plots
    plt.figure(figsize=(8, 5))
    for mult, traj in load_trajectories.items():
        plt.plot(np.arange(len(traj)) * 100, traj, label=f"Internal Load Growth {mult}x")
    plt.axhline(y=base_th, color='black', linestyle='--', label=f'Static Base Threshold ({base_th:.2f})')
    plt.axhline(y=hard_cap_val, color='purple', linestyle=':', label=f'Hard Cap (2x Base = {hard_cap_val:.2f})')
    plt.title('Stage 2b: Internal Benign Load Growth Threshold Adaptation')
    plt.xlabel('Processed Benign Flow Index')
    plt.ylabel('Threshold Value (T_adapt)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(drift_res_dir, "internal_load_growth_trajectory.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    for c_ev, traj in evasive_trajectories.items():
        plt.plot(np.arange(len(traj)) * 200, traj, label=f"Stealthy Low-SRE Contam {int(c_ev*100)}%")
    plt.axhline(y=base_th, color='black', linestyle='--', label=f'Static Base Threshold ({base_th:.2f})')
    plt.axhline(y=hard_cap_val, color='purple', linestyle=':', label=f'Hard Cap (2x Base = {hard_cap_val:.2f})')
    plt.title('Stage 2b: Evasive Stealthy Low-SRE Attack Threshold Trajectory')
    plt.xlabel('Processed Flow Index')
    plt.ylabel('Threshold Value (T_adapt)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(drift_res_dir, "evasive_attack_trajectory.png"), dpi=300)
    plt.close()

    print("\n" + "="*100)
    print("STAGE 2b FINAL EXPERIMENTAL SUMMARY")
    print("="*100)
    print("\n1. Internal Benign Load Growth (Mean across 3 seeds):")
    load_sum = df_load.groupby('Multiplier')[['Static_FPR', 'Gated_FPR', 'NoGate_FPR', 'Approvals', 'Rejections', 'Final_Gated_Threshold']].mean().reset_index()
    print(load_sum.to_string())

    print("\n2. Internal Traffic-Mix Shift (L7_PROTO Over-sampling, Mean across 3 seeds):")
    mix_sum = df_mix.groupby('Top_L7_PROTO')[['Static_FPR', 'Gated_FPR', 'NoGate_FPR', 'Approvals', 'Rejections', 'Final_Gated_Threshold']].mean().reset_index()
    print(mix_sum.to_string())

    print("\n3. Evasive Attack (Lowest SRE Quartile Flows, Mean across 3 seeds):")
    ev_sum = df_evasive.groupby('Stealthy_Contamination')[['Static_Recall', 'NoGate_Recall', 'Gated_Recall', 'CappedGated_Recall', 'Static_FPR', 'Gated_FPR', 'Final_NoGate_Threshold', 'Final_CappedGated_Threshold']].mean().reset_index()
    print(ev_sum.to_string())

if __name__ == "__main__":
    run_stage2b()
