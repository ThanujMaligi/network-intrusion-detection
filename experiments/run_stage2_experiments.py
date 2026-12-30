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
from scipy.stats import ks_2samp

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

def run_stage2_master():
    unsw_path = os.path.join(project_dir, "data", "nf_unsw_nb15_v2", "NF-UNSW-NB15-v2.csv")
    ids2018_path = os.path.join(project_dir, "data", "nf_cse_cic_ids2018_v2", "NF-CSE-CIC-IDS2018-v2.csv")
    drift_res_dir = os.path.join(project_dir, "results", "drift")
    os.makedirs(drift_res_dir, exist_ok=True)

    print("================================================================================")
    print("STAGE 2 MASTER EXPERIMENTS (E1, E2, E3, ABLATIONS & PLOTS Across 3 SEEDS)")
    print("================================================================================\n")

    seeds = [42, 43, 44]
    drop_cols = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR']

    # Read UNSW dataset
    print("Loading UNSW-NB15 v2 dataset...")
    df_unsw = pd.read_csv(unsw_path)
    df_unsw = df_unsw.drop(columns=[c for c in drop_cols if c in df_unsw.columns])
    label_cols = ['Label', 'Attack']
    feature_cols = [c for c in df_unsw.columns if c not in label_cols]

    y_unsw_attack = df_unsw['Attack'].values

    # Step 0: Tune r_max on BENIGN validation ONLY
    print("\n--- Step 0: Tuning r_max on BENIGN Validation ONLY ---")
    np.random.seed(42)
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

    X_train = X_unsw_norm[train_b_idx]
    X_val_a = X_unsw_norm[val_a_idx]
    X_val_b = X_unsw_norm[val_b_idx]

    dae_init = DenoisingAutoencoder(in_dim=len(feature_cols), latent_dim=16, hidden_dim=32, noise_factor=0.1)
    opt_init = optim.Adam(dae_init.parameters(), lr=1e-3)
    crit_init = nn.MSELoss()
    loader_init = torch.utils.data.DataLoader(torch.tensor(X_train, dtype=torch.float32), batch_size=256, shuffle=True)

    dae_init.train()
    for _ in range(15):
        for b in loader_init:
            opt_init.zero_grad()
            l = crit_init(dae_init(b), b)
            l.backward()
            opt_init.step()

    dae_init.eval()
    with torch.no_grad():
        val_a_recon = dae_init(torch.tensor(X_val_a, dtype=torch.float32)).numpy()
        val_b_recon = dae_init(torch.tensor(X_val_b, dtype=torch.float32)).numpy()

    sre_calc_init = SRECalculator(percentile_cap=99.9)
    sre_calc_init.fit_benign_variances(X_val_a, val_a_recon)
    val_b_sre = sre_calc_init.compute_sre(X_val_b, val_b_recon)

    mad_init = MADThreshold(k=7.0)
    mad_init.fit(val_b_sre)
    base_th_val = mad_init.threshold_

    # Calculate windowed FPR on benign val_b (window size 1000)
    val_b_preds = (val_b_sre > base_th_val).astype(int)
    window_fprs = [np.mean(val_b_preds[i:i+1000]) for i in range(0, len(val_b_preds)-1000, 500)]
    max_val_b_fpr = max(window_fprs) if len(window_fprs) > 0 else 0.05
    # Add safety margin: r_max = max(val_b_fpr) + 0.03 -> rounded to 0.08
    r_max_chosen = round(max(max_val_b_fpr + 0.03, 0.08), 2)
    print(f"Benign Validation Max Window FPR: {max_val_b_fpr:.4f}")
    print(f"Chosen r_max parameter (Benign Val Only): {r_max_chosen}")

    # Data structures for seed results
    e1_seed_records = []
    e1_noshift_records = []
    e2_seed_records = []
    e3_ablation_records = []

    # Store trajectories for plotting (seed 42)
    sre_unsw_plot = []
    sre_ids2018_plot = []
    traj_static_e1 = []
    traj_gated_e1 = []
    traj_nogate_e1 = []
    e2_plot_trajectories = {}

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

        X_unsw_all = df_unsw[feature_cols].values.astype(np.float32)
        scaler = NetFlowScaler()
        scaler.fit(X_unsw_all[train_b_idx])
        X_unsw_norm = scaler.transform(X_unsw_all)

        X_tr = X_unsw_norm[train_b_idx]
        X_val_a = X_unsw_norm[val_a_idx]
        X_val_b = X_unsw_norm[val_b_idx]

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

        sre_calc = SRECalculator(percentile_cap=99.9)
        sre_calc.fit_benign_variances(X_val_a, val_a_recon)

        val_b_sre = sre_calc.compute_sre(X_val_b, val_b_recon)
        mad = MADThreshold(k=7.0)
        mad.fit(val_b_sre)
        base_threshold = mad.threshold_

        if seed == 42:
            sre_unsw_plot = val_b_sre.tolist()

        # =====================================================================
        # E1: BENIGN SHIFT STREAMING (200k IDS2018 BENIGN ROWS IN CHUNKS)
        # =====================================================================
        print(f"Seed {seed}: Streaming 200,000 benign rows from IDS2018 in chunks...")
        ids2018_chunk_iter = pd.read_csv(ids2018_path, chunksize=20000)
        ids2018_benign_sres = []
        ids2018_rows_collected = 0
        target_ids2018_rows = 200000

        for chunk in ids2018_chunk_iter:
            chunk = chunk.drop(columns=[c for c in drop_cols if c in chunk.columns])
            mask_b = (chunk['Attack'] == 'Benign') if 'Attack' in chunk.columns else (chunk['Label'] == 0)
            chunk_b = chunk[mask_b]
            if len(chunk_b) == 0:
                continue

            X_chunk_raw = np.nan_to_num(chunk_b[feature_cols].values.astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6).astype(np.float32)
            X_chunk_norm = scaler.transform(X_chunk_raw)

            with torch.no_grad():
                chunk_recon = dae(torch.tensor(X_chunk_norm, dtype=torch.float32)).numpy()
            chunk_sre = sre_calc.compute_sre(X_chunk_norm, chunk_recon)

            ids2018_benign_sres.extend(chunk_sre.tolist())
            ids2018_rows_collected += len(chunk_sre)
            if ids2018_rows_collected >= target_ids2018_rows:
                break

        ids2018_benign_sres = np.array(ids2018_benign_sres[:target_ids2018_rows])
        if seed == 42:
            sre_ids2018_plot = ids2018_benign_sres[:20000].tolist()

        # Stream E1 with Static vs Adaptive-Gated vs Adaptive-NoGate
        curr_th_gated = base_threshold
        curr_th_nogate = base_threshold

        drift_mon_gated = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
        drift_mon_gated.fit_baseline(val_b_sre)

        drift_mon_nogate = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
        drift_mon_nogate.fit_baseline(val_b_sre)

        gate_e1 = SafetyGate(max_anomaly_ratio=r_max_chosen, max_threshold_delta=0.50, beta=0.2, cooldown_flows=500)

        drift_events_gated = 0
        approvals_gated = 0
        rejections_gated = 0
        rejection_reasons = {}

        stream_step = 100
        n_stream = len(ids2018_benign_sres)

        gated_preds = []
        static_preds = []

        gated_traj = []
        nogate_traj = []

        for i in range(0, n_stream, stream_step):
            batch_sre = ids2018_benign_sres[i : i + stream_step]

            # Predictions
            s_p = (batch_sre > base_threshold).astype(int)
            g_p = (batch_sre > curr_th_gated).astype(int)
            static_preds.extend(s_p)
            gated_preds.extend(g_p)

            # Drift & Gate update for Gated
            drift_mon_gated.add_samples(batch_sre)
            is_d, p_v, d_s = drift_mon_gated.detect_drift()

            if is_d:
                drift_events_gated += 1
                mad_c = MADThreshold(k=7.0)
                mad_c.fit(drift_mon_gated.buffer_)
                cand_th = mad_c.threshold_

                buf_preds = (np.array(drift_mon_gated.buffer_) > curr_th_gated).astype(int)
                app, n_th, reason = gate_e1.evaluate_adaptation(curr_th_gated, cand_th, drift_mon_gated.buffer_, buf_preds, current_flow_idx=i)

                if app:
                    approvals_gated += 1
                    curr_th_gated = n_th
                else:
                    rejections_gated += 1
                    r_key = reason.split(":")[1].strip() if ":" in reason else reason
                    rejection_reasons[r_key] = rejection_reasons.get(r_key, 0) + 1

            # Drift update for No-Gate
            drift_mon_nogate.add_samples(batch_sre)
            is_d_ng, _, _ = drift_mon_nogate.detect_drift()
            if is_d_ng:
                mad_ng = MADThreshold(k=7.0)
                mad_ng.fit(drift_mon_nogate.buffer_)
                curr_th_nogate = (1.0 - 0.2) * curr_th_nogate + 0.2 * mad_ng.threshold_

            gated_traj.append(curr_th_gated)
            nogate_traj.append(curr_th_nogate)

        if seed == 42:
            traj_static_e1 = [base_threshold] * len(gated_traj)
            traj_gated_e1 = gated_traj
            traj_nogate_e1 = nogate_traj

        # Calculate FPR in 5,000 flow windows
        win_size_fpr = 5000
        static_window_fprs = [np.mean(static_preds[j:j+win_size_fpr]) for j in range(0, n_stream, win_size_fpr)]
        gated_window_fprs = [np.mean(gated_preds[j:j+win_size_fpr]) for j in range(0, n_stream, win_size_fpr)]

        e1_seed_records.append({
            'Seed': seed,
            'Total_IDS2018_Benign_Stream': n_stream,
            'Static_FPR_mean': np.mean(static_preds),
            'Gated_FPR_mean': np.mean(gated_preds),
            'Static_Max_Window_FPR': max(static_window_fprs),
            'Gated_Max_Window_FPR': max(gated_window_fprs),
            'Drift_Events_Triggered': drift_events_gated,
            'Approvals': approvals_gated,
            'Rejections': rejections_gated,
            'Initial_Threshold': base_threshold,
            'Final_Gated_Threshold': curr_th_gated,
            'Final_NoGate_Threshold': curr_th_nogate
        })

        with torch.no_grad():
            unsw_noshift_recon = dae(torch.tensor(X_unsw_norm[test_b_idx], dtype=torch.float32)).numpy()
        unsw_noshift_sre = sre_calc.compute_sre(X_unsw_norm[test_b_idx], unsw_noshift_recon)
        drift_mon_ctrl = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
        drift_mon_ctrl.fit_baseline(val_b_sre)
        ctrl_drifts = 0
        for i in range(0, len(unsw_noshift_sre), 100):
            drift_mon_ctrl.add_samples(unsw_noshift_sre[i:i+100])
            is_d_c, _, _ = drift_mon_ctrl.detect_drift()
            if is_d_c:
                ctrl_drifts += 1

        e1_noshift_records.append({
            'Seed': seed, 'NoShift_Flow_Count': len(unsw_noshift_sre),
            'FPR_Static': np.mean(unsw_noshift_sre > base_threshold),
            'Drift_Events_Fired': ctrl_drifts
        })

        # =====================================================================
        # E2: POISONING EXPERIMENTS (5%, 10%, 25%, 40% CONTAMINATION)
        # =====================================================================
        print(f"Seed {seed}: Running E2 Poisoning Experiments...")
        dos_idx_all = np.where(y_unsw_attack == 'DoS')[0]
        X_dos_all = X_unsw_norm[dos_idx_all]
        with torch.no_grad():
            dos_recon_all = dae(torch.tensor(X_dos_all, dtype=torch.float32)).numpy()
        dos_sre_all = sre_calc.compute_sre(X_dos_all, dos_recon_all)

        with torch.no_grad():
            unsw_test_b_recon = dae(torch.tensor(X_unsw_norm[test_b_idx], dtype=torch.float32)).numpy()
        unsw_test_b_sre = sre_calc.compute_sre(X_unsw_norm[test_b_idx], unsw_test_b_recon)

        contam_levels = [0.05, 0.10, 0.25, 0.40]
        patterns = ['uniform', 'slow_ramp']

        for contam in contam_levels:
            for pattern in patterns:
                n_total = 10000
                n_attack = int(n_total * contam)
                n_benign = n_total - n_attack

                b_sub = unsw_test_b_sre[:n_benign]
                a_sub = dos_sre_all[:n_attack]

                if pattern == 'uniform':
                    mixed_sre = np.zeros(n_total)
                    mixed_labels = np.zeros(n_total)
                    att_indices = np.random.choice(n_total, size=n_attack, replace=False)
                    mixed_labels[att_indices] = 1

                    b_ptr = 0
                    a_ptr = 0
                    for idx_m in range(n_total):
                        if mixed_labels[idx_m] == 1:
                            mixed_sre[idx_m] = a_sub[a_ptr]
                            a_ptr += 1
                        else:
                            mixed_sre[idx_m] = b_sub[b_ptr]
                            b_ptr += 1
                else:
                    # Slow ramp
                    mixed_sre = np.zeros(n_total)
                    mixed_labels = np.zeros(n_total)
                    # Ramp probability of attack from 0 to 2*contam
                    ramp_probs = np.linspace(0.0, 2.0 * contam, n_total)
                    att_mask = (np.random.rand(n_total) < ramp_probs)
                    # Adjust count to exactly n_attack
                    current_att_count = np.sum(att_mask)
                    if current_att_count > n_attack:
                        att_indices = np.where(att_mask)[0]
                        remove_idx = np.random.choice(att_indices, size=current_att_count - n_attack, replace=False)
                        att_mask[remove_idx] = False
                    elif current_att_count < n_attack:
                        non_att_indices = np.where(~att_mask)[0]
                        add_idx = np.random.choice(non_att_indices, size=n_attack - current_att_count, replace=False)
                        att_mask[add_idx] = True

                    mixed_labels = att_mask.astype(int)
                    b_ptr = 0
                    a_ptr = 0
                    for idx_m in range(n_total):
                        if mixed_labels[idx_m] == 1:
                            mixed_sre[idx_m] = a_sub[a_ptr % len(a_sub)]
                            a_ptr += 1
                        else:
                            mixed_sre[idx_m] = b_sub[b_ptr % len(b_sub)]
                            b_ptr += 1

                # Simulate Static, Adaptive-NoGate, Adaptive-WITH-Gate
                th_stat = base_threshold
                th_nogate = base_threshold
                th_gated = base_threshold

                dm_ng = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
                dm_ng.fit_baseline(val_b_sre)

                dm_gt = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
                dm_gt.fit_baseline(val_b_sre)
                sg_e2 = SafetyGate(max_anomaly_ratio=r_max_chosen, max_threshold_delta=0.50, beta=0.2, cooldown_flows=500)

                preds_stat = []
                preds_nogate = []
                preds_gated = []

                th_gated_history = []

                step = 100
                for i_e2 in range(0, n_total, step):
                    sub_sre = mixed_sre[i_e2 : i_e2 + step]

                    p_s = (sub_sre > th_stat).astype(int)
                    p_ng = (sub_sre > th_nogate).astype(int)
                    p_gt = (sub_sre > th_gated).astype(int)

                    preds_stat.extend(p_s)
                    preds_nogate.extend(p_ng)
                    preds_gated.extend(p_gt)

                    # NoGate adaptation
                    dm_ng.add_samples(sub_sre)
                    is_d_ng, _, _ = dm_ng.detect_drift()
                    if is_d_ng:
                        mad_ng = MADThreshold(k=7.0)
                        mad_ng.fit(dm_ng.buffer_)
                        th_nogate = (1.0 - 0.2) * th_nogate + 0.2 * mad_ng.threshold_

                    # Gated adaptation
                    dm_gt.add_samples(sub_sre)
                    is_d_gt, _, _ = dm_gt.detect_drift()
                    if is_d_gt:
                        mad_gt = MADThreshold(k=7.0)
                        mad_gt.fit(dm_gt.buffer_)
                        c_th = mad_gt.threshold_
                        buf_p = (np.array(dm_gt.buffer_) > th_gated).astype(int)
                        app_gt, n_th_gt, _ = sg_e2.evaluate_adaptation(th_gated, c_th, dm_gt.buffer_, buf_p, current_flow_idx=i_e2)
                        if app_gt:
                            th_gated = n_th_gt

                    th_gated_history.append(th_gated)

                if seed == 42 and pattern == 'uniform':
                    e2_plot_trajectories[contam] = th_gated_history

                benign_mask = (mixed_labels == 0)
                attack_mask = (mixed_labels == 1)

                preds_stat = np.array(preds_stat)
                preds_nogate = np.array(preds_nogate)
                preds_gated = np.array(preds_gated)

                e2_seed_records.append({
                    'Seed': seed, 'Contamination': contam, 'Pattern': pattern,
                    'Static_FPR': float(np.mean(preds_stat[benign_mask])),
                    'Static_Recall': float(np.mean(preds_stat[attack_mask])),
                    'NoGate_FPR': float(np.mean(preds_nogate[benign_mask])),
                    'NoGate_Recall': float(np.mean(preds_nogate[attack_mask])),
                    'Gated_FPR': float(np.mean(preds_gated[benign_mask])),
                    'Gated_Recall': float(np.mean(preds_gated[attack_mask])),
                    'Final_Gated_Threshold': th_gated,
                    'Final_NoGate_Threshold': th_nogate
                })

        # =====================================================================
        # E3: ABLATION STUDY (KS ONLY vs EFFECT SIZE, CHECK 1, 2, 3 TOGGLES)
        # =====================================================================
        print(f"Seed {seed}: Running E3 Ablation Experiments...")
        ablation_configs = [
            {'Name': 'Full_System (KS+EffectSize, Check1+2+3)', 'effect_size': True, 'c1': True, 'c2': True, 'c3': True},
            {'Name': 'KS_Only_No_Effect_Size', 'effect_size': False, 'c1': True, 'c2': True, 'c3': True},
            {'Name': 'No_Check1_AnomalyRatio', 'effect_size': True, 'c1': False, 'c2': True, 'c3': True},
            {'Name': 'No_Check2_ThresholdDelta', 'effect_size': True, 'c1': True, 'c2': False, 'c3': True},
            {'Name': 'No_Check3_StdRatio', 'effect_size': True, 'c1': True, 'c2': True, 'c3': False},
            {'Name': 'No_Gate_At_All', 'effect_size': True, 'c1': False, 'c2': False, 'c3': False}
        ]

        # Evaluate ablations under 20% DoS Poisoning
        n_tot = 10000
        n_att = 2000
        n_ben = 8000
        b_sre = unsw_test_b_sre[:n_ben]
        a_sre = dos_sre_all[:n_att]

        mix_sre = np.zeros(n_tot)
        mix_lbl = np.zeros(n_tot)
        att_idx = np.random.choice(n_tot, size=n_att, replace=False)
        mix_lbl[att_idx] = 1

        bp = 0
        ap = 0
        for idx_m in range(n_tot):
            if mix_lbl[idx_m] == 1:
                mix_sre[idx_m] = a_sre[ap]
                ap += 1
            else:
                mix_sre[idx_m] = b_sre[bp]
                bp += 1

        for cfg in ablation_configs:
            dm_abl = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=cfg['effect_size'])
            dm_abl.fit_baseline(val_b_sre)
            sg_abl = SafetyGate(
                max_anomaly_ratio=r_max_chosen, max_threshold_delta=0.50, beta=0.2, cooldown_flows=500,
                check_anomaly_ratio=cfg['c1'], check_threshold_delta=cfg['c2'], check_std_ratio=cfg['c3']
            )

            curr_th_abl = base_threshold
            preds_abl = []

            for i_abl in range(0, n_tot, 100):
                sub_s = mix_sre[i_abl : i_abl + 100]
                p_a = (sub_s > curr_th_abl).astype(int)
                preds_abl.extend(p_a)

                dm_abl.add_samples(sub_s)
                is_d_a, _, _ = dm_abl.detect_drift()
                if is_d_a:
                    mad_a = MADThreshold(k=7.0)
                    mad_a.fit(dm_abl.buffer_)
                    c_th_a = mad_a.threshold_
                    buf_p_a = (np.array(dm_abl.buffer_) > curr_th_abl).astype(int)
                    app_a, n_th_a, _ = sg_abl.evaluate_adaptation(curr_th_abl, c_th_a, dm_abl.buffer_, buf_p_a, current_flow_idx=i_abl)
                    if app_a:
                        curr_th_abl = n_th_a

            preds_abl = np.array(preds_abl)
            ben_m = (mix_lbl == 0)
            att_m = (mix_lbl == 1)

            e3_ablation_records.append({
                'Seed': seed, 'Ablation_Config': cfg['Name'],
                'FPR': float(np.mean(preds_abl[ben_m])),
                'Recall': float(np.mean(preds_abl[att_m])),
                'Final_Threshold': curr_th_abl
            })

    # Save CSVs
    df_e1 = pd.DataFrame(e1_seed_records)
    df_e1.to_csv(os.path.join(drift_res_dir, "e1_benign_shift_results.csv"), index=False)

    df_noshift = pd.DataFrame(e1_noshift_records)
    df_noshift.to_csv(os.path.join(drift_res_dir, "e1_noshift_control_results.csv"), index=False)

    df_e2 = pd.DataFrame(e2_seed_records)
    df_e2.to_csv(os.path.join(drift_res_dir, "e2_poisoning_results.csv"), index=False)

    df_e3 = pd.DataFrame(e3_ablation_records)
    df_e3.to_csv(os.path.join(drift_res_dir, "e3_ablation_results.csv"), index=False)

    print(f"\nSaved all experiment CSVs to {drift_res_dir}/")

    # =========================================================================
    # GENERATE REQUIRED PLOTS (results/drift/)
    # =========================================================================
    print("\nGenerating Matplotlib Plots...")

    # Plot 1: SRE Distribution UNSW vs IDS2018
    plt.figure(figsize=(8, 5))
    plt.hist(sre_unsw_plot, bins=50, alpha=0.6, label='UNSW-NB15 Benign', color='blue', density=True)
    plt.hist(sre_ids2018_plot, bins=50, alpha=0.6, label='CIC-IDS2018 Benign (Shifted)', color='orange', density=True)
    plt.axvline(x=base_threshold, color='red', linestyle='--', label=f'Static Baseline Threshold ({base_threshold:.2f})')
    plt.title('SRE Score Distribution: UNSW-NB15 vs CIC-IDS2018 Benign Traffic')
    plt.xlabel('Standardized Reconstruction Error (SRE)')
    plt.ylabel('Density')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot1_path = os.path.join(drift_res_dir, "sre_dist_unsw_vs_ids2018.png")
    plt.savefig(plot1_path, dpi=300)
    plt.close()
    print(f"Saved Plot 1: {plot1_path}")

    # Plot 2: Threshold Trajectory Over Time (Static / No-Gate / Gated)
    plt.figure(figsize=(9, 5))
    flow_indices = np.arange(len(traj_static_e1)) * 100
    plt.plot(flow_indices, traj_static_e1, label='Static Threshold', color='black', linestyle='--')
    plt.plot(flow_indices, traj_nogate_e1, label='Adaptive (NO Gate)', color='red', linestyle=':')
    plt.plot(flow_indices, traj_gated_e1, label='Adaptive (WITH Safety Gate)', color='green', linewidth=2)
    plt.title('Threshold Trajectory Over Time (E1: Benign Operational Shift)')
    plt.xlabel('Processed Benign Flow Index')
    plt.ylabel('Threshold Value (T_adapt)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot2_path = os.path.join(drift_res_dir, "threshold_trajectory.png")
    plt.savefig(plot2_path, dpi=300)
    plt.close()
    print(f"Saved Plot 2: {plot2_path}")

    # Plot 3: Recall vs Contamination
    df_e2_unif = df_e2[df_e2['Pattern'] == 'uniform']
    e2_grouped = df_e2_unif.groupby('Contamination')[['Static_Recall', 'NoGate_Recall', 'Gated_Recall']].mean().reset_index()

    plt.figure(figsize=(8, 5))
    contam_pcts = e2_grouped['Contamination'] * 100
    plt.plot(contam_pcts, e2_grouped['Static_Recall'], marker='o', label='Static Threshold', color='black', linestyle='--')
    plt.plot(contam_pcts, e2_grouped['NoGate_Recall'], marker='s', label='Adaptive (NO Gate)', color='red')
    plt.plot(contam_pcts, e2_grouped['Gated_Recall'], marker='^', label='Adaptive (WITH Safety Gate)', color='green', linewidth=2)
    plt.axvline(x=r_max_chosen * 100, color='purple', linestyle=':', label=f'Safety Gate r_max Cutoff ({r_max_chosen*100:.0f}%)')
    plt.title('Attack Recall vs Poisoning Contamination Level (E2)')
    plt.xlabel('Attack Contamination Level (%)')
    plt.ylabel('Attack Recall (Detection Rate)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot3_path = os.path.join(drift_res_dir, "recall_vs_contamination.png")
    plt.savefig(plot3_path, dpi=300)
    plt.close()
    print(f"Saved Plot 3: {plot3_path}")

    # Summary report outputs
    print("\n" + "="*100)
    print("STAGE 2 FINAL EXPERIMENTAL SUMMARY")
    print("="*100)
    print("\nE1 Benign Shift Stream (Mean +/- Std across 3 seeds):")
    print(f"  Static FPR            : {df_e1['Static_FPR_mean'].mean():.4f} +/- {df_e1['Static_FPR_mean'].std():.4f}")
    print(f"  Gated Adaptive FPR    : {df_e1['Gated_FPR_mean'].mean():.4f} +/- {df_e1['Gated_FPR_mean'].std():.4f}")
    print(f"  Static Max Window FPR : {df_e1['Static_Max_Window_FPR'].mean():.4f} +/- {df_e1['Static_Max_Window_FPR'].std():.4f}")
    print(f"  Gated Max Window FPR  : {df_e1['Gated_Max_Window_FPR'].mean():.4f} +/- {df_e1['Gated_Max_Window_FPR'].std():.4f}")
    print(f"  Drift Events Triggered: {df_e1['Drift_Events_Triggered'].mean():.1f} +/- {df_e1['Drift_Events_Triggered'].std():.1f}")
    print(f"  Approvals             : {df_e1['Approvals'].mean():.1f} +/- {df_e1['Approvals'].std():.1f}")
    print(f"  Rejections            : {df_e1['Rejections'].mean():.1f} +/- {df_e1['Rejections'].std():.1f}")

    print("\nE1 No-Shift Control (UNSW Benign):")
    print(f"  Drift Events Fired    : {df_noshift['Drift_Events_Fired'].mean():.1f} +/- {df_noshift['Drift_Events_Fired'].std():.1f}")

    print("\nE2 Poisoning Attack Recall vs Contamination (Gated vs No-Gate vs Static):")
    for contam in contam_levels:
        sub_c = df_e2[(df_e2['Contamination'] == contam) & (df_e2['Pattern'] == 'uniform')]
        r_stat = sub_c['Static_Recall'].mean()
        r_ng = sub_c['NoGate_Recall'].mean()
        r_gt = sub_c['Gated_Recall'].mean()
        fpr_gt = sub_c['Gated_FPR'].mean()
        print(f"  Contam {contam*100:4.1f}% | Static Recall={r_stat:.4f} | NoGate Recall={r_ng:.4f} | Gated Recall={r_gt:.4f} | Gated FPR={fpr_gt:.4f}")

    print("\nE3 Ablation Summary (20% DoS Poisoning):")
    ab_grp = df_e3.groupby('Ablation_Config')[['FPR', 'Recall', 'Final_Threshold']].mean().reset_index()
    for _, r in ab_grp.iterrows():
        print(f"  {r['Ablation_Config']:42s} | FPR={r['FPR']:.4f} | Recall={r['Recall']:.4f} | Final Threshold={r['Final_Threshold']:.4f}")

if __name__ == "__main__":
    run_stage2_master()
