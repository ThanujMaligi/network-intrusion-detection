import os
import sys
import copy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_dir)

from src.preprocessing.data_loader import DEFAULT_FEATURE_COLS
from src.preprocessing.scaler import NetFlowScaler
from src.models.dae_model import DenoisingAutoencoder
from src.models.sre_calculator import SRECalculator
from src.models.baselines import PlainAutoencoder, IsolationForestBaseline
from src.threshold.mad_threshold import MADThreshold
from src.drift.ks_drift import DriftMonitor
from src.threshold.safety_gate import SafetyGate


def train_dae_fast(X_tr_n, X_va_n, seed, max_epochs=30, batch_size=2048, lr=2e-3, patience=5):
    np.random.seed(seed)
    torch.manual_seed(seed)
    dae = DenoisingAutoencoder(in_dim=41, hidden_dims=[32, 16], latent_dim=8, noise_factor=0.15)
    opt = torch.optim.Adam(dae.parameters(), lr=lr)
    crit = nn.MSELoss()
    t_tr = torch.tensor(X_tr_n, dtype=torch.float32)
    t_va = torch.tensor(X_va_n, dtype=torch.float32)

    best_val, best_w, pat = float("inf"), None, 0
    for ep in range(max_epochs):
        dae.train()
        perm = torch.randperm(len(t_tr))
        for i in range(0, len(t_tr), batch_size):
            bx = t_tr[perm[i : i + batch_size]]
            opt.zero_grad()
            loss = crit(dae(bx), bx)
            loss.backward()
            opt.step()
        dae.eval()
        with torch.no_grad():
            vl = crit(dae(t_va), t_va).item()
        if vl < best_val - 1e-6:
            best_val = vl
            best_w = copy.deepcopy(dae.state_dict())
            pat = 0
        else:
            pat += 1
            if pat >= patience:
                break
    if best_w is not None:
        dae.load_state_dict(best_w)
    dae.eval()
    return dae


def train_plain_ae_fast(X_tr_n, seed, max_epochs=15, batch_size=2048, lr=2e-3):
    np.random.seed(seed)
    torch.manual_seed(seed)
    pae = PlainAutoencoder(in_dim=41, hidden_dims=[32, 16], latent_dim=8)
    opt = torch.optim.Adam(pae.parameters(), lr=lr)
    crit = nn.MSELoss()
    t_tr = torch.tensor(X_tr_n, dtype=torch.float32)
    pae.train()
    for _ in range(max_epochs):
        perm = torch.randperm(len(t_tr))
        for i in range(0, len(t_tr), batch_size):
            bx = t_tr[perm[i : i + batch_size]]
            opt.zero_grad()
            loss = crit(pae(bx), bx)
            loss.backward()
            opt.step()
    pae.eval()
    return pae


def calibrate_mad_tau(scores_vb, target_fpr=0.05):
    trans_vb = np.array(scores_vb, dtype=np.float64)
    med = float(np.median(trans_vb))
    mad = float(np.median(np.abs(trans_vb - med))) or 1e-6
    best_k, best_diff, best_tau = 3.5, 999.0, med + 3.5 * mad
    for cand_k in [2, 3, 4, 5, 7, 10, 15, 20]:
        tau_c = med + cand_k * mad
        fpr_c = float(np.mean(trans_vb > tau_c))
        if abs(fpr_c - target_fpr) < best_diff:
            best_diff = abs(fpr_c - target_fpr)
            best_k = cand_k
            best_tau = tau_c
    return float(best_tau), float(best_k), med, mad


def fast_metrics(scores_b, scores_a):
    scores_b = np.nan_to_num(scores_b, nan=0.0, posinf=1e6, neginf=0.0)
    scores_a = np.nan_to_num(scores_a, nan=0.0, posinf=1e6, neginf=0.0)
    y = np.concatenate([np.zeros(len(scores_b)), np.ones(len(scores_a))])
    sc = np.concatenate([scores_b, scores_a])
    auroc = float(roc_auc_score(y, sc))
    p, r, _ = precision_recall_curve(y, sc)
    pr_auc = float(auc(r, p))
    out = {"AUROC": auroc, "PR_AUC": pr_auc}
    for fpr in [0.001, 0.005, 0.01, 0.05]:
        th = float(np.quantile(scores_b, 1.0 - fpr))
        tpr = float(np.mean(scores_a >= th))
        ach_fpr = float(np.mean(scores_b >= th))
        key = f"TPR_{fpr*100:.1f}%FPR"
        out[key] = tpr
        out[f"FPR_{fpr*100:.1f}%"] = ach_fpr
        out[f"TH_{fpr*100:.1f}%"] = th
    return out


def simulate_drift_scenario(val_b_sre, stream_sre, stream_labels, tau_base, k_cal, hard_cap, scenario_name, dataset, seed):
    th_stat, th_ng, th_gt = tau_base, tau_base, tau_base
    dm_ng = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True).fit_baseline(val_b_sre)
    dm_gt = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True).fit_baseline(val_b_sre)
    sg = SafetyGate(max_anomaly_ratio=0.09, beta=0.2, cooldown_flows=500, hard_max_threshold=hard_cap)

    p_stat, p_ng, p_gt = [], [], []
    window_ratios = []
    drift_wins, approvals, rejections = 0, 0, 0
    step = 200

    for i in range(0, len(stream_sre), step):
        sub = stream_sre[i : i + step]
        p_stat.extend((sub > th_stat).astype(int))
        p_ng.extend((sub > th_ng).astype(int))
        p_gt.extend((sub > th_gt).astype(int))

        dm_ng.add_samples(sub)
        if dm_ng.detect_drift()[0]:
            buf = np.array(dm_ng.buffer_, dtype=np.float64)
            med = float(np.median(buf))
            mad = float(np.median(np.abs(buf - med))) or 1e-6
            cand_ng = med + k_cal * mad
            th_ng = (1.0 - 0.2) * th_ng + 0.2 * cand_ng

        dm_gt.add_samples(sub)
        is_d, _, _ = dm_gt.detect_drift()
        if len(dm_gt.buffer_) >= 1000:
            win_ratio = float(np.mean(np.array(dm_gt.buffer_) > th_gt))
            window_ratios.append(win_ratio)
        if is_d:
            drift_wins += 1
            buf = np.array(dm_gt.buffer_, dtype=np.float64)
            med = float(np.median(buf))
            mad = float(np.median(np.abs(buf - med))) or 1e-6
            cand_gt = med + k_cal * mad
            app, n_th, _, _ = sg.evaluate_adaptation(th_gt, cand_gt, dm_gt.buffer_, current_flow_idx=i)
            if app:
                approvals += 1
                th_gt = n_th
            else:
                rejections += 1

    p_stat = np.array(p_stat)
    p_ng = np.array(p_ng)
    p_gt = np.array(p_gt)
    lbl = np.array(stream_labels[: len(p_stat)])
    ben_m = (lbl == 0)
    att_m = (lbl == 1)

    return {
        "Dataset": dataset,
        "Seed": seed,
        "Scenario": scenario_name,
        "Window_W": 1000,
        "Initial_Tau": round(tau_base, 4),
        "Calibrated_k": k_cal,
        "Mean_Window_Anom_Ratio_%": round(float(np.mean(window_ratios)) * 100.0, 2) if window_ratios else 0.0,
        "Max_Window_Anom_Ratio_%": round(float(np.max(window_ratios)) * 100.0, 2) if window_ratios else 0.0,
        "KS_Drift_Windows": drift_wins,
        "Gate_Approvals": approvals,
        "Gate_Rejections": rejections,
        "Static_FPR_%": round(float(np.mean(p_stat[ben_m])) * 100.0, 2) if np.any(ben_m) else 0.0,
        "Gated_FPR_%": round(float(np.mean(p_gt[ben_m])) * 100.0, 2) if np.any(ben_m) else 0.0,
        "NoGate_FPR_%": round(float(np.mean(p_ng[ben_m])) * 100.0, 2) if np.any(ben_m) else 0.0,
        "Static_Recall_%": round(float(np.mean(p_stat[att_m])) * 100.0, 2) if np.any(att_m) else np.nan,
        "Gated_Recall_%": round(float(np.mean(p_gt[att_m])) * 100.0, 2) if np.any(att_m) else np.nan,
        "NoGate_Recall_%": round(float(np.mean(p_ng[att_m])) * 100.0, 2) if np.any(att_m) else np.nan,
        "Final_Gated_Tau": round(th_gt, 4),
        "Final_NoGate_Tau": round(th_ng, 4),
    }


def main():
    t_start = time.time()
    torch.set_num_threads(os.cpu_count() or 8)
    res_dir = os.path.join(project_dir, "results")
    models_dir = os.path.join(project_dir, "models")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # Full dataset natural counts verified from raw CSVs / cached splits
    dataset_meta = {
        "unsw": {"benign_total": 2295222, "attack_total": 95053},
        "ids2018": {"benign_total": 16635567, "attack_total": 2258141},
    }
    seeds = [42, 43, 44, 45, 46]
    load_cols = ["IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS", "DST_TO_SRC_AVG_THROUGHPUT", "SRC_TO_DST_AVG_THROUGHPUT"]
    load_idx = [DEFAULT_FEATURE_COLS.index(c) for c in load_cols]
    l7_idx = DEFAULT_FEATURE_COLS.index("L7_PROTO")

    det_records = []
    ablation_records = []
    burden_records = []
    drift_records = []

    for ds in ["unsw", "ids2018"]:
        ds_up = ds.upper()
        meta = dataset_meta[ds]
        nat_attack_rate = meta["attack_total"] / (meta["benign_total"] + meta["attack_total"])
        attacks_per_1k = nat_attack_rate * 1000.0
        benign_per_1k = (1.0 - nat_attack_rate) * 1000.0

        for seed in seeds:
            t_s = time.time()
            sdir = os.path.join(project_dir, "data", f"cache_{ds}", f"seed_{seed}")
            X_tr_full = np.load(os.path.join(sdir, "X_train_b.npy"))
            X_va = np.load(os.path.join(sdir, "X_val_a_b.npy"))
            X_vb = np.load(os.path.join(sdir, "X_val_b_b.npy"))
            X_te_b = np.load(os.path.join(sdir, "X_test_b.npy"))
            attacks_dict = np.load(os.path.join(sdir, "attacks_dict.npy"), allow_pickle=True).item()

            # Reference training sample = 500,000 benign flows (consistent across both datasets and all 5 seeds)
            n_tr_cap = min(500000, len(X_tr_full))
            X_tr = X_tr_full[:n_tr_cap]

            scaler = NetFlowScaler().fit(X_tr)
            X_tr_n = scaler.transform(X_tr)
            X_va_n = scaler.transform(X_va)
            X_vb_n = scaler.transform(X_vb)
            X_te_b_n = scaler.transform(X_te_b)

            # 1. Train Reference DAE, Plain AE, and IForest
            dae = train_dae_fast(X_tr_n, X_va_n, seed=seed, max_epochs=30, batch_size=2048, lr=2e-3, patience=5)
            torch.save(dae.state_dict(), os.path.join(models_dir, f"ref_dae_{ds}_seed_{seed}.pt"))

            plain_ae = train_plain_ae_fast(X_tr_n, seed=seed, max_epochs=15, batch_size=2048, lr=2e-3)
            iforest = IsolationForestBaseline(n_estimators=100, max_samples="auto", random_state=seed).fit(X_tr_n[:50000])

            # 2. Compute Val A/B and Test Benign reconstructions & SRE variants on EXACT SAME DAE
            rec_va = dae.reconstruct(X_va_n)
            rec_vb = dae.reconstruct(X_vb_n)
            rec_te_b = dae.reconstruct(X_te_b_n)

            sre_capped = SRECalculator(eps=1e-8, percentile_cap=99.9).fit_benign_variances(X_va_n, rec_va)
            sre_uncapped = SRECalculator(eps=1e-8, percentile_cap=None).fit_benign_variances(X_va_n, rec_va)

            vb_sre = sre_capped.compute_sre(X_vb_n, rec_vb)
            tau_cal, k_cal, med_vb, mad_vb = calibrate_mad_tau(vb_sre, target_fpr=0.05)

            te_b_sre_cap = sre_capped.compute_sre(X_te_b_n, rec_te_b)
            te_b_sre_uncap = sre_uncapped.compute_sre(X_te_b_n, rec_te_b)
            te_b_dae_mse = np.mean((X_te_b_n - rec_te_b) ** 2, axis=1)
            te_b_plain = plain_ae.compute_mse_scores(X_te_b_n)
            te_b_if = iforest.compute_anomaly_scores(X_te_b_n)

            # 3. Evaluate Per-Class + Collect Natural-Proportion & Balanced-Cap Attack Pools
            bal_sre_cap, bal_sre_uncap, bal_dae_mse, bal_plain, bal_if = [], [], [], [], []
            nat_sre_cap = []
            tot_att_ds = sum(v["count"] for v in attacks_dict.values())
            nat_pool_target = 50000

            for att_name, att_obj in sorted(attacks_dict.items()):
                X_a = att_obj["X"]
                # Up to 10k per class for balanced pooled comparison
                if len(X_a) > 10000:
                    rng = np.random.default_rng(seed)
                    idx_10k = rng.choice(len(X_a), 10000, replace=False)
                    X_a_bal = X_a[idx_10k]
                else:
                    X_a_bal = X_a

                X_a_n = scaler.transform(X_a_bal)
                rec_a = dae.reconstruct(X_a_n)

                sc_cap = sre_capped.compute_sre(X_a_n, rec_a)
                sc_uncap = sre_uncapped.compute_sre(X_a_n, rec_a)
                sc_dmse = np.mean((X_a_n - rec_a) ** 2, axis=1)
                sc_plain = plain_ae.compute_mse_scores(X_a_n)
                sc_if = iforest.compute_anomaly_scores(X_a_n)

                bal_sre_cap.append(sc_cap)
                bal_sre_uncap.append(sc_uncap)
                bal_dae_mse.append(sc_dmse)
                bal_plain.append(sc_plain)
                bal_if.append(sc_if)

                # Natural-proportion slice for natural stream alert burden
                n_nat_cls = max(1, int(round(nat_pool_target * (att_obj["count"] / tot_att_ds))))
                rng2 = np.random.default_rng(seed + 100)
                idx_nat = rng2.choice(len(X_a), size=n_nat_cls, replace=(n_nat_cls > len(X_a)))
                X_a_nat_n = scaler.transform(X_a[idx_nat])
                nat_sre_cap.append(sre_capped.compute_sre(X_a_nat_n, dae.reconstruct(X_a_nat_n)))

                for m_name, sb, sa in [
                    ("Our Method (DAE+SRE)", te_b_sre_cap, sc_cap),
                    ("Plain AE", te_b_plain, sc_plain),
                    ("Isolation Forest (256)", te_b_if, sc_if),
                ]:
                    m = fast_metrics(sb, sa)
                    det_records.append({
                        "Dataset": ds_up, "Seed": seed, "HeldOut_Class": att_name, "Model": m_name, "Tau": tau_cal,
                        "AUROC": m["AUROC"], "PR_AUC": m["PR_AUC"],
                        "raw_TPR_0.1%FPR": m["TPR_0.1%FPR"], "raw_TPR_0.5%FPR": m["TPR_0.5%FPR"],
                        "raw_TPR_1.0%FPR": m["TPR_1.0%FPR"], "raw_TPR_5.0%FPR": m["TPR_5.0%FPR"],
                    })

            # Balanced Pooled (matching main table convention)
            p_cap = np.concatenate(bal_sre_cap)
            p_uncap = np.concatenate(bal_sre_uncap)
            p_dmse = np.concatenate(bal_dae_mse)
            p_plain = np.concatenate(bal_plain)
            p_if = np.concatenate(bal_if)
            p_nat = np.concatenate(nat_sre_cap)

            for m_name, sb, sa in [
                ("Our Method (DAE+SRE)", te_b_sre_cap, p_cap),
                ("Plain AE", te_b_plain, p_plain),
                ("Isolation Forest (256)", te_b_if, p_if),
            ]:
                m = fast_metrics(sb, sa)
                det_records.append({
                    "Dataset": ds_up, "Seed": seed, "HeldOut_Class": "POOLED_ALL_ATTACKS", "Model": m_name, "Tau": tau_cal,
                    "AUROC": m["AUROC"], "PR_AUC": m["PR_AUC"],
                    "raw_TPR_0.1%FPR": m["TPR_0.1%FPR"], "raw_TPR_0.5%FPR": m["TPR_0.5%FPR"],
                    "raw_TPR_1.0%FPR": m["TPR_1.0%FPR"], "raw_TPR_5.0%FPR": m["TPR_5.0%FPR"],
                })

            # Ablations on EXACT SAME DAE + natural pooled & balanced pooled
            for variant_label, sb, sa in [
                ("DAE + Capped SRE (99.9th)", te_b_sre_cap, p_cap),
                ("DAE + Uncapped SRE", te_b_sre_uncap, p_uncap),
                ("DAE + Plain MSE", te_b_dae_mse, p_dmse),
            ]:
                m = fast_metrics(sb, sa)
                ablation_records.append({
                    "Dataset": ds_up, "Seed": seed, "Variant": variant_label,
                    "AUROC": m["AUROC"], "PR_AUC": m["PR_AUC"],
                    "TPR_0.1%FPR": m["TPR_0.1%FPR"], "TPR_0.5%FPR": m["TPR_0.5%FPR"],
                    "TPR_1.0%FPR": m["TPR_1.0%FPR"], "TPR_5.0%FPR": m["TPR_5.0%FPR"],
                })

            # 4. Natural-Stream Alert Burden (exact check: Implied TPR == Natural Pooled TPR)
            m_nat = fast_metrics(te_b_sre_cap, p_nat)
            for op_name, fpr_pct in [("0.1% FPR", "0.1%"), ("0.5% FPR", "0.5%"), ("1.0% FPR", "1.0%"), ("5.0% FPR", "5.0%")]:
                nat_tpr = m_nat[f"TPR_{fpr_pct}FPR"]
                ach_fpr = m_nat[f"FPR_{fpr_pct}"]
                fa_1k = benign_per_1k * ach_fpr
                ta_1k = attacks_per_1k * nat_tpr
                implied_tpr = ta_1k / attacks_per_1k
                prec_pct = (ta_1k / (ta_1k + fa_1k) * 100.0) if (ta_1k + fa_1k) > 0 else 0.0
                burden_records.append({
                    "Dataset": ds_up, "Seed": seed, "Operating_Point": op_name,
                    "Natural_Attack_Rate_%": round(nat_attack_rate * 100.0, 3),
                    "Attacks_per_1k": round(attacks_per_1k, 2),
                    "Benign_per_1k": round(benign_per_1k, 2),
                    "Achieved_FPR_%": round(ach_fpr * 100.0, 3),
                    "False_Alerts_per_1k": round(fa_1k, 2),
                    "True_Alerts_per_1k": round(ta_1k, 2),
                    "Implied_TPR_%": round(implied_tpr * 100.0, 2),
                    "Natural_Pooled_TPR_%": round(nat_tpr * 100.0, 2),
                    "Balanced_Pooled_TPR_%": round(fast_metrics(te_b_sre_cap, p_cap)[f"TPR_{fpr_pct}FPR"] * 100.0, 2),
                    "Alert_Precision_%": round(prec_pct, 2),
                })

            # Also Calibrated Tau operating point
            tau_fpr = float(np.mean(te_b_sre_cap > tau_cal))
            tau_tpr = float(np.mean(p_nat > tau_cal))
            fa_1k_t = benign_per_1k * tau_fpr
            ta_1k_t = attacks_per_1k * tau_tpr
            burden_records.append({
                "Dataset": ds_up, "Seed": seed, "Operating_Point": "Calibrated tau",
                "Natural_Attack_Rate_%": round(nat_attack_rate * 100.0, 3),
                "Attacks_per_1k": round(attacks_per_1k, 2),
                "Benign_per_1k": round(benign_per_1k, 2),
                "Achieved_FPR_%": round(tau_fpr * 100.0, 3),
                "False_Alerts_per_1k": round(fa_1k_t, 2),
                "True_Alerts_per_1k": round(ta_1k_t, 2),
                "Implied_TPR_%": round(tau_tpr * 100.0, 2),
                "Natural_Pooled_TPR_%": round(tau_tpr * 100.0, 2),
                "Balanced_Pooled_TPR_%": round(float(np.mean(p_cap > tau_cal)) * 100.0, 2),
                "Alert_Precision_%": round((ta_1k_t / (ta_1k_t + fa_1k_t) * 100.0) if (ta_1k_t + fa_1k_t) > 0 else 0.0, 2),
            })

            # 5. Drift & Safety Gate (W=1000, per-seed current tau, both datasets, 5 seeds, measured window anomaly ratios)
            hard_cap = 2.0 * tau_cal
            n_stream = 20000
            ben_sub = X_te_b[:n_stream]
            ben_sre = te_b_sre_cap[:n_stream]

            # E1: Benign control
            drift_records.append(simulate_drift_scenario(vb_sre, ben_sre, np.zeros(n_stream), tau_cal, k_cal, hard_cap, "E1_Benign_Control", ds_up, seed))

            # E1b: SYNTHETIC Load growth 1.25x & 1.5x
            for mult in [1.25, 1.5]:
                X_sh = ben_sub.copy()
                X_sh[:, load_idx] *= mult
                X_sh_n = scaler.transform(X_sh)
                sh_sre = sre_capped.compute_sre(X_sh_n, dae.reconstruct(X_sh_n))
                drift_records.append(simulate_drift_scenario(vb_sre, sh_sre, np.zeros(n_stream), tau_cal, k_cal, hard_cap, f"E1b_Load_Growth_{mult}x_SYNTHETIC", ds_up, seed))

            # E1c: Traffic-Mix Shift (80% dominant L7_PROTO)
            l7_vals = X_te_b[:, l7_idx]
            top_l7 = pd.Series(l7_vals).value_counts().index[0]
            top_idx = np.where(l7_vals == top_l7)[0]
            oth_idx = np.where(l7_vals != top_l7)[0]
            rng_m = np.random.default_rng(seed + 200)
            if len(top_idx) > 0 and len(oth_idx) > 0:
                mix_i = np.hstack([rng_m.choice(top_idx, int(n_stream * 0.8), replace=True), rng_m.choice(oth_idx, int(n_stream * 0.2), replace=True)])
                rng_m.shuffle(mix_i)
                mix_sre = te_b_sre_cap[mix_i]
            else:
                mix_sre = ben_sre
            drift_records.append(simulate_drift_scenario(vb_sre, mix_sre, np.zeros(n_stream), tau_cal, k_cal, hard_cap, "E1c_Traffic_Mix_Shift", ds_up, seed))

            # E2: Attack Poisoning (5%, 10%, 25% natural attacks)
            for contam in [0.05, 0.10, 0.25]:
                n_a = int(n_stream * contam)
                n_b = n_stream - n_a
                rng_p = np.random.default_rng(seed + int(contam * 1000))
                a_sel = rng_p.choice(p_nat, size=n_a, replace=(n_a > len(p_nat)))
                b_sel = ben_sre[:n_b]
                st_sre = np.concatenate([b_sel, a_sel])
                st_lbl = np.concatenate([np.zeros(n_b), np.ones(n_a)])
                perm_p = rng_p.permutation(n_stream)
                drift_records.append(simulate_drift_scenario(vb_sre, st_sre[perm_p], st_lbl[perm_p], tau_cal, k_cal, hard_cap, f"E2_Attack_Poisoning_{int(contam*100)}pct", ds_up, seed))

            # E5: SYNTHETIC Perturbed Evasion (8% attack contamination shrunk toward benign median by 25%, 50%)
            dos_cls = "DoS" if ds == "unsw" else "DoS attacks-Hulk"
            X_ev_raw = attacks_dict[dos_cls]["X"][:5000]
            X_ev_base_n = scaler.transform(X_ev_raw)
            for p_frac in [0.25, 0.50]:
                X_ev_pert = X_ev_base_n * (1.0 - p_frac)
                ev_sre = sre_capped.compute_sre(X_ev_pert, dae.reconstruct(X_ev_pert))
                n_a = int(n_stream * 0.08)
                n_b = n_stream - n_a
                rng_e = np.random.default_rng(seed + int(p_frac * 1000))
                a_sel = rng_e.choice(ev_sre, size=n_a, replace=True)
                st_sre = np.concatenate([ben_sre[:n_b], a_sel])
                st_lbl = np.concatenate([np.zeros(n_b), np.ones(n_a)])
                perm_e = rng_e.permutation(n_stream)
                drift_records.append(simulate_drift_scenario(vb_sre, st_sre[perm_e], st_lbl[perm_e], tau_cal, k_cal, hard_cap, f"E5_Evasion_{int(p_frac*100)}pct_SYNTHETIC", ds_up, seed))

            print(f"[{ds_up} Seed {seed}] Completed in {time.time()-t_s:.1f}s | tau={tau_cal:.4f} (k={k_cal})", flush=True)

    # Save all reconciled raw + summary tables from this SINGLE 5-seed reference run
    df_det = pd.DataFrame(det_records)
    df_det.to_csv(os.path.join(res_dir, "reconciled_phase2_raw_5seeds.csv"), index=False)

    def build_summary(df_sub, group_cols):
        rows = []
        for keys, grp in df_sub.groupby(group_cols):
            row = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
            for col in ["AUROC", "PR_AUC", "raw_TPR_0.1%FPR", "raw_TPR_0.5%FPR", "raw_TPR_1.0%FPR", "raw_TPR_5.0%FPR"]:
                out_k = col.replace("raw_", "")
                row[out_k] = f"{grp[col].mean():.4f} +/- {grp[col].std(ddof=1):.4f}"
            rows.append(row)
        return pd.DataFrame(rows)

    for ds_up, fn_cls, fn_pool in [
        ("UNSW", "unsw_per_class_detection_table.csv", "unsw_pooled_detection_table.csv"),
        ("IDS2018", "ids2018_per_class_detection_table.csv", "ids2018_pooled_detection_table.csv"),
    ]:
        sub = df_det[df_det["Dataset"] == ds_up]
        build_summary(sub, ["Dataset", "HeldOut_Class", "Model"]).to_csv(os.path.join(res_dir, fn_cls), index=False)
        build_summary(sub[sub["HeldOut_Class"] == "POOLED_ALL_ATTACKS"], ["Dataset", "Model"]).to_csv(os.path.join(res_dir, fn_pool), index=False)

    # Paired comparisons
    paired_rows = []
    for ds_up in ["UNSW", "IDS2018"]:
        sub_ds = df_det[df_det["Dataset"] == ds_up]
        for cls in sub_ds["HeldOut_Class"].unique():
            sub_c = sub_ds[sub_ds["HeldOut_Class"] == cls]
            s_a = sub_c[sub_c["Model"] == "Our Method (DAE+SRE)"].sort_values("Seed")["AUROC"].values
            p_a = sub_c[sub_c["Model"] == "Plain AE"].sort_values("Seed")["AUROC"].values
            s_t = sub_c[sub_c["Model"] == "Our Method (DAE+SRE)"].sort_values("Seed")["raw_TPR_1.0%FPR"].values
            p_t = sub_c[sub_c["Model"] == "Plain AE"].sort_values("Seed")["raw_TPR_1.0%FPR"].values
            da, dt = s_a - p_a, s_t - p_t
            ma, sa_std = float(np.mean(da)), float(np.std(da, ddof=1))
            mt, st_std = float(np.mean(dt)), float(np.std(dt, ddof=1))
            paired_rows.append({
                "Dataset": ds_up, "HeldOut_Class": cls,
                "SRE_Mean_AUROC": round(float(np.mean(s_a)), 4), "PlainAE_Mean_AUROC": round(float(np.mean(p_a)), 4),
                "Mean_Delta_AUROC": round(ma, 4), "Std_Delta_AUROC": round(sa_std, 4),
                "AUROC_Verdict": "comparable" if abs(ma) <= sa_std else ("SRE_ahead" if ma > 0 else "PlainAE_ahead"),
                "SRE_Mean_TPR1%": round(float(np.mean(s_t)), 4), "PlainAE_Mean_TPR1%": round(float(np.mean(p_t)), 4),
                "Mean_Delta_TPR1%": round(mt, 4), "Std_Delta_TPR1%": round(st_std, 4),
                "TPR1%_Verdict": "comparable" if abs(mt) <= st_std else ("SRE_ahead" if mt > 0 else "PlainAE_ahead"),
                "Num_Pairs": len(s_a),
            })
    pd.DataFrame(paired_rows).to_csv(os.path.join(res_dir, "paired_seed_comparisons.csv"), index=False)

    # Save Ablation CSVs
    df_abl = pd.DataFrame(ablation_records)
    df_abl.to_csv(os.path.join(res_dir, "reconciled_ablation_raw_5seeds.csv"), index=False)
    abl_sum = []
    for (ds_up, var), grp in df_abl.groupby(["Dataset", "Variant"]):
        abl_sum.append({
            "Dataset": ds_up, "Variant": var,
            "AUROC": f"{grp['AUROC'].mean():.4f} +/- {grp['AUROC'].std(ddof=1):.4f}",
            "PR_AUC": f"{grp['PR_AUC'].mean():.4f} +/- {grp['PR_AUC'].std(ddof=1):.4f}",
            "TPR_0.1%FPR": f"{grp['TPR_0.1%FPR'].mean():.4f} +/- {grp['TPR_0.1%FPR'].std(ddof=1):.4f}",
            "TPR_0.5%FPR": f"{grp['TPR_0.5%FPR'].mean():.4f} +/- {grp['TPR_0.5%FPR'].std(ddof=1):.4f}",
            "TPR_1.0%FPR": f"{grp['TPR_1.0%FPR'].mean():.4f} +/- {grp['TPR_1.0%FPR'].std(ddof=1):.4f}",
            "TPR_5.0%FPR": f"{grp['TPR_5.0%FPR'].mean():.4f} +/- {grp['TPR_5.0%FPR'].std(ddof=1):.4f}",
        })
    df_abl_sum = pd.DataFrame(abl_sum)
    df_abl_sum[df_abl_sum["Variant"].isin(["DAE + Capped SRE (99.9th)", "DAE + Plain MSE"])].to_csv(
        os.path.join(res_dir, "reconciled_sre_vs_plain_mse_5seeds.csv"), index=False
    )
    df_abl_sum[df_abl_sum["Variant"].isin(["DAE + Capped SRE (99.9th)", "DAE + Uncapped SRE"])].to_csv(
        os.path.join(res_dir, "reconciled_capped_vs_uncapped_sre_5seeds.csv"), index=False
    )

    # Save Natural Alert Burden
    df_bur = pd.DataFrame(burden_records)
    df_bur.to_csv(os.path.join(res_dir, "reconciled_alert_burden_raw_5seeds.csv"), index=False)
    bur_sum = df_bur.groupby(["Dataset", "Operating_Point"]).agg({
        "Natural_Attack_Rate_%": "mean",
        "Attacks_per_1k": "mean",
        "Achieved_FPR_%": "mean",
        "False_Alerts_per_1k": "mean",
        "True_Alerts_per_1k": "mean",
        "Implied_TPR_%": "mean",
        "Natural_Pooled_TPR_%": "mean",
        "Balanced_Pooled_TPR_%": "mean",
        "Alert_Precision_%": "mean",
    }).round(2).reset_index()
    bur_sum.to_csv(os.path.join(res_dir, "reconciled_alert_burden_5seeds.csv"), index=False)

    # Save Drift & Safety Gate
    df_dr = pd.DataFrame(drift_records)
    df_dr.to_csv(os.path.join(res_dir, "reconciled_drift_safety_raw_5seeds.csv"), index=False)
    dr_sum = df_dr.groupby(["Dataset", "Scenario"]).mean(numeric_only=True).round(2).reset_index()
    dr_sum.to_csv(os.path.join(res_dir, "reconciled_drift_safety_5seeds.csv"), index=False)

    print(f"\nALL UNIFIED 5-SEED RECONCILIATION TABLES SAVED in {time.time()-t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
