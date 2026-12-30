import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve, auc, roc_auc_score

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.insert(0, project_dir)

from src.preprocessing.scaler import NetFlowScaler
from src.models.dae_model import DenoisingAutoencoder
from src.models.sre_calculator import SRECalculator

def compute_tpr_at_fpr(y_true, scores, target_fpr):
    idx_b = np.where(y_true == 0)[0]
    idx_a = np.where(y_true == 1)[0]
    if len(idx_b) == 0 or len(idx_a) == 0:
        return 0.0
    
    b_scores = np.sort(scores[idx_b])[::-1]
    cutoff_idx = int(np.ceil(target_fpr * len(idx_b))) - 1
    cutoff_idx = max(0, min(cutoff_idx, len(b_scores) - 1))
    th = b_scores[cutoff_idx]
    
    return float(np.mean(scores[idx_a] >= th))

def compute_metrics(y_true, scores):
    auroc = float(roc_auc_score(y_true, scores))
    p, r, _ = precision_recall_curve(y_true, scores)
    pr_auc = float(auc(r, p))
    tpr_01 = compute_tpr_at_fpr(y_true, scores, 0.001)
    tpr_05 = compute_tpr_at_fpr(y_true, scores, 0.005)
    tpr_10 = compute_tpr_at_fpr(y_true, scores, 0.01)
    tpr_50 = compute_tpr_at_fpr(y_true, scores, 0.05)
    
    return {
        'AUROC': auroc,
        'PR_AUC': pr_auc,
        'TPR_01%FPR': tpr_01,
        'TPR_05%FPR': tpr_05,
        'TPR_10%FPR': tpr_10,
        'TPR_50%FPR': tpr_50
    }

def run_loao_harder_points():
    print("================================================================================")
    print("PART B.1: HARDER OPERATING POINTS LOAO EVALUATION (3 SEEDS)")
    print("================================================================================\n")

    unsw_path = os.path.join(project_dir, "data", "nf_unsw_nb15_v2", "NF-UNSW-NB15-v2.csv")
    res_dir = os.path.join(project_dir, "results")

    df_unsw = pd.read_csv(unsw_path)
    drop_cols = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR']
    df_unsw = df_unsw.drop(columns=[c for c in drop_cols if c in df_unsw.columns])

    label_cols = ['Label', 'Attack']
    feature_cols = [c for c in df_unsw.columns if c not in label_cols]
    y_attack = df_unsw['Attack'].values

    held_out_classes = ['Analysis', 'Backdoor', 'DoS', 'Reconnaissance', 'Shellcode']
    seeds = [42, 43, 44]

    raw_records = []

    for seed in seeds:
        np.random.seed(seed)
        torch.manual_seed(seed)

        idx_benign = np.where(y_attack == 'Benign')[0]
        np.random.shuffle(idx_benign)

        train_b = idx_benign[:100000]
        val_a_b = idx_benign[100000:110000]
        val_b_b = idx_benign[110000:120000]
        test_b_b = idx_benign[120000:140000]

        X_raw = df_unsw[feature_cols].values.astype(np.float32)
        scaler = NetFlowScaler()
        scaler.fit(X_raw[train_b])
        X_norm = scaler.transform(X_raw)

        X_tr = X_norm[train_b]
        X_val_a = X_norm[val_a_b]
        X_val_b = X_norm[val_b_b]
        X_test_b = X_norm[test_b_b]

        # 1. Plain Autoencoder (MSE loss, MSE score)
        ae = DenoisingAutoencoder(in_dim=len(feature_cols), latent_dim=16, hidden_dim=32, noise_factor=0.0)
        opt_ae = torch.optim.Adam(ae.parameters(), lr=1e-3)
        crit = nn.MSELoss()
        loader_tr = torch.utils.data.DataLoader(torch.tensor(X_tr, dtype=torch.float32), batch_size=256, shuffle=True)

        ae.train()
        for _ in range(15):
            for b in loader_tr:
                opt_ae.zero_grad()
                l = crit(ae(b), b)
                l.backward()
                opt_ae.step()

        ae.eval()

        # 2. Our Method (DAE + SRE with capping)
        dae = DenoisingAutoencoder(in_dim=len(feature_cols), latent_dim=16, hidden_dim=32, noise_factor=0.1)
        opt_dae = torch.optim.Adam(dae.parameters(), lr=1e-3)
        dae.train()
        for _ in range(15):
            for b in loader_tr:
                opt_dae.zero_grad()
                l = crit(dae(b), b)
                l.backward()
                opt_dae.step()

        dae.eval()

        with torch.no_grad():
            recon_val_a = dae(torch.tensor(X_val_a, dtype=torch.float32)).numpy()

        sre_calc = SRECalculator(percentile_cap=99.9)
        sre_calc.fit_benign_variances(X_val_a, recon_val_a)

        # 3. Isolation Forest
        iforest = IsolationForest(n_estimators=100, max_samples=10000, random_state=seed, n_jobs=-1)
        iforest.fit(X_tr)

        # Evaluate per held-out class
        for att in held_out_classes:
            idx_att = np.where(y_attack == att)[0]
            X_att = X_norm[idx_att]

            # Construct mixed test set (20,000 Benign test + ALL held-out attack flows)
            X_eval = np.vstack([X_test_b, X_att])
            y_eval = np.hstack([np.zeros(len(X_test_b)), np.ones(len(X_att))])

            # Plain AE scores (raw MSE)
            with torch.no_grad():
                recon_ae = ae(torch.tensor(X_eval, dtype=torch.float32)).numpy()
            ae_scores = np.mean((X_eval - recon_ae)**2, axis=1)

            # Our Method scores (SRE with cap)
            with torch.no_grad():
                recon_dae = dae(torch.tensor(X_eval, dtype=torch.float32)).numpy()
            our_scores = sre_calc.compute_sre(X_eval, recon_dae)

            # Isolation Forest scores
            if_scores = -iforest.decision_function(X_eval)

            # Compute metrics
            m_ae = compute_metrics(y_eval, ae_scores)
            m_our = compute_metrics(y_eval, our_scores)
            m_if = compute_metrics(y_eval, if_scores)

            for metric in ['AUROC', 'PR_AUC', 'TPR_01%FPR', 'TPR_05%FPR', 'TPR_10%FPR', 'TPR_50%FPR']:
                raw_records.append({'Seed': seed, 'HeldOut_Class': att, 'Model': 'Plain AE', 'Metric': metric, 'Value': m_ae[metric]})
                raw_records.append({'Seed': seed, 'HeldOut_Class': att, 'Model': 'Isolation Forest', 'Metric': metric, 'Value': m_if[metric]})
                raw_records.append({'Seed': seed, 'HeldOut_Class': att, 'Model': 'Our Method (DAE+SRE)', 'Metric': metric, 'Value': m_our[metric]})

    df_raw = pd.DataFrame(raw_records)
    df_raw.to_csv(os.path.join(res_dir, "loao_harder_points_raw_3seeds.csv"), index=False)

    summary_df = df_raw.groupby(['HeldOut_Class', 'Model', 'Metric'])['Value'].agg(['mean', 'std']).reset_index()
    summary_df['Mean_Std'] = summary_df.apply(lambda r: f"{r['mean']:.4f} +/- {r['std']:.4f}", axis=1)

    # Format into Pivot Table
    pivot_df = summary_df.pivot(index=['HeldOut_Class', 'Model'], columns='Metric', values='Mean_Std').reset_index()
    pivot_df.to_csv(os.path.join(res_dir, "comparison_loao_v3_harder_points.csv"), index=False)

    print("\n--- HARDER OPERATING POINTS LOAO SUMMARY (MEAN +/- STD Across 3 Seeds) ---")
    print(pivot_df.to_string(index=False))

if __name__ == "__main__":
    run_loao_harder_points()
