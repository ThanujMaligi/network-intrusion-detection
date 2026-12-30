import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, roc_curve

# Add parent directory to sys.path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.insert(0, project_dir)

from src.preprocessing.scaler import NetFlowScaler
from src.models.dae_model import DenoisingAutoencoder
from src.models.sre_calculator import SRECalculator
from src.threshold.mad_threshold import MADThreshold

def calculate_tpr_at_fpr(y_true, scores, target_fpr):
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    idx = np.where(fpr <= target_fpr)[0]
    if len(idx) == 0:
        return 0.0
    return float(tpr[idx[-1]])

class PlainAutoencoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 16),
            nn.LeakyReLU(0.2)
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, in_dim)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

def run_experiments_v2():
    unsw_path = os.path.join(project_dir, "data", "nf_unsw_nb15_v2", "NF-UNSW-NB15-v2.csv")
    results_dir = os.path.join(project_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    print(f"Loading dataset from {unsw_path}...")
    df = pd.read_csv(unsw_path)

    # Drop IP addresses
    drop_cols = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    label_cols = ['Label', 'Attack']
    feature_cols = [c for c in df.columns if c not in label_cols]
    print(f"Total features after dropping IP addresses: {len(feature_cols)}")

    y_attack = df['Attack'].values
    heldout_classes = ['Analysis', 'Backdoor', 'DoS', 'Reconnaissance', 'Shellcode']
    seeds = [42, 43, 44]
    k_candidates = [2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0]

    all_seed_results = []

    # State benign train flow size used
    n_train_benign = 100000

    print(f"\n================================================================================")
    print(f"RUNNING STAGE 1 RE-EVALUATION (3 SEEDS: {seeds}, BENIGN TRAIN SIZE: {n_train_benign})")
    print(f"================================================================================\n")

    for seed in seeds:
        print(f"--- Running Seed {seed} ---")
        np.random.seed(seed)
        torch.manual_seed(seed)

        idx_benign = np.where(y_attack == 'Benign')[0]
        np.random.shuffle(idx_benign)

        # STRICT DISJOINT BENIGN SPLITS:
        # train_b: 100,000
        # val_a: 10,000 (fitting sigma2 in SRECalculator)
        # val_b: 10,000 (tuning threshold tau / k in MADThreshold)
        # test_b: 20,000 (evaluating final performance)
        train_b_idx = idx_benign[:n_train_benign]
        val_a_idx = idx_benign[n_train_benign : n_train_benign + 10000]
        val_b_idx = idx_benign[n_train_benign + 10000 : n_train_benign + 20000]
        test_b_idx = idx_benign[n_train_benign + 20000 : n_train_benign + 40000]

        X_all = df[feature_cols].values.astype(np.float32)

        # Scaler fitted ONLY on Benign Train
        scaler = NetFlowScaler()
        scaler.fit(X_all[train_b_idx])
        X_norm = scaler.transform(X_all)

        X_train = X_norm[train_b_idx]
        X_val_a = X_norm[val_a_idx]
        X_val_b = X_norm[val_b_idx]

        for ac in heldout_classes:
            idx_attack = np.where(y_attack == ac)[0]
            X_test = np.vstack([X_norm[test_b_idx], X_norm[idx_attack]])
            y_test = np.hstack([np.zeros(len(test_b_idx)), np.ones(len(idx_attack))])

            # -------------------------------------------------------------
            # 1. Plain Autoencoder
            # -------------------------------------------------------------
            ae = PlainAutoencoder(in_dim=len(feature_cols))
            optimizer_ae = optim.Adam(ae.parameters(), lr=1e-3)
            criterion_ae = nn.MSELoss()
            train_loader_ae = torch.utils.data.DataLoader(
                torch.tensor(X_train, dtype=torch.float32), batch_size=256, shuffle=True
            )

            ae.train()
            for epoch in range(15):
                for batch in train_loader_ae:
                    optimizer_ae.zero_grad()
                    loss = criterion_ae(ae(batch), batch)
                    loss.backward()
                    optimizer_ae.step()

            ae.eval()
            with torch.no_grad():
                val_b_ae_recon = torch.mean((ae(torch.tensor(X_val_b, dtype=torch.float32)) - torch.tensor(X_val_b, dtype=torch.float32))**2, dim=1).numpy()
                test_ae_recon = torch.mean((ae(torch.tensor(X_test, dtype=torch.float32)) - torch.tensor(X_test, dtype=torch.float32))**2, dim=1).numpy()

            th_ae_95 = np.percentile(val_b_ae_recon, 95)
            ae_preds = (test_ae_recon > th_ae_95).astype(int)

            auc_ae = roc_auc_score(y_test, test_ae_recon)
            p_ae, r_ae, _ = precision_recall_curve(y_test, test_ae_recon)
            pr_auc_ae = auc(r_ae, p_ae)
            tpr1_ae = calculate_tpr_at_fpr(y_test, test_ae_recon, 0.01)
            tpr5_ae = calculate_tpr_at_fpr(y_test, test_ae_recon, 0.05)
            ach_fpr_ae = np.mean(ae_preds[:len(test_b_idx)])
            ach_tpr_ae = np.mean(ae_preds[len(test_b_idx):])

            all_seed_results.append({
                'Seed': seed, 'Method': 'Plain_AE', 'Heldout_Class': ac,
                'AUC': auc_ae, 'PR_AUC': pr_auc_ae, 'TPR@1%FPR': tpr1_ae, 'TPR@5%FPR': tpr5_ae,
                'Chosen_k': np.nan, 'Achieved_FPR': ach_fpr_ae, 'Achieved_TPR': ach_tpr_ae
            })

            # -------------------------------------------------------------
            # 2. Isolation Forest
            # -------------------------------------------------------------
            iso = IsolationForest(n_estimators=100, contamination=0.05, random_state=seed, n_jobs=-1)
            iso.fit(X_train)
            iso_scores = -iso.score_samples(X_test)
            iso_val_b_scores = -iso.score_samples(X_val_b)
            th_iso_95 = np.percentile(iso_val_b_scores, 95)
            iso_preds = (iso_scores > th_iso_95).astype(int)

            auc_iso = roc_auc_score(y_test, iso_scores)
            p_iso, r_iso, _ = precision_recall_curve(y_test, iso_scores)
            pr_auc_iso = auc(r_iso, p_iso)
            tpr1_iso = calculate_tpr_at_fpr(y_test, iso_scores, 0.01)
            tpr5_iso = calculate_tpr_at_fpr(y_test, iso_scores, 0.05)
            ach_fpr_iso = np.mean(iso_preds[:len(test_b_idx)])
            ach_tpr_iso = np.mean(iso_preds[len(test_b_idx):])

            all_seed_results.append({
                'Seed': seed, 'Method': 'Isolation_Forest', 'Heldout_Class': ac,
                'AUC': auc_iso, 'PR_AUC': pr_auc_iso, 'TPR@1%FPR': tpr1_iso, 'TPR@5%FPR': tpr5_iso,
                'Chosen_k': np.nan, 'Achieved_FPR': ach_fpr_iso, 'Achieved_TPR': ach_tpr_iso
            })

            # -------------------------------------------------------------
            # 3. DAE + Standard SRE + MAD Threshold
            # -------------------------------------------------------------
            dae = DenoisingAutoencoder(in_dim=len(feature_cols), latent_dim=16, hidden_dim=32, noise_factor=0.1)
            optimizer_dae = optim.Adam(dae.parameters(), lr=1e-3)
            criterion_dae = nn.MSELoss()
            train_loader_dae = torch.utils.data.DataLoader(
                torch.tensor(X_train, dtype=torch.float32), batch_size=256, shuffle=True
            )

            dae.train()
            for epoch in range(15):
                for batch in train_loader_dae:
                    optimizer_dae.zero_grad()
                    loss = criterion_dae(dae(batch), batch)
                    loss.backward()
                    optimizer_dae.step()

            dae.eval()
            with torch.no_grad():
                val_a_recon = dae(torch.tensor(X_val_a, dtype=torch.float32)).numpy()
                val_b_recon = dae(torch.tensor(X_val_b, dtype=torch.float32)).numpy()
                test_recon = dae(torch.tensor(X_test, dtype=torch.float32)).numpy()

            # SRECalculator fitted on val_a ONLY
            sre_calc = SRECalculator()
            sre_calc.fit_benign_variances(X_val_a, val_a_recon)

            val_b_sre = sre_calc.compute_sre(X_val_b, val_b_recon)
            test_sre = sre_calc.compute_sre(X_test, test_recon)

            # Tune k on val_b ONLY (target FPR = 0.05)
            best_k_std = 3.0
            best_diff_std = 999.0
            for k_cand in k_candidates:
                mad_cand = MADThreshold(k=k_cand, use_log=False)
                mad_cand.fit(val_b_sre)
                val_fpr = np.mean(mad_cand.predict(val_b_sre))
                if abs(val_fpr - 0.05) < best_diff_std:
                    best_diff_std = abs(val_fpr - 0.05)
                    best_k_std = k_cand

            final_mad_std = MADThreshold(k=best_k_std, use_log=False)
            final_mad_std.fit(val_b_sre)
            std_preds = final_mad_std.predict(test_sre)

            auc_std = roc_auc_score(y_test, test_sre)
            p_std, r_std, _ = precision_recall_curve(y_test, test_sre)
            pr_auc_std = auc(r_std, p_std)
            tpr1_std = calculate_tpr_at_fpr(y_test, test_sre, 0.01)
            tpr5_std = calculate_tpr_at_fpr(y_test, test_sre, 0.05)
            ach_fpr_std = np.mean(std_preds[:len(test_b_idx)])
            ach_tpr_std = np.mean(std_preds[len(test_b_idx):])

            all_seed_results.append({
                'Seed': seed, 'Method': 'Our_DAE_SRE_MAD', 'Heldout_Class': ac,
                'AUC': auc_std, 'PR_AUC': pr_auc_std, 'TPR@1%FPR': tpr1_std, 'TPR@5%FPR': tpr5_std,
                'Chosen_k': best_k_std, 'Achieved_FPR': ach_fpr_std, 'Achieved_TPR': ach_tpr_std
            })

            # -------------------------------------------------------------
            # 4. DAE + Log-SRE + MAD Threshold
            # -------------------------------------------------------------
            best_k_log = 3.0
            best_diff_log = 999.0
            for k_cand in k_candidates:
                mad_cand = MADThreshold(k=k_cand, use_log=True)
                mad_cand.fit(val_b_sre)
                val_fpr = np.mean(mad_cand.predict(val_b_sre))
                if abs(val_fpr - 0.05) < best_diff_log:
                    best_diff_log = abs(val_fpr - 0.05)
                    best_k_log = k_cand

            final_mad_log = MADThreshold(k=best_k_log, use_log=True)
            final_mad_log.fit(val_b_sre)
            log_preds = final_mad_log.predict(test_sre)

            ach_fpr_log = np.mean(log_preds[:len(test_b_idx)])
            ach_tpr_log = np.mean(log_preds[len(test_b_idx):])

            all_seed_results.append({
                'Seed': seed, 'Method': 'Our_DAE_LogSRE_MAD', 'Heldout_Class': ac,
                'AUC': auc_std, 'PR_AUC': pr_auc_std, 'TPR@1%FPR': tpr1_std, 'TPR@5%FPR': tpr5_std,
                'Chosen_k': best_k_log, 'Achieved_FPR': ach_fpr_log, 'Achieved_TPR': ach_tpr_log
            })

    df_seeds = pd.DataFrame(all_seed_results)

    # Compute mean +/- std across 3 seeds
    summary_records = []
    methods = ['Plain_AE', 'Isolation_Forest', 'Our_DAE_SRE_MAD', 'Our_DAE_LogSRE_MAD']

    for ac in heldout_classes:
        for m in methods:
            sub = df_seeds[(df_seeds['Heldout_Class'] == ac) & (df_seeds['Method'] == m)]
            
            auc_m, auc_s = sub['AUC'].mean(), sub['AUC'].std()
            pr_m, pr_s = sub['PR_AUC'].mean(), sub['PR_AUC'].std()
            tpr1_m, tpr1_s = sub['TPR@1%FPR'].mean(), sub['TPR@1%FPR'].std()
            tpr5_m, tpr5_s = sub['TPR@5%FPR'].mean(), sub['TPR@5%FPR'].std()
            k_val = sub['Chosen_k'].iloc[0] if not pd.isna(sub['Chosen_k'].iloc[0]) else np.nan
            ach_fpr_m, ach_fpr_s = sub['Achieved_FPR'].mean(), sub['Achieved_FPR'].std()
            ach_tpr_m, ach_tpr_s = sub['Achieved_TPR'].mean(), sub['Achieved_TPR'].std()

            summary_records.append({
                'Method': m,
                'Heldout_Class': ac,
                'AUC_mean': round(auc_m, 4), 'AUC_std': round(auc_s, 4),
                'PR_AUC_mean': round(pr_m, 4), 'PR_AUC_std': round(pr_s, 4),
                'TPR@1%FPR_mean': round(tpr1_m, 4), 'TPR@1%FPR_std': round(tpr1_s, 4),
                'TPR@5%FPR_mean': round(tpr5_m, 4), 'TPR@5%FPR_std': round(tpr5_s, 4),
                'Chosen_k': k_val,
                'Achieved_FPR_mean': round(ach_fpr_m, 4), 'Achieved_FPR_std': round(ach_fpr_s, 4),
                'Achieved_TPR_mean': round(ach_tpr_m, 4), 'Achieved_TPR_std': round(ach_tpr_s, 4),
                'AUC_str': f"{auc_m:.4f} +/- {auc_s:.4f}",
                'PR_AUC_str': f"{pr_m:.4f} +/- {pr_s:.4f}",
                'TPR@1%FPR_str': f"{tpr1_m:.4f} +/- {tpr1_s:.4f}",
                'TPR@5%FPR_str': f"{tpr5_m:.4f} +/- {tpr5_s:.4f}"
            })

    df_summary = pd.DataFrame(summary_records)
    summary_path = os.path.join(results_dir, "comparison_loao_v2.csv")
    df_summary.to_csv(summary_path, index=False)
    print(f"Successfully saved Stage 1 LOAO v2 comparison to {summary_path}")

    # Print clean markdown summary table
    print("\n" + "="*100)
    print("STAGE 1 RE-EVALUATION SUMMARY TABLE (MEAN +/- STD ACROSS 3 SEEDS)")
    print("="*100)
    for ac in heldout_classes:
        print(f"\n--- Held-out Attack: {ac} ---")
        sub_df = df_summary[df_summary['Heldout_Class'] == ac]
        for _, row in sub_df.iterrows():
            print(f"  {row['Method']:22s} | AUC: {row['AUC_str']} | PR-AUC: {row['PR_str'] if 'PR_str' in row else row['PR_AUC_str']} | TPR@1%: {row['TPR@1%FPR_str']} | TPR@5%: {row['TPR@5%FPR_str']} | k={row['Chosen_k']} | Test FPR={row['Achieved_FPR_mean']:.4f}")

if __name__ == "__main__":
    run_experiments_v2()
