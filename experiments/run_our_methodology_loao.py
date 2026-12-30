import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, roc_curve

# Add parent directory to sys.path to import src modules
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

def run_experiments():
    np.random.seed(42)
    torch.manual_seed(42)

    unsw_path = os.path.join(project_dir, "data", "nf_unsw_nb15_v2", "NF-UNSW-NB15-v2.csv")
    results_dir = os.path.join(project_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    print(f"Loading dataset from {unsw_path}...")
    df = pd.read_csv(unsw_path)

    # 1. Drop IP addresses
    drop_cols = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    label_cols = ['Label', 'Attack']
    feature_cols = [c for c in df.columns if c not in label_cols]
    print(f"Total features after dropping IP addresses: {len(feature_cols)}")

    y_attack = df['Attack'].values
    y_binary = df['Label'].values.astype(np.int32)
    idx_benign = np.where(y_attack == 'Benign')[0]
    np.random.shuffle(idx_benign)

    # Disjoint Benign split
    train_b_idx = idx_benign[:50000]
    val_b_idx = idx_benign[50000:60000]
    test_b_idx = idx_benign[60000:80000]

    heldout_classes = ['Analysis', 'Backdoor', 'DoS', 'Reconnaissance', 'Shellcode']

    print("\n" + "="*80)
    print("LEAKAGE & SETUP AUDIT (PART A1)")
    print("="*80)
    print(f"Benign Train Row Count: {len(train_b_idx)} (Index range: {train_b_idx[:3]}...{train_b_idx[-3:]})")
    print(f"Benign Val Row Count:   {len(val_b_idx)} (Index range: {val_b_idx[:3]}...{val_b_idx[-3:]})")
    print(f"Benign Test Row Count:  {len(test_b_idx)} (Index range: {test_b_idx[:3]}...{test_b_idx[-3:]})")
    disjoint_check = (
        len(set(train_b_idx).intersection(set(val_b_idx))) == 0 and
        len(set(train_b_idx).intersection(set(test_b_idx))) == 0 and
        len(set(val_b_idx).intersection(set(test_b_idx))) == 0
    )
    print(f"Benign Train, Val, Test are 100% DISJOINT: {disjoint_check}")

    for ac in heldout_classes:
        n_att = len(np.where(y_attack == ac)[0])
        print(f"Held-out Class '{ac}': {n_att} attack rows (0 in train, 0 in val)")

    X_all = df[feature_cols].values.astype(np.float32)

    # Fit Scaler on Benign Train ONLY
    scaler = NetFlowScaler()
    scaler.fit(X_all[train_b_idx])
    X_norm = scaler.transform(X_all)

    comparison_records = []

    print("\n" + "="*80)
    print("RUNNING LOAO EVALUATION (PLAIN AE, ISOLATION FOREST, OUR DAE+SRE+MAD)")
    print("="*80)

    for ac in heldout_classes:
        print(f"\n>>> Held-out Attack Class: {ac} <<<")
        idx_target_attack = np.where(y_attack == ac)[0]
        n_attack = len(idx_target_attack)

        # Train set (Benign Train 50k)
        X_train = X_norm[train_b_idx]
        # Val set (Benign Val 10k)
        X_val = X_norm[val_b_idx]

        # Test set (20k Benign Test + Attack Class rows)
        X_test = np.vstack([X_norm[test_b_idx], X_norm[idx_target_attack]])
        y_test = np.hstack([np.zeros(len(test_b_idx)), np.ones(n_attack)])

        # -----------------------------------------------------------------
        # 1. PLAIN AUTOENCODER (+ 95th Percentile Threshold Baseline)
        # -----------------------------------------------------------------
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
            val_ae_recon = torch.mean((ae(torch.tensor(X_val, dtype=torch.float32)) - torch.tensor(X_val, dtype=torch.float32))**2, dim=1).numpy()
            test_ae_recon = torch.mean((ae(torch.tensor(X_test, dtype=torch.float32)) - torch.tensor(X_test, dtype=torch.float32))**2, dim=1).numpy()

        # 95th percentile threshold on val
        th_ae_95 = np.percentile(val_ae_recon, 95)
        ae_preds = (test_ae_recon > th_ae_95).astype(int)

        auc_ae = roc_auc_score(y_test, test_ae_recon)
        p_ae, r_ae, _ = precision_recall_curve(y_test, test_ae_recon)
        pr_auc_ae = auc(r_ae, p_ae)
        tpr1_ae = calculate_tpr_at_fpr(y_test, test_ae_recon, 0.01)
        tpr5_ae = calculate_tpr_at_fpr(y_test, test_ae_recon, 0.05)

        ach_fpr_ae = np.mean(ae_preds[:len(test_b_idx)])
        ach_tpr_ae = np.mean(ae_preds[len(test_b_idx):])

        comparison_records.append({
            'Method': 'Plain_AE',
            'Heldout_Class': ac,
            'AUC': round(float(auc_ae), 4),
            'PR_AUC': round(float(pr_auc_ae), 4),
            'TPR@1%FPR': round(float(tpr1_ae), 4),
            'TPR@5%FPR': round(float(tpr5_ae), 4),
            'MAD_k': np.nan,
            'Achieved_FPR': round(float(ach_fpr_ae), 4),
            'Achieved_TPR': round(float(ach_tpr_ae), 4)
        })

        # -----------------------------------------------------------------
        # 2. ISOLATION FOREST BASELINE
        # -----------------------------------------------------------------
        iso = IsolationForest(n_estimators=100, contamination=0.05, random_state=42, n_jobs=-1)
        iso.fit(X_train)
        iso_scores = -iso.score_samples(X_test) # higher score = more anomalous

        auc_iso = roc_auc_score(y_test, iso_scores)
        p_iso, r_iso, _ = precision_recall_curve(y_test, iso_scores)
        pr_auc_iso = auc(r_iso, p_iso)
        tpr1_iso = calculate_tpr_at_fpr(y_test, iso_scores, 0.01)
        tpr5_iso = calculate_tpr_at_fpr(y_test, iso_scores, 0.05)

        iso_val_scores = -iso.score_samples(X_val)
        th_iso_95 = np.percentile(iso_val_scores, 95)
        iso_preds = (iso_scores > th_iso_95).astype(int)
        ach_fpr_iso = np.mean(iso_preds[:len(test_b_idx)])
        ach_tpr_iso = np.mean(iso_preds[len(test_b_idx):])

        comparison_records.append({
            'Method': 'Isolation_Forest',
            'Heldout_Class': ac,
            'AUC': round(float(auc_iso), 4),
            'PR_AUC': round(float(pr_auc_iso), 4),
            'TPR@1%FPR': round(float(tpr1_iso), 4),
            'TPR@5%FPR': round(float(tpr5_iso), 4),
            'MAD_k': np.nan,
            'Achieved_FPR': round(float(ach_fpr_iso), 4),
            'Achieved_TPR': round(float(ach_tpr_iso), 4)
        })

        # -----------------------------------------------------------------
        # 3. OUR METHODOLOGY (PyTorch DAE + SRE + MAD)
        # -----------------------------------------------------------------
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

        # Predict reconstruction errors on Benign Val
        X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
        dae.eval()
        with torch.no_grad():
            val_reconstructed = dae(X_val_tensor).numpy()

        # Fit SRECalculator variances on Benign Val
        sre_calc = SRECalculator()
        sre_calc.fit_benign_variances(X_val, val_reconstructed)
        val_sre_scores = sre_calc.compute_sre(X_val, val_reconstructed)

        # Tune MAD multiplier k in {2, 3, 4, 5} on Benign Val SRE scores
        best_k = 3.0
        best_diff = 999.0
        target_fpr_val = 0.05

        for k_cand in [2.0, 3.0, 4.0, 5.0]:
            mad_cand = MADThreshold(k=k_cand)
            mad_cand.fit(val_sre_scores)
            preds_val = mad_cand.predict(val_sre_scores)
            val_fpr = np.mean(preds_val)
            if abs(val_fpr - target_fpr_val) < best_diff:
                best_diff = abs(val_fpr - target_fpr_val)
                best_k = k_cand

        final_mad = MADThreshold(k=best_k)
        final_mad.fit(val_sre_scores)

        # Evaluate on Test Set
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
        with torch.no_grad():
            test_reconstructed = dae(X_test_tensor).numpy()
        test_sre_scores = sre_calc.compute_sre(X_test, test_reconstructed)

        auc_dae = roc_auc_score(y_test, test_sre_scores)
        p_dae, r_dae, _ = precision_recall_curve(y_test, test_sre_scores)
        pr_auc_dae = auc(r_dae, p_dae)
        tpr1_dae = calculate_tpr_at_fpr(y_test, test_sre_scores, 0.01)
        tpr5_dae = calculate_tpr_at_fpr(y_test, test_sre_scores, 0.05)

        dae_preds = final_mad.predict(test_sre_scores)
        ach_fpr_dae = np.mean(dae_preds[:len(test_b_idx)])
        ach_tpr_dae = np.mean(dae_preds[len(test_b_idx):])

        comparison_records.append({
            'Method': 'Our_DAE_SRE_MAD',
            'Heldout_Class': ac,
            'AUC': round(float(auc_dae), 4),
            'PR_AUC': round(float(pr_auc_dae), 4),
            'TPR@1%FPR': round(float(tpr1_dae), 4),
            'TPR@5%FPR': round(float(tpr5_dae), 4),
            'MAD_k': float(best_k),
            'Achieved_FPR': round(float(ach_fpr_dae), 4),
            'Achieved_TPR': round(float(ach_tpr_dae), 4)
        })

        print(f"  Plain AE    : AUC={auc_ae:.4f} | PR-AUC={pr_auc_ae:.4f} | TPR@1%={tpr1_ae:.4f} | TPR@5%={tpr5_ae:.4f} | Achieved FPR={ach_fpr_ae:.4f}, TPR={ach_tpr_ae:.4f}")
        print(f"  IsoForest   : AUC={auc_iso:.4f} | PR-AUC={pr_auc_iso:.4f} | TPR@1%={tpr1_iso:.4f} | TPR@5%={tpr5_iso:.4f} | Achieved FPR={ach_fpr_iso:.4f}, TPR={ach_tpr_iso:.4f}")
        print(f"  OUR DAE+SRE : AUC={auc_dae:.4f} | PR-AUC={pr_auc_dae:.4f} | TPR@1%={tpr1_dae:.4f} | TPR@5%={tpr5_dae:.4f} | MAD k={best_k:.1f} -> Achieved FPR={ach_fpr_dae:.4f}, TPR={ach_tpr_dae:.4f}")

    comp_df = pd.DataFrame(comparison_records)
    comp_path = os.path.join(results_dir, "comparison_loao.csv")
    comp_df.to_csv(comp_path, index=False)
    print(f"\nSuccessfully saved LOAO comparison table to {comp_path}")

    # -----------------------------------------------------------------
    # PART A3: MIXED TEST SET EVALUATION (ALL 5 ATTACK CLASSES)
    # -----------------------------------------------------------------
    print("\n" + "="*80)
    print("MIXED TEST SET EVALUATION (PART A3)")
    print("="*80)
    idx_all_attacks = np.where(y_attack != 'Benign')[0]
    X_mixed = np.vstack([X_norm[test_b_idx], X_norm[idx_all_attacks]])
    y_mixed = np.hstack([np.zeros(len(test_b_idx)), np.ones(len(idx_all_attacks))])
    mixed_attack_labels = y_attack[idx_all_attacks]

    # Evaluate Our DAE+SRE+MAD on Mixed Test Set
    X_mixed_tensor = torch.tensor(X_mixed, dtype=torch.float32)
    with torch.no_grad():
        mixed_reconstructed = dae(X_mixed_tensor).numpy()
    mixed_sre_scores = sre_calc.compute_sre(X_mixed, mixed_reconstructed)
    mixed_preds = final_mad.predict(mixed_sre_scores)

    overall_auc = roc_auc_score(y_mixed, mixed_sre_scores)
    overall_fpr = np.mean(mixed_preds[:len(test_b_idx)])
    print(f"Mixed Test Set Total Flows: {len(y_mixed)} (20,000 Benign + {len(idx_all_attacks)} Attacks)")
    print(f"Overall Mixed Test Set AUROC: {overall_auc:.4f}")
    print(f"Overall Mixed Test Set FPR  : {overall_fpr:.4f}")
    print("\nPer-Attack-Class Recall on Mixed Test Set (OUR DAE+SRE+MAD):")
    attack_preds = mixed_preds[len(test_b_idx):]
    for ac in heldout_classes:
        mask = (mixed_attack_labels == ac)
        n_class = np.sum(mask)
        n_det = np.sum(attack_preds[mask])
        recall = n_det / n_class if n_class > 0 else 0.0
        print(f"  {ac:15s}: {n_det:6d} / {n_class:6d} detected | Recall = {recall:.4f}")

if __name__ == "__main__":
    run_experiments()
