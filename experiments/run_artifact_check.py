import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, roc_curve

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.insert(0, project_dir)

from src.preprocessing.scaler import NetFlowScaler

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
            nn.Linear(in_dim, 32), nn.LeakyReLU(0.2),
            nn.Linear(32, 16), nn.LeakyReLU(0.2)
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32), nn.LeakyReLU(0.2),
            nn.Linear(32, in_dim)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

def run_artifact_check():
    np.random.seed(42)
    torch.manual_seed(42)

    unsw_path = os.path.join(project_dir, "data", "nf_unsw_nb15_v2", "NF-UNSW-NB15-v2.csv")
    res_dir = os.path.join(project_dir, "results")
    os.makedirs(res_dir, exist_ok=True)

    df = pd.read_csv(unsw_path)

    # Drop IP addresses
    drop_cols = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    label_cols = ['Label', 'Attack']
    all_feature_cols = [c for c in df.columns if c not in label_cols]

    y_attack = df['Attack'].values
    y_binary = df['Label'].values.astype(np.int32)
    idx_benign = np.where(y_attack == 'Benign')[0]
    np.random.shuffle(idx_benign)

    train_b_idx = idx_benign[:50000]
    val_b_idx = idx_benign[50000:60000]
    test_b_idx = idx_benign[60000:80000]

    heldout_classes = ['Analysis', 'Backdoor', 'DoS', 'Reconnaissance', 'Shellcode']

    print("=================== PART A4: ARTIFACT CHECK (SUSPICIOUS FEATURES REMOVED) ===================")
    top3_remove = ['MIN_TTL', 'MAX_TTL', 'MIN_IP_PKT_LEN']
    top5_remove = ['MIN_TTL', 'MAX_TTL', 'MIN_IP_PKT_LEN', 'L4_SRC_PORT', 'L4_DST_PORT']

    feat_subsets = {
        'All_41_Features': all_feature_cols,
        'Without_Top3_Artifacts': [c for c in all_feature_cols if c not in top3_remove],
        'Without_Top5_Artifacts': [c for c in all_feature_cols if c not in top5_remove]
    }

    artifact_results = []

    for sub_name, cols in feat_subsets.items():
        print(f"\n--- Subset: {sub_name} ({len(cols)} features) ---")
        X_sub = df[cols].values.astype(np.float32)
        scaler = NetFlowScaler()
        scaler.fit(X_sub[train_b_idx])
        X_sub_norm = scaler.transform(X_sub)
        
        for attack_class in heldout_classes:
            idx_target_attack = np.where(y_attack == attack_class)[0]
            
            X_tr = X_sub_norm[train_b_idx]
            X_te = np.vstack([X_sub_norm[test_b_idx], X_sub_norm[idx_target_attack]])
            y_te = np.hstack([np.zeros(len(test_b_idx)), np.ones(len(idx_target_attack))])
            
            ae = PlainAutoencoder(in_dim=X_tr.shape[1])
            opt = optim.Adam(ae.parameters(), lr=1e-3)
            crit = nn.MSELoss()
            loader = torch.utils.data.DataLoader(torch.tensor(X_tr, dtype=torch.float32), batch_size=256, shuffle=True)
            
            ae.train()
            for _ in range(10):
                for b in loader:
                    opt.zero_grad()
                    l = crit(ae(b), b)
                    l.backward()
                    opt.step()
                    
            ae.eval()
            with torch.no_grad():
                scores = torch.mean((ae(torch.tensor(X_te, dtype=torch.float32)) - torch.tensor(X_te, dtype=torch.float32))**2, dim=1).numpy()
                
            auc_sc = roc_auc_score(y_te, scores)
            p, r, _ = precision_recall_curve(y_te, scores)
            pr_auc_sc = auc(r, p)
            tpr1 = calculate_tpr_at_fpr(y_te, scores, 0.01)
            tpr5 = calculate_tpr_at_fpr(y_te, scores, 0.05)
            
            artifact_results.append({
                'Feature_Subset': sub_name,
                'Feature_Count': len(cols),
                'Heldout_Class': attack_class,
                'AUC': round(float(auc_sc), 4),
                'PR_AUC': round(float(pr_auc_sc), 4),
                'TPR@1%FPR': round(float(tpr1), 4),
                'TPR@5%FPR': round(float(tpr5), 4)
            })
            print(f"{attack_class:15s} | AUC: {auc_sc:.4f} | PR-AUC: {pr_auc_sc:.4f} | TPR@1%: {tpr1:.4f} | TPR@5%: {tpr5:.4f}")

    art_df = pd.DataFrame(artifact_results)
    art_df.to_csv(os.path.join(res_dir, "baseline_artifact_check.csv"), index=False)
    print("\nSaved artifact check results to results/baseline_artifact_check.csv")

if __name__ == "__main__":
    run_artifact_check()
