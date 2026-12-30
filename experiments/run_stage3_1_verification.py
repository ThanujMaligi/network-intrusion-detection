import os
import sys
import numpy as np
import pandas as pd
import torch

# Add parent directory to sys.path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.insert(0, project_dir)

from src.preprocessing.scaler import NetFlowScaler
from src.models.dae_model import DenoisingAutoencoder
from src.models.sre_calculator import SRECalculator
from src.threshold.mad_threshold import MADThreshold
from src.explanation.xai_attribution import FeatureAttributionCalculator

def run_stage3_1_verification():
    print("================================================================================")
    print("STAGE 3.1 VERIFICATION: FEATURE ATTRIBUTION (XAI VARIANCE SCORE ENGINE)")
    print("================================================================================\n")

    unsw_path = os.path.join(project_dir, "data", "nf_unsw_nb15_v2", "NF-UNSW-NB15-v2.csv")
    df_unsw = pd.read_csv(unsw_path)

    drop_cols = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR']
    df_unsw = df_unsw.drop(columns=[c for c in drop_cols if c in df_unsw.columns])

    label_cols = ['Label', 'Attack']
    feature_cols = [c for c in df_unsw.columns if c not in label_cols]
    y_attack = df_unsw['Attack'].values

    # Train DAE on Benign flows
    np.random.seed(42)
    torch.manual_seed(42)

    idx_benign = np.where(y_attack == 'Benign')[0]
    np.random.shuffle(idx_benign)

    train_b = idx_benign[:100000]
    val_a_b = idx_benign[100000:110000]
    val_b_b = idx_benign[110000:120000]

    X_raw = df_unsw[feature_cols].values.astype(np.float32)
    scaler = NetFlowScaler()
    scaler.fit(X_raw[train_b])
    X_norm = scaler.transform(X_raw)

    X_tr = X_norm[train_b]
    X_val_a = X_norm[val_a_b]
    X_val_b = X_norm[val_b_b]

    dae = DenoisingAutoencoder(in_dim=len(feature_cols), latent_dim=16, hidden_dim=32, noise_factor=0.1)
    opt = torch.optim.Adam(dae.parameters(), lr=1e-3)
    crit = torch.nn.MSELoss()
    loader = torch.utils.data.DataLoader(torch.tensor(X_tr, dtype=torch.float32), batch_size=256, shuffle=True)

    dae.train()
    for _ in range(10):
        for b in loader:
            opt.zero_grad()
            l = crit(dae(b), b)
            l.backward()
            opt.step()

    dae.eval()
    with torch.no_grad():
        recon_val_a = dae(torch.tensor(X_val_a, dtype=torch.float32)).numpy()
        recon_val_b = dae(torch.tensor(X_val_b, dtype=torch.float32)).numpy()

    sre_calc = SRECalculator(percentile_cap=99.9)
    sre_calc.fit_benign_variances(X_val_a, recon_val_a)
    val_b_sre = sre_calc.compute_sre(X_val_b, recon_val_b)

    mad = MADThreshold(k=7.0)
    mad.fit(val_b_sre)
    base_th = mad.threshold_

    print(f"Benign Validation Threshold (tau_base): {base_th:.4f}\n")

    xai = FeatureAttributionCalculator(sre_calc, feature_cols)

    target_attacks = ['DoS', 'Exploits', 'Generic', 'Reconnaissance', 'Shellcode']

    attr_summary_records = []

    for att in target_attacks:
        idx_att = np.where(y_attack == att)[0]
        if len(idx_att) == 0:
            continue
        sample_idx = idx_att[0]
        x_sample = X_norm[sample_idx]

        with torch.no_grad():
            x_recon = dae(torch.tensor(x_sample, dtype=torch.float32)).numpy()

        res = xai.compute_attribution_single(x_sample, x_recon, top_k=5)

        print(f"--- ATTACK CLASS: {att} (Sample Index: {sample_idx}, SRE Score: {res['total_sre']:.4f}) ---")
        top_str_list = []
        for rank, item in enumerate(res['top_features'], 1):
            top_str_list.append(f"{item['feature']} ({item['contribution_pct']:.1f}%)")
            print(f"  Rank {rank}: {item['feature']:<28} | Contrib: {item['contribution_pct']:5.1f}% | Orig: {item['orig_value']:7.3f} | Recon: {item['recon_value']:7.3f}")
        print()

        attr_summary_records.append({
            'Attack_Class': att,
            'Sample_Index': sample_idx,
            'Total_SRE': round(res['total_sre'], 4),
            'Top_5_Attributions': ", ".join(top_str_list)
        })

    df_out = pd.DataFrame(attr_summary_records)
    res_path = os.path.join(project_dir, "results", "stage3_1_xai_attributions.csv")
    df_out.to_csv(res_path, index=False)
    print(f"Saved Stage 3.1 attribution breakdown to {res_path}")

if __name__ == "__main__":
    run_stage3_1_verification()
