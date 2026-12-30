import os
import sys
import numpy as np
import pandas as pd
import torch

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Add parent directory to sys.path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.insert(0, project_dir)

from src.preprocessing.scaler import NetFlowScaler
from src.models.dae_model import DenoisingAutoencoder
from src.models.sre_calculator import SRECalculator
from src.threshold.mad_threshold import MADThreshold
from src.explanation.xai_attribution import FeatureAttributionCalculator
from src.explanation.behavior_generator import BehaviorSentenceGenerator
from src.explanation.mitre_rag import NumpyCosineStore
from src.explanation.evidence_verifier import EvidenceVerifier

def run_stage3_2_and_3_3():
    print("================================================================================")
    print("STAGE 3.2 (BEHAVIOR DESCRIPTIONS) & STAGE 3.3 (RETRIEVAL + VERIFICATION)")
    print("================================================================================\n")

    unsw_path = os.path.join(project_dir, "data", "nf_unsw_nb15_v2", "NF-UNSW-NB15-v2.csv")
    mitre_json_path = os.path.join(project_dir, "data", "mitre_attack_parsed.json")
    res_dir = os.path.join(project_dir, "results")
    os.makedirs(res_dir, exist_ok=True)

    df_unsw = pd.read_csv(unsw_path)

    drop_cols = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR']
    df_unsw = df_unsw.drop(columns=[c for c in drop_cols if c in df_unsw.columns])

    label_cols = ['Label', 'Attack']
    feature_cols = [c for c in df_unsw.columns if c not in label_cols]
    y_attack = df_unsw['Attack'].values

    # Fit Scaler and DAE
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

    xai = FeatureAttributionCalculator(sre_calc, feature_cols)
    gen = BehaviorSentenceGenerator(feature_cols)

    with torch.no_grad():
        all_recon = dae(torch.tensor(X_norm, dtype=torch.float32)).numpy()
    all_sre = sre_calc.compute_sre(X_norm, all_recon)

    flagged_mask = (all_sre > base_th)
    all_classes = np.unique(y_attack)

    samples_per_class = {}
    for cls in all_classes:
        cls_mask = (y_attack == cls) & flagged_mask
        cls_indices = np.where(cls_mask)[0]
        label_name = "Benign FP" if cls == 'Benign' else cls
        
        if len(cls_indices) > 0:
            np.random.seed(42)
            n_select = min(100, len(cls_indices))
            sel_idx = np.random.choice(cls_indices, size=n_select, replace=False)
            samples_per_class[label_name] = sel_idx

    # Collect 1000 flagged flows data
    flow_data = []

    for cls_name, idx_list in samples_per_class.items():
        for idx in idx_list:
            res = xai.compute_attribution_single(X_norm[idx], all_recon[idx], top_k=41)
            b_info = gen.generate_behavior_summary(X_norm[idx], res)

            # Extract 10-dim group shares
            grp_shares = {g: 0.0 for g in gen.groups_def.keys()}
            grp_z_sums = {g: [] for g in gen.groups_def.keys()}
            
            for _, row in res['full_attributions'].iterrows():
                f_name = row['feature']
                pct = row['contribution_pct']
                g_name = gen.feat_to_group.get(f_name, None)
                if g_name in grp_shares:
                    grp_shares[g_name] += pct
                    f_idx = feature_cols.index(f_name)
                    grp_z_sums[g_name].append(X_norm[idx, f_idx])

            grp_z_avg = {g: float(np.mean(z)) if len(z)>0 else 0.0 for g, z in grp_z_sums.items()}

            rec = {
                'Class': cls_name,
                'Flow_Index': idx,
                'Total_SRE': res['total_sre'],
                'Log_SRE': np.log(res['total_sre'] + 1e-6),
                'Behavior_Summary': b_info['full_summary'],
                'Behavior_Sentence': b_info['behavior_sentence'],
                'Is_Likely_Benign': b_info['is_likely_benign_hint']
            }
            for g in grp_shares:
                rec[f"share_{g}"] = grp_shares[g]
                rec[f"z_{g}"] = grp_z_avg[g]
            
            flow_data.append(rec)

    df_all_flows = pd.DataFrame(flow_data)

    # =========================================================================
    # STAGE 3.2: ENHANCED CLASSIFIER ANALYSIS (WITH DIRECTION & CONFUSION MATRIX)
    # =========================================================================
    print("================================================================================")
    print("STAGE 3.2: ENHANCED CLASSIFIER ANALYSIS (WITH DIRECTION & LOG-SRE)")
    print("================================================================================\n")

    share_cols = [c for c in df_all_flows.columns if c.startswith('share_')]
    z_cols = [c for c in df_all_flows.columns if c.startswith('z_')]

    y_labels = df_all_flows['Class'].values
    class_order = sorted(np.unique(y_labels))

    # A. Baseline Classifier (Group Shares Only - 10D)
    X_shares = df_all_flows[share_cols].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf = LogisticRegression(max_iter=1000, random_state=42)

    y_true_s, y_pred_s = [], []
    for tr_idx, val_idx in skf.split(X_shares, y_labels):
        clf.fit(X_shares[tr_idx], y_labels[tr_idx])
        y_true_s.extend(y_labels[val_idx])
        y_pred_s.extend(clf.predict(X_shares[val_idx]))

    acc_shares = accuracy_score(y_true_s, y_pred_s)
    cm_shares = confusion_matrix(y_true_s, y_pred_s, labels=class_order)

    print(f"1. Group Shares Only (10D) 5-Fold CV Accuracy: {acc_shares*100:.2f}%")
    print("\nConfusion Matrix (Group Shares Only):")
    print(pd.DataFrame(cm_shares, index=class_order, columns=class_order).to_string())

    # B. Enhanced Classifier (Group Shares + Signed Group Deviations + Log SRE - 21D)
    X_enhanced = np.hstack([df_all_flows[share_cols].values, df_all_flows[z_cols].values, df_all_flows[['Log_SRE']].values])
    y_true_e, y_pred_e = [], []

    for tr_idx, val_idx in skf.split(X_enhanced, y_labels):
        clf.fit(X_enhanced[tr_idx], y_labels[tr_idx])
        y_true_e.extend(y_labels[val_idx])
        y_pred_e.extend(clf.predict(X_enhanced[val_idx]))

    acc_enhanced = accuracy_score(y_true_e, y_pred_e)
    cm_enhanced = confusion_matrix(y_true_e, y_pred_e, labels=class_order)

    print(f"\n2. Enhanced Classifier (Group Shares + Signed Z-Deviations + Log-SRE, 21D) Accuracy: {acc_enhanced*100:.2f}%")
    print("\nConfusion Matrix (Enhanced Features):")
    print(pd.DataFrame(cm_enhanced, index=class_order, columns=class_order).to_string())

    print("\nPer-Class Recall Comparison:")
    rep_s = classification_report(y_true_s, y_pred_s, output_dict=True)
    rep_e = classification_report(y_true_e, y_pred_e, output_dict=True)

    rec_comp = []
    for cls in class_order:
        rec_comp.append({
            'Class': cls,
            'Shares_Only_Recall': round(rep_s[cls]['recall'], 3),
            'Enhanced_Recall': round(rep_e[cls]['recall'], 3),
            'Delta_Recall': round(rep_e[cls]['recall'] - rep_s[cls]['recall'], 3)
        })
    print(pd.DataFrame(rec_comp).to_string(index=False))

    if acc_enhanced > acc_shares:
        print(f"\nConclusion: Adding directional signed z-deviations IMPROVES CV accuracy from {acc_shares*100:.2f}% to {acc_enhanced*100:.2f}% (+{(acc_enhanced-acc_shares)*100:.2f}%).")
    else:
        print(f"\nConclusion: Directional signed z-deviations do NOT significantly improve overall classification accuracy ({acc_enhanced*100:.2f}% vs {acc_shares*100:.2f}%).")

    # 5 Example Behavior Sentences Per Class
    print("\n--- STAGE 3.2: 5 EXAMPLE BEHAVIOR SENTENCES PER CLASS ---")
    behavior_examples = []
    for cls in class_order:
        sub_df = df_all_flows[df_all_flows['Class'] == cls].head(5)
        for idx, row in sub_df.iterrows():
            behavior_examples.append({
                'Class': cls,
                'Flow_Index': row['Flow_Index'],
                'Behavior_Summary': row['Behavior_Summary']
            })

    df_ex = pd.DataFrame(behavior_examples)
    df_ex.to_csv(os.path.join(res_dir, "stage3_behavior_examples.csv"), index=False)
    print(f"Saved behavior sentence examples to {res_dir}/stage3_behavior_examples.csv")

    for cls in class_order[:4]:
        print(f"\n[{cls}] Example Sentence 1:")
        print(df_all_flows[df_all_flows['Class'] == cls]['Behavior_Summary'].values[0])

    # =========================================================================
    # STAGE 3.3: RETRIEVAL, EVIDENCE VERIFICATION & ABSTENTION
    # =========================================================================
    print("\n================================================================================")
    print("STAGE 3.3: RETRIEVAL, EVIDENCE VERIFICATION & ABSTENTION ENGINE")
    print("================================================================================\n")

    # Kill running background task-979 if any
    print("1. Initializing NumPy Cosine Store with active MITRE techniques...")
    vector_store = NumpyCosineStore(mitre_json_path)
    print(f"Loaded {len(vector_store.techniques)} active MITRE techniques into vector store.")

    allowed_tactics = ['Reconnaissance', 'Discovery', 'Credential Access', 'Lateral Movement', 'Command and Control', 'Exfiltration', 'Impact', 'Initial Access']

    # Pre-compute query retrieval results ONCE for all 1000 flows to speed up tuning
    print("2. Pre-computing RAG candidate retrievals for all flagged flows...")
    precomputed_cands = []
    for i_f in range(len(df_all_flows)):
        sum_text = df_all_flows.iloc[i_f]['Behavior_Summary']
        cands = vector_store.query(sum_text, allowed_tactics=allowed_tactics, top_k=5)
        precomputed_cands.append(cands)

    df_all_flows['Precomputed_Cands'] = precomputed_cands

    # 2. Split flagged flows 50/50 into Dev and Test
    np.random.seed(42)
    indices_all = np.arange(len(df_all_flows))
    np.random.shuffle(indices_all)

    dev_idx = indices_all[:500]
    test_idx = indices_all[500:]

    df_dev = df_all_flows.iloc[dev_idx].reset_index(drop=True)
    df_test = df_all_flows.iloc[test_idx].reset_index(drop=True)

    # Target Mapping for agreed classes
    agreed_mappings = {
        'DoS': ['T1498', 'T1499'],
        'Reconnaissance': ['T1595', 'T1046'],
        'Exploits': ['T1190']
    }

    # 3. Tune tau_sim and delta on Dev Split
    print("\n3. Tuning threshold parameters (tau_sim, delta) on Dev Split...")
    best_tau, best_delta = 0.55, 0.04
    best_dev_score = -1.0

    tau_candidates = [0.45, 0.50, 0.55, 0.60]
    delta_candidates = [0.02, 0.04, 0.06]

    for tau_sim in tau_candidates:
        for delta in delta_candidates:
            verifier_tune = EvidenceVerifier(tau_sim=tau_sim, delta=delta)
            
            non_abstained = 0
            correct_mappings = 0
            benign_fp_abstains = 0
            total_benign_fps = 0

            for _, row in df_dev.iterrows():
                b_dict = {
                    'behavior_sentence': row['Behavior_Sentence'],
                    'top_non_testbed_group': row.get('share_volume', 0.0),
                    'is_likely_benign_hint': row['Is_Likely_Benign']
                }
                cands = row['Precomputed_Cands']
                v_res = verifier_tune.verify_and_decide(b_dict, cands)

                cls = row['Class']
                if cls == 'Benign FP':
                    total_benign_fps += 1
                    if v_res['decision'] == 'ABSTAIN':
                        benign_fp_abstains += 1
                else:
                    if v_res['decision'] == 'ACCEPT':
                        non_abstained += 1
                        if cls in agreed_mappings:
                            acc_id = v_res['accepted_mitre']['id']
                            if any(target in acc_id for target in agreed_mappings[cls]):
                                correct_mappings += 1

            benign_fp_abstain_rate = benign_fp_abstains / max(1, total_benign_fps)
            hit_rate = correct_mappings / max(1, non_abstained)
            dev_score = hit_rate + 2.0 * benign_fp_abstain_rate

            if dev_score > best_dev_score:
                best_dev_score = dev_score
                best_tau = tau_sim
                best_delta = delta

    print(f"Optimal Parameters Tuned on Dev Split: tau_sim = {best_tau}, delta = {best_delta}\n")

    # 4. Evaluate on Test Split
    verifier_final = EvidenceVerifier(tau_sim=best_tau, delta=best_delta)

    test_records = []
    for _, row in df_test.iterrows():
        b_dict = {
            'behavior_sentence': row['Behavior_Sentence'],
            'top_non_testbed_group': row.get('share_volume', 0.0),
            'is_likely_benign_hint': row['Is_Likely_Benign']
        }
        cands = row['Precomputed_Cands']
        v_res = verifier_final.verify_and_decide(b_dict, cands)

        rec = {
            'Class': row['Class'],
            'Flow_Index': row['Flow_Index'],
            'Decision': v_res['decision'],
            'Reason': v_res['reason'],
            'Accepted_MITRE_ID': v_res['accepted_mitre']['id'] if v_res['accepted_mitre'] else 'ABSTAINED',
            'Accepted_MITRE_Name': v_res['accepted_mitre']['name'] if v_res['accepted_mitre'] else 'N/A',
            'Top1_Similarity': cands[0]['similarity'] if cands else 0.0
        }
        test_records.append(rec)

    df_test_res = pd.DataFrame(test_records)

    # Calculate per-class Abstention Rates & Agreed Mapping Hit Rates
    summary_list = []
    for cls in class_order:
        sub_cls = df_test_res[df_test_res['Class'] == cls]
        n_total = len(sub_cls)
        n_abstain = len(sub_cls[sub_cls['Decision'] == 'ABSTAIN'])
        n_accept = n_total - n_abstain
        abstain_rate = (n_abstain / n_total) * 100.0 if n_total > 0 else 0.0

        hit_cnt = 0
        if cls in agreed_mappings and n_accept > 0:
            accepted_rows = sub_cls[sub_cls['Decision'] == 'ACCEPT']
            for _, r in accepted_rows.iterrows():
                if any(target in r['Accepted_MITRE_ID'] for target in agreed_mappings[cls]):
                    hit_cnt += 1
            hit_rate = (hit_cnt / n_accept) * 100.0
        else:
            hit_rate = np.nan

        summary_list.append({
            'Class': cls,
            'Total_Test_Flows': n_total,
            'Abstained_Count': n_abstain,
            'Accepted_Count': n_accept,
            'Abstention_Rate_%': round(abstain_rate, 1),
            'Agreed_Mapping_Hit_Rate_%': round(hit_rate, 1) if not np.isnan(hit_rate) else 'N/A'
        })

    df_summary = pd.DataFrame(summary_list)
    print("--- STAGE 3.3 TEST SPLIT PERFORMANCE BY CLASS ---")
    print(df_summary.to_string(index=False))

    # Precision vs Coverage Curve Table
    print("\n--- PRECISION VS COVERAGE CURVE (TEST SPLIT) ---")
    cov_thresholds = [0.40, 0.50, 0.55, 0.60, 0.65, 0.70]
    p_vs_c_records = []

    for t_val in cov_thresholds:
        v_temp = EvidenceVerifier(tau_sim=t_val, delta=0.04)
        n_cov, n_correct_cov = 0, 0
        
        for _, row in df_test.iterrows():
            cls = row['Class']
            if cls in agreed_mappings:
                b_dict = {
                    'behavior_sentence': row['Behavior_Sentence'],
                    'top_non_testbed_group': row.get('share_volume', 0.0),
                    'is_likely_benign_hint': row['Is_Likely_Benign']
                }
                cands = row['Precomputed_Cands']
                v_res = v_temp.verify_and_decide(b_dict, cands)
                
                if v_res['decision'] == 'ACCEPT':
                    n_cov += 1
                    if any(target in v_res['accepted_mitre']['id'] for target in agreed_mappings[cls]):
                        n_correct_cov += 1

        total_agreed = len(df_test[df_test['Class'].isin(agreed_mappings.keys())])
        cov_pct = (n_cov / total_agreed) * 100.0 if total_agreed > 0 else 0.0
        prec_pct = (n_correct_cov / n_cov) * 100.0 if n_cov > 0 else 100.0

        p_vs_c_records.append({
            'Similarity_Threshold_tau_sim': t_val,
            'Coverage_%': round(cov_pct, 1),
            'Precision_%': round(prec_pct, 1),
            'Covered_Flows': n_cov,
            'Correct_Mappings': n_correct_cov
        })

    df_pvc = pd.DataFrame(p_vs_c_records)
    print(df_pvc.to_string(index=False))

    df_test_res.to_csv(os.path.join(res_dir, "stage3_3_verification_results.csv"), index=False)
    print(f"\nSaved detailed verification results to {res_dir}/stage3_3_verification_results.csv")

if __name__ == "__main__":
    run_stage3_2_and_3_3()
