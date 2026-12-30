import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, auc, roc_auc_score

def compute_tpr_at_benign_quantile_fpr(y_true, scores, target_fpr):
    """
    Binding Rule C2: Computes TPR at exact FPR where threshold is Q_benign(1 - target_fpr).
    y_true == 0 represents BENIGN test flows ONLY. Other attack classes are NEVER negatives.
    """
    idx_b = (y_true == 0)
    idx_a = (y_true == 1)
    if np.sum(idx_b) == 0 or np.sum(idx_a) == 0:
        return 0.0, 0.0

    threshold = float(np.quantile(scores[idx_b], 1.0 - target_fpr))
    tpr = float(np.mean(scores[idx_a] >= threshold))
    achieved_fpr = float(np.mean(scores[idx_b] >= threshold))
    return tpr, achieved_fpr

def bootstrap_tpr_ci(y_true, scores, target_fpr, n_bootstraps=500, seed=42):
    """
    Computes 95% Bootstrap Confidence Intervals over test flows.
    """
    np.random.seed(seed)
    idx_b = np.where(y_true == 0)[0]
    idx_a = np.where(y_true == 1)[0]
    
    if len(idx_b) == 0 or len(idx_a) == 0:
        return 0.0, 0.0

    boot_tprs = []
    for _ in range(n_bootstraps):
        boot_b = np.random.choice(idx_b, size=len(idx_b), replace=True)
        boot_a = np.random.choice(idx_a, size=len(idx_a), replace=True)

        boot_scores_b = scores[boot_b]
        boot_scores_a = scores[boot_a]

        th = float(np.quantile(boot_scores_b, 1.0 - target_fpr))
        tpr = float(np.mean(boot_scores_a >= th))
        boot_tprs.append(tpr)

    ci_low = float(np.percentile(boot_tprs, 2.5))
    ci_high = float(np.percentile(boot_tprs, 97.5))
    return ci_low, ci_high

def evaluate_detection_performance(scores_benign, scores_attack, target_fprs=[0.001, 0.005, 0.01, 0.05], calibrated_tau=None):
    """
    Evaluates detection metrics for a single attack class (or pooled attack set) vs benign test set.
    """
    scores_benign = np.nan_to_num(scores_benign, nan=0.0, posinf=1e6, neginf=0.0)
    scores_attack = np.nan_to_num(scores_attack, nan=0.0, posinf=1e6, neginf=0.0)

    y_eval = np.concatenate([np.zeros(len(scores_benign)), np.ones(len(scores_attack))])
    scores_eval = np.concatenate([scores_benign, scores_attack])

    auroc = float(roc_auc_score(y_eval, scores_eval))
    p, r, _ = precision_recall_curve(y_eval, scores_eval)
    pr_auc = float(auc(r, p))

    tpr_dict = {}
    for fpr in target_fprs:
        tpr, ach_fpr = compute_tpr_at_benign_quantile_fpr(y_eval, scores_eval, fpr)
        ci_low, ci_high = bootstrap_tpr_ci(y_eval, scores_eval, fpr, n_bootstraps=200)

        # Ceiling Cell Marking (Rule G4)
        if tpr >= 0.999:
            tpr_str = "ceiling: not informative"
        else:
            tpr_str = f"{tpr:.4f} [{ci_low:.4f}-{ci_high:.4f}]"

        fpr_pct_key = f"TPR_{fpr*100:.1f}%FPR"
        tpr_dict[fpr_pct_key] = tpr_str
        tpr_dict[f"raw_{fpr_pct_key}"] = tpr

    achieved_tpr, achieved_fpr = 0.0, 0.0
    if calibrated_tau is not None:
        achieved_tpr = float(np.mean(scores_attack >= calibrated_tau))
        achieved_fpr = float(np.mean(scores_benign >= calibrated_tau))

    res = {
        'AUROC': auroc,
        'PR_AUC': pr_auc,
        'Achieved_TPR_at_tau': achieved_tpr,
        'Achieved_FPR_at_tau': achieved_fpr
    }
    res.update(tpr_dict)
    return res

def summarize_multi_seed_results(raw_records, dataset_name="UNSW"):
    """
    Groups raw seed records into two separate clean summary tables:
    1. Per-Class vs Benign Test
    2. Pooled All Attacks vs Benign Test
    """
    df_raw = pd.DataFrame(raw_records)

    # Table 1: Per-Class Summary
    per_class_summary = []
    for (cls, model), grp in df_raw.groupby(['HeldOut_Class', 'Model']):
        per_class_summary.append({
            'Dataset': dataset_name,
            'HeldOut_Class': cls,
            'Model': model,
            'AUROC': f"{grp['AUROC'].mean():.4f} +/- {grp['AUROC'].std():.4f}",
            'PR_AUC': f"{grp['PR_AUC'].mean():.4f} +/- {grp['PR_AUC'].std():.4f}",
            'TPR_0.1%FPR': f"{grp['raw_TPR_0.1%FPR'].mean():.4f} +/- {grp['raw_TPR_0.1%FPR'].std():.4f}",
            'TPR_0.5%FPR': f"{grp['raw_TPR_0.5%FPR'].mean():.4f} +/- {grp['raw_TPR_0.5%FPR'].std():.4f}",
            'TPR_1.0%FPR': f"{grp['raw_TPR_1.0%FPR'].mean():.4f} +/- {grp['raw_TPR_1.0%FPR'].std():.4f}",
            'TPR_5.0%FPR': f"{grp['raw_TPR_5.0%FPR'].mean():.4f} +/- {grp['raw_TPR_5.0%FPR'].std():.4f}",
        })

    df_per_class = pd.DataFrame(per_class_summary).sort_values(by=['HeldOut_Class', 'Model'])

    # Table 2: Pooled All Attacks Summary
    pooled_df = df_raw[df_raw['HeldOut_Class'] == 'POOLED_ALL_ATTACKS']
    pooled_summary = []
    if len(pooled_df) > 0:
        for model, grp in pooled_df.groupby('Model'):
            pooled_summary.append({
                'Dataset': dataset_name,
                'Model': model,
                'AUROC': f"{grp['AUROC'].mean():.4f} +/- {grp['AUROC'].std():.4f}",
                'PR_AUC': f"{grp['PR_AUC'].mean():.4f} +/- {grp['PR_AUC'].std():.4f}",
                'TPR_0.1%FPR': f"{grp['raw_TPR_0.1%FPR'].mean():.4f} +/- {grp['raw_TPR_0.1%FPR'].std():.4f}",
                'TPR_0.5%FPR': f"{grp['raw_TPR_0.5%FPR'].mean():.4f} +/- {grp['raw_TPR_0.5%FPR'].std():.4f}",
                'TPR_1.0%FPR': f"{grp['raw_TPR_1.0%FPR'].mean():.4f} +/- {grp['raw_TPR_1.0%FPR'].std():.4f}",
                'TPR_5.0%FPR': f"{grp['raw_TPR_5.0%FPR'].mean():.4f} +/- {grp['raw_TPR_5.0%FPR'].std():.4f}",
            })
    df_pooled = pd.DataFrame(pooled_summary)

    return df_per_class, df_pooled
