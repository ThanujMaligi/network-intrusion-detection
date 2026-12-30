import os
import sys
import numpy as np
import pandas as pd
import torch
from collections import Counter

project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_dir)

from src.preprocessing.scaler import NetFlowScaler
from src.preprocessing.data_loader import DEFAULT_FEATURE_COLS
from src.models.dae_model import DenoisingAutoencoder
from src.models.sre_calculator import SRECalculator
from src.explanation.xai_attribution import FeatureAttributionCalculator
from src.explanation.behavior_generator import BehaviorSentenceGenerator
from src.explanation.evidence_verifier import EvidenceVerifier


def match_rule(sentence):
    if "volume" in sentence and "above" in sentence:
        return "T1498"
    elif "retransmission" in sentence and "above" in sentence:
        return "T1046"
    elif "packet sizes" in sentence:
        return "T1190"
    elif "duration" in sentence:
        return "T1095"
    return None


def compute_precision_table(df_flows, dataset_label, agreed_map):
    rules = ["T1498", "T1046", "T1190", "T1095"]
    rows = []

    # 1. Ungated Rules-Only: any of the 4 rules is accepted; precision = correct / all_accepted
    for policy_name, allowed_rules in [("Ungated_Rules", set(rules)), ("Gated_T1498_Only", {"T1498"})]:
        tot_acc, tot_corr = 0, 0
        benign_total, benign_abstained = 0, 0

        for tid in rules:
            if tid not in allowed_rules:
                continue
            acc_count, corr_count = 0, 0
            class_hist = Counter()
            for _, r in df_flows.iterrows():
                cls = r["True_Class"]
                sent = str(r["Behavior_Sentence"])
                is_bg = bool(r["Is_Likely_Benign_Hint"])
                if is_bg:
                    continue
                matched = match_rule(sent)
                if matched == tid:
                    acc_count += 1
                    class_hist[cls] += 1
                    if cls != "Benign FP" and tid in agreed_map.get(cls, set()):
                        corr_count += 1
            tot_acc += acc_count
            tot_corr += corr_count
            prec = (corr_count / acc_count * 100.0) if acc_count > 0 else 0.0
            rows.append({
                "Dataset": dataset_label,
                "Policy": policy_name,
                "Scope": f"Rule_{tid}",
                "Total_Test_Flows": len(df_flows),
                "Correct": corr_count,
                "All_Accepted": acc_count,
                "Wrong": acc_count - corr_count,
                "Test_Precision_%": round(prec, 1),
                "Class_Breakdown": str(dict(class_hist)) if class_hist else "None",
            })

        # Benign FP abstention under EvidenceVerifier (strict_benign=True)
        for _, r in df_flows.iterrows():
            cls = r["True_Class"]
            if cls == "Benign FP":
                benign_total += 1
                sent = str(r["Behavior_Sentence"])
                is_bg = bool(r["Is_Likely_Benign_Hint"])
                if is_bg or (match_rule(sent) not in allowed_rules):
                    benign_abstained += 1

        tot_prec = (tot_corr / tot_acc * 100.0) if tot_acc > 0 else 0.0
        rows.append({
            "Dataset": dataset_label,
            "Policy": policy_name,
            "Scope": "OVERALL_ALL_ACCEPTED",
            "Total_Test_Flows": len(df_flows),
            "Correct": tot_corr,
            "All_Accepted": tot_acc,
            "Wrong": tot_acc - tot_corr,
            "Test_Precision_%": round(tot_prec, 1),
            "Class_Breakdown": f"Benign_FP_Abstained={benign_abstained}/{benign_total}",
        })
    return rows


def main():
    res_dir = os.path.join(project_dir, "results")

    # 1. UNSW TEST-split from canonical results/mitre_test_per_flow.csv
    unsw_csv = os.path.join(res_dir, "mitre_test_per_flow.csv")
    df_unsw_mitre = pd.read_csv(unsw_csv)
    unsw_agreed = {
        "DoS": {"T1498"},
        "Reconnaissance": {"T1046"},
        "Exploits": {"T1190"},
    }
    records = compute_precision_table(df_unsw_mitre, "UNSW (mitre_test_per_flow.csv)", unsw_agreed)

    # 2. IDS2018 TEST-split evaluation (held-out IDS2018 test flows flagged by IDS2018 DAE+SRE)
    cache_ids = os.path.join(project_dir, "data", "cache_ids2018", "seed_43")
    X_tr = np.load(os.path.join(cache_ids, "X_train_b.npy"))[:100000]
    X_va = np.load(os.path.join(cache_ids, "X_val_a_b.npy"))
    X_vb = np.load(os.path.join(cache_ids, "X_val_b_b.npy"))
    X_tb = np.load(os.path.join(cache_ids, "X_test_b.npy"))
    attacks_ids = np.load(os.path.join(cache_ids, "attacks_dict.npy"), allow_pickle=True).item()

    scaler = NetFlowScaler().fit(X_tr)
    dae = DenoisingAutoencoder(in_dim=41, hidden_dims=[32, 16], latent_dim=8, noise_factor=0.15)
    dae.load_state_dict(torch.load(os.path.join(project_dir, "models", "dae_ids2018_seed_43.pt"), weights_only=True))

    X_va_n = scaler.transform(X_va)
    sre_calc = SRECalculator(eps=1e-8, percentile_cap=99.9).fit_benign_variances(X_va_n, dae.reconstruct(X_va_n))
    X_vb_n = scaler.transform(X_vb)
    scores_vb = sre_calc.compute_sre(X_vb_n, dae.reconstruct(X_vb_n))
    med = float(np.median(scores_vb))
    mad = float(np.median(np.abs(scores_vb - med))) or 1e-6
    tau = med + 4.5 * mad

    xai = FeatureAttributionCalculator(sre_calc, DEFAULT_FEATURE_COLS)
    bgen = BehaviorSentenceGenerator(DEFAULT_FEATURE_COLS)

    ids_rows = []
    np.random.seed(42)
    # Sample flagged Benign FPs from IDS2018 test benign
    X_tb_n = scaler.transform(X_tb[:50000])
    rec_tb = dae.reconstruct(X_tb_n)
    sre_tb = sre_calc.compute_sre(X_tb_n, rec_tb)
    fp_idx = np.where(sre_tb > tau)[0]
    for i in fp_idx[:50]:
        ares = xai.compute_attribution_single(X_tb_n[i], rec_tb[i], top_k=41)
        bsum = bgen.generate_behavior_summary(X_tb_n[i], ares)
        ids_rows.append({
            "True_Class": "Benign FP",
            "Behavior_Sentence": bsum["behavior_sentence"],
            "Is_Likely_Benign_Hint": bsum["is_likely_benign_hint"],
        })

    # Sample up to 50 flagged flows per IDS2018 attack class
    for cls_name, obj in sorted(attacks_ids.items()):
        X_a = obj["X"][:2000]
        X_a_n = scaler.transform(X_a)
        rec_a = dae.reconstruct(X_a_n)
        sre_a = sre_calc.compute_sre(X_a_n, rec_a)
        flg = np.where(sre_a > tau)[0]
        if len(flg) == 0:
            flg = np.argsort(sre_a)[::-1][: min(50, len(sre_a))]
        for i in flg[:50]:
            ares = xai.compute_attribution_single(X_a_n[i], rec_a[i], top_k=41)
            bsum = bgen.generate_behavior_summary(X_a_n[i], ares)
            ids_rows.append({
                "True_Class": cls_name,
                "Behavior_Sentence": bsum["behavior_sentence"],
                "Is_Likely_Benign_Hint": bsum["is_likely_benign_hint"],
            })

    df_ids_mitre = pd.DataFrame(ids_rows)
    ids_agreed = {
        "DDOS attack-HOIC": {"T1498"},
        "DDOS attack-LOIC-UDP": {"T1498"},
        "DDoS attacks-LOIC-HTTP": {"T1498"},
        "DoS attacks-GoldenEye": {"T1498"},
        "DoS attacks-Hulk": {"T1498"},
        "DoS attacks-SlowHTTPTest": {"T1498"},
        "DoS attacks-Slowloris": {"T1498"},
        "Brute Force -Web": {"T1190"},
        "Brute Force -XSS": {"T1190"},
        "SQL Injection": {"T1190"},
    }
    records.extend(compute_precision_table(df_ids_mitre, "IDS2018 (Held-Out Test)", ids_agreed))

    df_out = pd.DataFrame(records)
    out_csv = os.path.join(res_dir, "reconciled_mitre_test_precision.csv")
    df_out.to_csv(out_csv, index=False)
    print(df_out[["Dataset", "Policy", "Scope", "Total_Test_Flows", "Correct", "All_Accepted", "Test_Precision_%"]].to_string(index=False))
    print("\nSaved:", out_csv)


if __name__ == "__main__":
    main()
