import os
import sys
import json
import time
import numpy as np
import torch

project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_dir)

from src.preprocessing.scaler import NetFlowScaler
from src.preprocessing.data_loader import DEFAULT_FEATURE_COLS
from src.models.dae_model import DenoisingAutoencoder
from src.models.sre_calculator import SRECalculator
from src.explanation.xai_attribution import FeatureAttributionCalculator
from src.explanation.behavior_generator import BehaviorSentenceGenerator
from src.explanation.evidence_verifier import EvidenceVerifier
from src.explanation.tcp_decoder import get_derived_network_behavior
from src.llm.advisory_service import LLMAdvisoryService


def main():
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY environment variable must be set.")

    cache = os.path.join(project_dir, "data", "cache_unsw", "seed_42")
    X_tr = np.load(os.path.join(cache, "X_train_b.npy"))
    X_va = np.load(os.path.join(cache, "X_val_a_b.npy"))
    X_vb = np.load(os.path.join(cache, "X_val_b_b.npy"))
    X_tb = np.load(os.path.join(cache, "X_test_b.npy"))
    attacks = np.load(os.path.join(cache, "attacks_dict.npy"), allow_pickle=True).item()

    scaler = NetFlowScaler().fit(X_tr[:50000])
    dae = DenoisingAutoencoder(in_dim=41, hidden_dims=[32, 16], latent_dim=8, noise_factor=0.15)
    dae.load_state_dict(torch.load(os.path.join(project_dir, "models", "dae_unsw_seed_42.pt"), weights_only=True))

    sre_calc = SRECalculator(eps=1e-8, percentile_cap=99.9)
    X_va_n = scaler.transform(X_va)
    sre_calc.fit_benign_variances(X_va_n, dae.reconstruct(X_va_n))
    X_vb_n = scaler.transform(X_vb)
    scores_vb = sre_calc.compute_sre(X_vb_n, dae.reconstruct(X_vb_n))
    med = float(np.median(scores_vb))
    mad = float(np.median(np.abs(scores_vb - med))) or 1e-6
    tau = med + 4.5 * mad

    xai = FeatureAttributionCalculator(sre_calc, DEFAULT_FEATURE_COLS)
    bgen = BehaviorSentenceGenerator(DEFAULT_FEATURE_COLS)
    ver = EvidenceVerifier(min_precision=0.50)

    with open(os.path.join(project_dir, "data", "mitre_attack_parsed.json"), encoding="utf-8") as f:
        mitre_dict = {t["id"]: t for t in json.load(f) if "id" in t}

    # Pick 20 diverse flows: 5 DoS (preferring rule-accepted T1498), 5 Exploits, 5 Benign (2 high-SRE FPs + 3 normal), 5 Abstained (Recon/Fuzzers/etc.)
    selected = []

    # 1. 5 DoS flows (scan first 200 to include rule-accepted T1498 flows + abstained DoS if any)
    dos_X = attacks["DoS"]["X"]
    dos_accepted, dos_other = [], []
    for i in range(min(200, len(dos_X))):
        x_n = scaler.transform(dos_X[i : i + 1])
        rec = dae.reconstruct(x_n)
        sre = float(sre_calc.compute_sre(x_n, rec)[0])
        ares = xai.compute_attribution_single(x_n[0], rec[0], top_k=5)
        bsum = bgen.generate_behavior_summary(x_n[0], ares)
        reval = ver.evaluate_rule_candidate({"behavior_sentence": bsum["behavior_sentence"], "is_likely_benign_hint": not (sre > tau)})
        if reval["status"] == "ACCEPTED" and len(dos_accepted) < 4:
            dos_accepted.append(("DoS", i, dos_X[i]))
        elif len(dos_other) < 2:
            dos_other.append(("DoS", i, dos_X[i]))
        if len(dos_accepted) == 4 and len(dos_other) >= 1:
            break
    selected.extend((dos_accepted + dos_other)[:5])

    # 2. 5 Exploits flows
    exp_X = attacks["Exploits"]["X"]
    for i in [0, 10, 25, 50, 100]:
        selected.append(("Exploits", i, exp_X[i]))

    # 3. 5 Benign flows (first 2 high-SRE benign FPs with SRE > tau, plus 3 normal benign flows)
    X_tb_sub = X_tb[:2000]
    X_tb_n = scaler.transform(X_tb_sub)
    sre_tb = sre_calc.compute_sre(X_tb_n, dae.reconstruct(X_tb_n))
    fp_idx = np.where(sre_tb > tau)[0]
    norm_idx = np.where(sre_tb <= tau)[0]
    for idx in list(fp_idx[:2]) + list(norm_idx[:3]):
        selected.append(("Benign", int(idx), X_tb_sub[idx]))

    # 4. 5 Abstained flows from other attack classes
    for cls_name, idx in [("Reconnaissance", 0), ("Reconnaissance", 15), ("Fuzzers", 0), ("Shellcode", 0), ("Backdoor", 0)]:
        selected.append((cls_name, idx, attacks[cls_name]["X"][idx]))

    assert len(selected) == 20, f"Expected 20 alerts, got {len(selected)}"

    svc = LLMAdvisoryService(provider="gemini", model="gemini-3.5-flash-lite", strict_live=True)
    log_path = os.path.join(project_dir, "results", "llm_live_log.jsonl")

    guard_rejections = 0
    outside_set_count = 0

    with open(log_path, "w", encoding="utf-8") as fout:
        for alert_num, (true_cls, idx, raw) in enumerate(selected, 1):
            x_n = scaler.transform(raw.reshape(1, -1))
            rec = dae.reconstruct(x_n)
            sre = float(sre_calc.compute_sre(x_n, rec)[0])
            is_anom = sre > tau
            ares = xai.compute_attribution_single(x_n[0], rec[0], top_k=5)
            bsum = bgen.generate_behavior_summary(x_n[0], ares)
            reval = ver.evaluate_rule_candidate({
                "behavior_sentence": bsum["behavior_sentence"],
                "is_likely_benign_hint": not is_anom,
            })
            if not is_anom:
                reval = dict(reval)
                reval["technique_name"] = "Benign / No Attack Mapping Required"
                reval["display_label"] = "Benign / No Attack Mapping Required"

            cid = reval.get("candidate_id")
            mmeta = mitre_dict.get(cid) if cid else None
            derived = get_derived_network_behavior({DEFAULT_FEATURE_COLS[i]: float(raw[i]) for i in range(41)})

            ctx = {
                "flow_id": f"UNSW-{true_cls}-{idx}",
                "dataset": "UNSW",
                "sre_score": round(sre, 4),
                "tau_base": round(tau, 4),
                "sre_ratio": round(sre / tau, 2),
                "is_anomaly": is_anom,
                "behavior_sentence": bsum["behavior_sentence"],
                "derived_network_pattern": derived["derived_summary"],
                "decoded_tcp_flags": derived["decoded_flags"],
                "candidate_info": reval,
                "mitre_metadata": {
                    "id": mmeta["id"], "name": mmeta["name"], "tactics": mmeta.get("tactics", [])
                } if mmeta else None,
                "top_attributions": ares["top_features"][:5],
            }

            t0 = time.time()
            res = svc.generate_advisory_json(ctx)
            dt = time.time() - t0

            if res["guard_triggered"]:
                guard_rejections += 1
                if "outside verified set" in res["guard_reason"] or "Hallucinated" in res["guard_reason"] or "does not match" in res["guard_reason"]:
                    outside_set_count += 1

            entry = {
                "alert_index": alert_num,
                "true_class": true_cls,
                "flow_id": ctx["flow_id"],
                "sre_score": ctx["sre_score"],
                "tau_base": ctx["tau_base"],
                "is_anomaly": is_anom,
                "verified_status": reval["status"],
                "verified_candidate_id": cid or "ABSTAINED",
                "model_source": res["source"],
                "latency_sec": round(dt, 2),
                "prompt_sent": res["prompt_sent"],
                "raw_response": res["raw_output"],
                "guard_triggered": res["guard_triggered"],
                "guard_reason": res["guard_reason"],
                "error": res["error"],
                "final_advisory_json": res["advisory_json"],
            }
            fout.write(json.dumps(entry) + "\n")
            print(f"[{alert_num:02d}/20] {true_cls:14s} | {reval['status']:9s} ({cid or 'NONE':5s}) | guard={res['guard_triggered']} | {res['guard_reason']}", flush=True)

    print(f"\nSaved 20 live LLM alerts to {log_path}")
    print(f"Total Guard Rejections: {guard_rejections}/20 | Outside-Verified-Set Technique Mentions: {outside_set_count}/20")


if __name__ == "__main__":
    main()
