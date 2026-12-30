import os
import pandas as pd


class EvidenceVerifier:
    """
    Stage 3.3 & Stage 3.5: Strict Evidence Verification & Abstention Engine.
    Evaluates statistical behavioral rules against measured test-split precision
    (correct / all_accepted) and enforces a >= 50% display policy.
    Any candidate below 50% is formatted as 'candidate <ID> (precision X%)' and abstained.
    Earlier UNSW within-class precisions (84.6% / 40.4% / 10.5%) used a different
    denominator and are superseded by reconciled_mitre_test_precision.csv.
    """

    DEFAULT_MEASURED_PRECISIONS = {
        "unsw": {
            "T1498": {"name": "Direct Network Flood", "precision": 0.136, "rule": lambda s: "volume" in s and "above" in s},
            "T1046": {"name": "Network Service Discovery", "precision": 0.452, "rule": lambda s: "retransmission" in s and "above" in s},
            "T1190": {"name": "Exploit Public-Facing Application", "precision": 0.033, "rule": lambda s: "packet sizes" in s},
            "T1095": {"name": "Non-Standard Application Layer Protocol", "precision": 0.000, "rule": lambda s: "duration" in s},
        },
        "ids2018": {
            "T1498": {"name": "Direct Network Flood", "precision": 0.405, "rule": lambda s: "volume" in s and "above" in s},
            "T1046": {"name": "Network Service Discovery", "precision": 0.000, "rule": lambda s: "retransmission" in s and "above" in s},
            "T1190": {"name": "Exploit Public-Facing Application", "precision": 0.000, "rule": lambda s: "packet sizes" in s},
            "T1095": {"name": "Non-Standard Application Layer Protocol", "precision": 0.000, "rule": lambda s: "duration" in s},
        },
    }

    def __init__(self, tau_sim=0.55, delta=0.04, strict_benign=True, min_precision=0.50, dataset="unsw", precision_csv=None):
        self.tau_sim = tau_sim
        self.delta = delta
        self.strict_benign = strict_benign
        self.min_precision = min_precision
        self.dataset = (dataset or "unsw").lower()

        ds_key = "ids2018" if "ids" in self.dataset else "unsw"
        self.rule_precisions = {
            k: dict(v) for k, v in self.DEFAULT_MEASURED_PRECISIONS[ds_key].items()
        }

        if precision_csv is None:
            project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
            precision_csv = os.path.join(project_dir, "results", "reconciled_mitre_test_precision.csv")

        if os.path.exists(precision_csv):
            try:
                df = pd.read_csv(precision_csv)
                tag = "IDS2018" if ds_key == "ids2018" else "UNSW"
                sub = df[(df["Dataset"].astype(str).str.contains(tag, case=False)) & (df["Policy"] == "Ungated_Rules")]
                for _, row in sub.iterrows():
                    scope = str(row["Scope"])
                    if scope.startswith("Rule_"):
                        tid = scope.replace("Rule_", "")
                        if tid in self.rule_precisions:
                            self.rule_precisions[tid]["precision"] = float(row["Test_Precision_%"]) / 100.0
            except Exception:
                pass

    def evaluate_rule_candidate(self, behavior_dict):
        """
        Evaluates behavioral rules and returns a candidate ONLY if measured test precision >= min_precision (50%).
        When below 50%, reports 'candidate <ID> (precision X%)' and strictly abstains.
        """
        sentence = behavior_dict.get("behavior_sentence", "")
        is_benign = behavior_dict.get("is_likely_benign_hint", False)

        if self.strict_benign and is_benign:
            return {
                "status": "ABSTAINED",
                "candidate_id": None,
                "proposed_candidate_id": None,
                "technique_name": "Benign / No Attack Mapping Required",
                "precision": 0.0,
                "precision_str": "0.0%",
                "display_label": "Benign / No Attack Mapping Required",
                "reason": "Benign flow or likely-benign hint triggered (strict benign filtering)",
            }

        matched_rule = None
        for tech_id, rule_info in self.rule_precisions.items():
            if rule_info["rule"](sentence):
                matched_rule = (tech_id, rule_info)
                break

        if matched_rule is None:
            return {
                "status": "ABSTAINED",
                "candidate_id": None,
                "proposed_candidate_id": None,
                "technique_name": "Unclassified Anomaly",
                "precision": 0.0,
                "precision_str": "0.0%",
                "display_label": "Unclassified Anomaly",
                "reason": "No statistical evidence rule matched behavior",
            }

        tech_id, info = matched_rule
        prec = float(info["precision"])
        prec_pct = f"{prec * 100:.1f}%"

        if prec >= self.min_precision:
            return {
                "status": "ACCEPTED",
                "candidate_id": tech_id,
                "proposed_candidate_id": tech_id,
                "technique_name": info["name"],
                "precision": prec,
                "precision_str": prec_pct,
                "display_label": f"candidate {tech_id} (precision {prec_pct})",
                "reason": f"Rule test precision ({prec_pct}) meets >= {self.min_precision*100:.0f}% display policy",
            }
        else:
            return {
                "status": "ABSTAINED",
                "candidate_id": None,
                "proposed_candidate_id": tech_id,
                "technique_name": "Unclassified Anomaly",
                "precision": prec,
                "precision_str": prec_pct,
                "display_label": f"candidate {tech_id} (precision {prec_pct})",
                "reason": f"Abstained: candidate {tech_id} (precision {prec_pct}) is below {self.min_precision*100:.0f}% display policy",
            }

    def check_non_testbed_evidence_rules(self, behavior_dict):
        sentence = behavior_dict.get("behavior_sentence", "")
        r1 = ("volume" in sentence and "above" in sentence)
        r2 = ("packet sizes" in sentence)
        r3 = ("retransmission" in sentence and "above" in sentence)
        r4 = ("rate/throughput" in sentence)
        r5 = ("duration" in sentence)
        r6 = ("TCP flags" in sentence)
        r7 = ("ICMP/DNS/FTP" in sentence)
        r8 = ("protocol" in sentence)
        return any([r1, r2, r3, r4, r5, r6, r7, r8])

    def verify_and_decide(self, behavior_dict, retrieved_candidates):
        rule_eval = self.evaluate_rule_candidate(behavior_dict)
        if rule_eval["status"] == "ABSTAINED":
            return {
                "decision": "ABSTAIN",
                "reason": rule_eval["reason"],
                "behavior_sentence": behavior_dict["behavior_sentence"],
                "accepted_mitre": None,
                "rule_eval": rule_eval,
            }

        if not retrieved_candidates:
            return {
                "decision": "ABSTAIN",
                "reason": "No candidate MITRE techniques retrieved",
                "behavior_sentence": behavior_dict["behavior_sentence"],
                "accepted_mitre": None,
                "rule_eval": rule_eval,
            }

        top1 = retrieved_candidates[0]
        top1_sim = top1["similarity"]
        if top1_sim < self.tau_sim:
            return {
                "decision": "ABSTAIN",
                "reason": f"Top-1 similarity ({top1_sim:.3f}) < tau_sim ({self.tau_sim:.3f})",
                "behavior_sentence": behavior_dict["behavior_sentence"],
                "accepted_mitre": None,
                "rule_eval": rule_eval,
            }

        margin_pass = len(retrieved_candidates) > 1 and (top1_sim - retrieved_candidates[1]["similarity"]) >= self.delta
        tactic_share_pass = False
        if len(retrieved_candidates) >= 3:
            t1 = set(retrieved_candidates[0].get("tactics", []))
            t2 = set(retrieved_candidates[1].get("tactics", []))
            t3 = set(retrieved_candidates[2].get("tactics", []))
            tactic_share_pass = len(t1 & t2 & t3) > 0

        if not (margin_pass or tactic_share_pass):
            return {
                "decision": "ABSTAIN",
                "reason": f"Failed margin check (delta={self.delta}) and top-3 tactic share check",
                "behavior_sentence": behavior_dict["behavior_sentence"],
                "accepted_mitre": None,
                "rule_eval": rule_eval,
            }

        return {
            "decision": "ACCEPT",
            "reason": f"Passed all verification rules (sim={top1_sim:.3f})",
            "behavior_sentence": behavior_dict["behavior_sentence"],
            "accepted_mitre": top1,
            "rule_eval": rule_eval,
        }
