# System Limitations & Empirical Constraints

This document details the known limitations, design trade-offs, and empirical boundary conditions of the Network Intrusion Detection & Explanation System. All statements reflect the reconciled saved CSVs (`results/reconciled_*.csv`).

---

## 1. Domain Evidence Rules & Below-50% Test-Split MITRE Precision
- **Rule Construction**: The statistical evidence rules in `EvidenceVerifier` (e.g., mapping high volume to `T1498`, elevated retransmissions to `T1046`, packet-size shifts to `T1190`, duration shifts to `T1095`) were hand-crafted and trigger across multiple attack classes as well as high-SRE benign false positives.
- **Measured Test-Split Precision (`correct / all_accepted`, `results/reconciled_mitre_test_precision.csv`)**:
  - **UNSW (`results/mitre_test_per_flow.csv`, 500 flows)**: `T1498` precision is **13.6%** (`22/162`), `T1046` is **45.2%** (`19/42`), `T1190` is **3.3%** (`4/121`), `T1095` is **0.0%** (`0/9`); overall ungated precision is **13.5%** (`45/334`).
  - **IDS2018 (750 held-out test flows)**: `T1498` precision is **40.5%** (`138/341`), with `T1046`, `T1190`, and `T1095` at **0.0%**; overall ungated precision is **30.7%** (`138/449`).
  - **Display Policy Outcome**: No rule meets the **50%** display policy; therefore, the dashboard displays `"candidate <ID> (precision X%)"` and strictly **abstains** (`Unclassified Anomaly`) rather than emitting unverified MITRE technique IDs. Earlier within-class precisions (`84.6% / 40.4% / 10.5%`) used a different denominator (`correct_in_class / accepted_in_single_class`) and are **superseded**.

---

## 2. RAG Semantic Retrieval Collapse on Tabular Features
- **Similarity Range**: Dense cosine similarity retrieval (`SentenceTransformer('all-MiniLM-L6-v2')`) on non-keyword statistical behavior phrases yields top-1 cosine scores in the range **0.26 – 0.33** (`results/mitre_test_per_flow.csv`).
- **Engine Role**: Under $\tau_{\text{sim}} = 0.50$, dense retrieval alone yields `0%` accepted coverage and is restricted to MITRE metadata lookup (`descriptions`, `tactics`, `mitigations`).

---

## 3. Mixed Ablation Findings on SRE Capping & Plain AE Parity
- **DAE+SRE vs Plain AE (`results/reconciled_paired_tests_5seeds.csv`)**: Performance between `DAE+SRE` and `Plain AE` is **comparable** on both UNSW (`Delta TPR@1%FPR = -0.0004 +/- 0.0684`, 95% CI `[-0.0854, 0.0846]`) and IDS2018 (`Delta TPR@1%FPR = +0.0034 +/- 0.0190`, 95% CI `[-0.0202, 0.0270]`).
- **SRE vs Plain MSE (Same DAE)**: Standardizing errors helps on UNSW at `1% FPR` (`+0.0983 +/- 0.0557`, ~`+9.8` points, 95% CI `[0.0292, 0.1674]`), while IDS2018 shows **no measurable difference** (`-0.0076 +/- 0.0175`, 95% CI `[-0.0293, 0.0142]`).
- **99.9th Percentile Capping Ablation (`results/reconciled_capped_vs_uncapped_sre_5seeds.csv`)**: Capping effects are **mixed** on UNSW (`0.1% FPR` favours uncapped `0.3271` vs `0.1062`; `1.0% FPR` favours capped `0.7759` vs `0.7546`) with **no difference** on IDS2018 (`0.5678` vs `0.5749`). Capping is documented strictly as an ablation, not a safeguard.

---

## 4. UNSW Testbed Artifacts & Cross-Testbed Shift
- **Single-Feature Sensitivity**: In UNSW-NB15, `MIN_TTL` (`0.9964` AUROC) and `MAX_TTL` (`0.9952` AUROC) separate testbed splits strongly; dropping TTL features (`results/REPORT_RESULTS.md`) reduces UNSW `TPR @ 1% FPR`.
- **Cross-Testbed False Alarms**: Evaluating a UNSW-trained model directly on IDS2018 benign traffic produces near-100% false alarms due to differing TTL/protocol scales across testbeds (`results/drift/e1_benign_shift_results.csv`, preliminary 100k-flow run). Each dataset in the reconciled benchmark is therefore trained and evaluated **within-dataset**.

---

## 5. Offline Dataset Replay & Synthetic Drift/Evasion Streams
- **Data Source Constraints**: All results come from offline splits of `NF-UNSW-NB15-v2` (natural attack rate `3.977%`, `39.77` attacks/1k flows) and `NF-CSE-CIC-IDS2018-v2` (`11.952%`, `119.52` attacks/1k flows), not live production taps.
- **Synthetic Perturbations**: Load growth (`1.25x`, `1.5x`) and evasion perturbations (`25%`, `50%` shrinkage toward benign median) in `results/reconciled_drift_safety_5seeds.csv` (`W=1000`, 5 seeds, per-seed `tau`) are **SYNTHETIC** controlled experiments. Earlier `tau=2.0681` drift outputs (`results/drift_safety_gate_results.csv`) are marked **PRELIMINARY (superseded)**.
