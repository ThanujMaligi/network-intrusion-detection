# Network Intrusion Detection & Explanation System (NIDS)

An end-to-end AI-based Network Intrusion Detection & Explanation System featuring Self-Supervised Learning (**PyTorch DAE**), Standardized Reconstruction Error (**SRE**), **MAD Thresholding**, Kolmogorov-Smirnov distribution shift monitoring (**KS-Test**), Attack-Resistant **Safety Gate**, **XAI Feature Attribution**, Precision-Gated **MITRE ATT&CK RAG Engine**, Evidence Verification & Abstention Engine, Grounded **LLM Security Advisories**, and an interactive **Streamlit SOC Dashboard**.

---

## 🚀 One-Command Launch (Streamlit SOC Dashboard)

To launch the interactive Streamlit SOC Dashboard:

```bash
streamlit run app/dashboard.py
```

---

## 🛠️ Environment Setup & Installation

1. **Activate Environment**:
   ```bash
   # Windows PowerShell
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run Unit Tests** (Full PyTest Suite - 17 Passed):
   ```bash
   pytest
   ```

---

## 📁 Repository Structure

```
network-intrusion-detection/
├── app/
│   └── dashboard.py                  # Streamlit SOC Dashboard (Stage 3.5)
├── data/
│   ├── nf_unsw_nb15_v2/              # NF-UNSW-NB15-v2 Benchmark Dataset
│   └── mitre_attack_parsed.json      # Parsed MITRE ATT&CK Enterprise Techniques
├── docs/
│   └── limitations.md                # System Limitations & Empirical Constraints
├── experiments/
│   ├── run_final_fix_pass.py         # LOAO & MITRE Diagnosis Fix Pass
│   ├── run_last_small_pass.py        # Rules Table & DAE Ablation Pass
│   └── demonstrate_alerts_and_dashboard.py # Alert Demos & Text Dump
├── results/
│   ├── mitre_test_per_flow.csv       # Canonical Flow-by-Flow Verification CSV
│   ├── dae_ablation_mse_vs_sre.csv   # DAE Scoring Ablation Results
│   └── rules_only_per_class_histogram.csv # Rules-Only Precision Table
├── src/
│   ├── advisory/                     # Stage 3.4 LLM Security Advisory Generator
│   ├── drift/                        # KS-Test Distribution Shift Monitoring
│   ├── explanation/                  # XAI Attribution, Behavior Gen, RAG & Verifier
│   ├── models/                       # PyTorch DAE Model & SRE Calculator
│   ├── pipeline/                     # Stage 3.5 End-to-End Alert Processing Pipeline
│   ├── preprocessing/                # Log1p + RobustScaler
│   └── threshold/                    # MAD Thresholding & Safety Gate
└── tests/                            # PyTest Test Suite (17 Unit Tests)
```

---

## 📊 Key Empirical Findings

1. **Denoising Autoencoder & SRE Ablation**:
   - Holding the trained DAE architecture fixed, **SRE** dramatically outperforms Plain MSE at strict false alarm rates ($1.0\%$ FPR):
     - **Reconnaissance**: SRE **0.9851** vs Plain MSE **0.5573** (+0.4278).
     - **Shellcode**: SRE **0.9960** vs Plain MSE **0.5158** (+0.4802).

2. **Precision-Gated Rule Candidate Mapping ($\ge 50\%$)**:
   - Under `correct / all_accepted` across the full UNSW test split (`results/mitre_test_per_flow.csv`, 500 flows), `Rule_T1498` (`volume and above`) precision is **13.6%** (`22/162`), `Rule_T1046` is **45.2%** (`19/42`), `Rule_T1190` is **3.3%** (`4/121`), and overall ungated precision is **13.5%** (`45/334`). Inside the `DoS` subset alone, `22/26` (84.6%) triggered `T1498`.
   - Under the same rule definitions on IDS2018 held-out test flows (`750` flows), `Rule_T1498` precision is **40.5%** (`138/341`) and overall ungated precision is **30.7%** (`138/449`).

3. **Strict Abstention Policy**:
   - Label-free benign heuristic filtering plus gated `T1498`-only verification abstains on **38/50** (UNSW) and **48/50** (IDS2018) high-SRE benign false positives without peeking at ground-truth labels.
