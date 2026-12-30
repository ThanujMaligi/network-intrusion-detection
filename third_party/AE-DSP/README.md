# AE-DSP

Code for the manuscript:

**AE-DSP: An Explainable Intrusion Detection Framework for Zero-Day Attacks Based on SHAP Contribution-Space Modeling**

## Overview

AE-DSP models network traffic in SHAP contribution space for held-out zero-day attack detection. The released code contains the main experimental workflows for NSL-KDD, UNSW-NB15, and CICIDS2017. The framework combines an autoencoder-based contribution-deviation score with Deviation Semantic Prototype (DSP) evidence and evaluates unseen attack categories under held-out protocols.

This repository focuses on the code used for the main experimental workflows. Benchmark datasets are not redistributed.

## Repository structure

```text
AE-DSP/
├── README.md
├── requirements.txt
├── .gitignore
├── experiments/
│   ├── nsl_kdd/
│   │   └── run_p6_final_zeroday_sensitive_system.py
│   ├── unsw_nb15/
│   │   ├── run_p7a3_unsw_topk_dspk_fusion_adaptation.py
│   │   ├── run_p7b_unsw_three_heldout_validation.py
│   │   └── run_p7c_unsw_shellcode_dos_recon_validation.py
│   └── cicids2017/
│       ├── run_p8a_cicids2017_heldout_validation.py
│       ├── run_p8d_cicids2017_multi_heldout_runner.py
│       └── run_b3_cicids2017_baseline_ablation.py
├── data/
│   ├── nsl_kdd/
│   ├── unsw_nb15/
│   └── cicids2017/
└── results/
```

## Environment

The released scripts require Python and the following main packages:

- NumPy
- pandas
- scikit-learn
- LightGBM
- SHAP
- PyTorch
- joblib

Install them with:

```bash
pip install -r requirements.txt
```

Package versions are intentionally left unpinned in this repository.

## Datasets

The experiments use three public benchmark intrusion-detection datasets:

- NSL-KDD
- UNSW-NB15
- CICIDS2017

The datasets are not redistributed in this repository. Download them from their original/public sources and place them under the corresponding `data/` directory, or provide explicit paths through the command-line arguments.

### NSL-KDD

Expected files:

```text
data/nsl_kdd/KDDTrain+.txt
data/nsl_kdd/KDDTest+.txt
```

### UNSW-NB15

Expected files:

```text
data/unsw_nb15/UNSW_NB15_training-set.csv
data/unsw_nb15/UNSW_NB15_testing-set.csv
```

### CICIDS2017

Place the MachineLearningCSV flow files under:

```text
data/cicids2017/
```

or pass another directory through `--raw_dir`.

## Main experiments

### 1. NSL-KDD

The released NSL-KDD script corresponds to the final P6 zero-day-sensitive AE-DSP workflow. Its fixed main configuration uses Global Top-50 SHAP, DSP prototype K=12, fusion weights 0.8/1.8, and a validation-normal threshold corresponding to target FPR 0.045.

Run the three-seed main experiment from the repository root:

```bash
python -u experiments/nsl_kdd/run_p6_final_zeroday_sensitive_system.py \
  --train_path data/nsl_kdd/KDDTrain+.txt \
  --test_path data/nsl_kdd/KDDTest+.txt \
  --output_dir results/nsl_kdd \
  --epochs 120 \
  --seeds 42 43 44
```

A quick smoke test can be run with:

```bash
python -u experiments/nsl_kdd/run_p6_final_zeroday_sensitive_system.py \
  --train_path data/nsl_kdd/KDDTrain+.txt \
  --test_path data/nsl_kdd/KDDTest+.txt \
  --output_dir results/nsl_kdd_smoke \
  --epochs 3 \
  --seeds 42 \
  --fast
```

### 2. UNSW-NB15

The UNSW-NB15 workflow preserves the original experimental chain. P7-A3 is the core adaptation engine. P7-B and P7-C call P7-A3 once per held-out category and merge the resulting outputs.

P7-B covers:

- Shellcode
- Backdoor
- Analysis

P7-C covers:

- Shellcode
- DoS
- Reconnaissance

After removing the duplicated Shellcode task, the two runners cover the five unique held-out categories reported in the manuscript: Analysis, Backdoor, DoS, Reconnaissance, and Shellcode.

Run P7-B from the repository root:

```bash
python -u experiments/unsw_nb15/run_p7b_unsw_three_heldout_validation.py \
  --p7a3_script experiments/unsw_nb15/run_p7a3_unsw_topk_dspk_fusion_adaptation.py \
  --train_path data/unsw_nb15/UNSW_NB15_training-set.csv \
  --test_path data/unsw_nb15/UNSW_NB15_testing-set.csv \
  --output_dir results/unsw_nb15/p7b
```

Run P7-C:

```bash
python -u experiments/unsw_nb15/run_p7c_unsw_shellcode_dos_recon_validation.py \
  --p7a3_script experiments/unsw_nb15/run_p7a3_unsw_topk_dspk_fusion_adaptation.py \
  --train_path data/unsw_nb15/UNSW_NB15_training-set.csv \
  --test_path data/unsw_nb15/UNSW_NB15_testing-set.csv \
  --output_dir results/unsw_nb15/p7c
```

The runners evaluate each held-out category independently; they do not remove all listed categories simultaneously.

### 3. CICIDS2017

The repository preserves the original CICIDS2017 experimental chain rather than rewriting it into a new unified runner:

- `run_p8a_cicids2017_heldout_validation.py` is the core held-out AE-DSP engine.
- `run_b3_cicids2017_baseline_ablation.py` reuses P8-A for the baseline/ablation study and evaluates Raw+AE, SHAP+AE-only, SHAP+DSP-only, and the full SHAP+AE-DSP method.
- `run_p8d_cicids2017_multi_heldout_runner.py` invokes P8-A independently for additional held-out categories and merges the completed outputs.

The B3 default held-out set is:

- DDoS
- PortScan
- DoS_Hulk
- Bot
- FTP_Patator
- DoS_slowloris

Run B3 from the repository root:

```bash
python -u experiments/cicids2017/run_b3_cicids2017_baseline_ablation.py \
  --raw_dir data/cicids2017 \
  --output_dir results/cicids2017/b3 \
  --heldout_attacks DDoS PortScan DoS_Hulk Bot FTP_Patator DoS_slowloris \
  --epochs 60 \
  --seeds 42 \
  --max_train 120000 \
  --max_val 40000 \
  --max_test 80000 \
  --shap_batch_size 5000
```

The full method is identified in the B3 outputs as `SHAP Top-k + AE-DSP`.

P8-D covers the following original extended held-out set:

- FTP_Patator
- SSH_Patator
- Bot
- DoS_GoldenEye
- DoS_slowloris
- DoS_Slowhttptest

Run P8-D from the repository root:

```bash
python -u experiments/cicids2017/run_p8d_cicids2017_multi_heldout_runner.py \
  --p8a_script experiments/cicids2017/run_p8a_cicids2017_heldout_validation.py \
  --work_dir . \
  --raw_dir data/cicids2017 \
  --output_dir results/cicids2017/p8d \
  --heldout_attacks FTP_Patator SSH_Patator Bot DoS_GoldenEye DoS_slowloris DoS_Slowhttptest \
  --epochs 60 \
  --seeds 42 \
  --max_train 120000 \
  --max_val 40000 \
  --max_test 80000 \
  --shap_batch_size 5000
```

After removing overlaps between B3 and P8-D, the preserved workflow covers the nine unique held-out categories reported in the manuscript: Bot, DDoS, DoS_GoldenEye, DoS_Hulk, DoS_Slowhttptest, DoS_slowloris, FTP_Patator, PortScan, and SSH_Patator. Bot, FTP_Patator, and DoS_slowloris occur in both historical runners; both scripts are retained to preserve the original experimental workflow.

## Reported main results

The manuscript reports the following main results:

| Dataset | Accuracy | Precision | Recall | F1-score | Known Recall | New Recall |
|---|---:|---:|---:|---:|---:|---:|
| NSL-KDD | 0.9226 | 0.9057 | 0.9643 | 0.9341 | 0.9589 | 0.9774 |
| UNSW-NB15 | 0.9153 | 0.9021 | 0.9493 | 0.9250 | 0.9511 | 0.9350 |
| CICIDS2017 | 0.9455 | 0.8539 | 0.9672 | 0.9025 | 0.9953 | 0.9251 |

NSL-KDD values are the averages of three runs using seeds 42, 43, and 44. UNSW-NB15 and CICIDS2017 values are arithmetic means over five and nine class-wise held-out tasks, respectively.

Exact values may vary slightly across operating systems, hardware, library versions, and nondeterministic numerical kernels. The held-out protocol and evaluation definitions should remain unchanged.

## Output files

Each experiment writes CSV/JSON outputs to the directory specified by `--output_dir`. Depending on the script, outputs include:

- experiment configuration
- overall summary metrics
- per-attack recall
- selected SHAP features
- prototype summaries
- explanation cases
- ranked candidate configurations

Large generated outputs are ignored by default through `.gitignore`.

## Reproducibility notes

1. Held-out attack categories must remain excluded from training and validation for the corresponding task.
2. Do not use held-out test performance to select thresholds or hyperparameters.
3. Run the UNSW-NB15 held-out categories independently through P7-B/P7-C.
4. For CICIDS2017, B3 and P8-D both depend on the P8-A implementation. P8-D passes one held-out category to P8-A at a time.
5. The CICIDS2017 historical runners overlap on Bot, FTP_Patator, and DoS_slowloris; the repository preserves this overlap instead of rewriting the original workflow.
6. The repository intentionally preserves the original main-experiment script chain rather than presenting a newly reconstructed unified implementation.

## Citation

Citation information will be added after publication.

## License

No license has been selected yet. Add an appropriate open-source license before public release if code reuse is intended.
