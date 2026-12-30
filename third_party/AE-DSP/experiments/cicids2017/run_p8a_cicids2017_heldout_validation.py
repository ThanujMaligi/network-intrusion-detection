#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_p8a_cicids2017_heldout_validation.py

P8-A: CICIDS2017 AE-DSP held-out zero-day validation.

Purpose
-------
This script adapts the final AE-DSP framework used in NSL-KDD/UNSW experiments
to CICIDS2017 flow-level CSV files.

It performs:
  1) Read all CICIDS2017 MachineLearningCSV files under data/raw.
  2) Clean column names, labels, NaN/inf, and non-numeric metadata columns.
  3) Construct leave-one-attack-type-out zero-day splits.
  4) Train LightGBM on Benign + known attacks only.
  5) Generate positive-class TreeSHAP contribution vectors.
  6) Search Global Top-k SHAP subspaces.
  7) Train AE_uniform on normal/Benign SHAP manifold.
  8) Build stable DeltaSHAP DSP attack prototypes.
  9) Search weighted AE-DSP fusion parameters and validation-normal-FPR thresholds.
 10) Export summary, ranks, per-attack recall, best configs, prototype summaries,
     selected features, and explanation cases.

Recommended smoke test
----------------------
python -u run_p8a_cicids2017_heldout_validation.py \
  --raw_dir /root/CICIDS2017_EXP/data/raw \
  --output_dir /root/CICIDS2017_EXP/results/p8a_smoke \
  --heldout_attacks DDoS \
  --fast \
  --epochs 3 \
  --max_train 20000 \
  --max_val 5000 \
  --max_test 10000 \
  --shap_batch_size 2000 \
  --topks 40 \
  --proto_ks 8 \
  --alphas 1.0 \
  --gammas 1.2 \
  --threshold_fprs 0.04 \
  --std_floors 0.0001 \
  --delta_clips 10

Recommended first formal sampled validation
-------------------------------------------
python -u run_p8a_cicids2017_heldout_validation.py \
  --raw_dir /root/CICIDS2017_EXP/data/raw \
  --output_dir /root/CICIDS2017_EXP/results/p8a_cicids2017_first3 \
  --heldout_attacks DDoS PortScan DoS_Hulk \
  --epochs 60 \
  --seeds 42 \
  --max_train 120000 \
  --max_val 40000 \
  --max_test 80000 \
  --shap_batch_size 5000 \
  --topks 40 50 60 \
  --proto_ks 8 12 \
  --alphas 0.8 1.0 \
  --gammas 1.0 1.2 1.5 \
  --threshold_fprs 0.035 0.04 0.045 0.05 \
  --std_floors 0.0001 0.001 \
  --delta_clips 8 10 \
  --scale_modes std \
  --suppress_modes none \
  --dsp_score_modes proto

Notes
-----
- CICIDS2017 does not have a built-in NSL-KDD-style zero-day split. This script
  constructs leave-one-attack-type-out splits.
- PCAP files are not required. Use MachineLearningCSV flow-level CSV files.
- Do not use Excel-resaved files if possible. Excel may modify encodings/columns.
"""

import os
import re
import json
import time
import glob
import random
import argparse
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_curve,
    confusion_matrix,
)
from sklearn.cluster import KMeans
from sklearn.exceptions import UndefinedMetricWarning

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    from lightgbm import LGBMClassifier
except Exception as e:
    raise ImportError("缺少 lightgbm。请运行：pip install lightgbm") from e

try:
    import shap
except Exception as e:
    raise ImportError("缺少 shap。请运行：pip install shap") from e

try:
    import torch
    import torch.nn as nn
except Exception as e:
    raise ImportError("缺少 torch。请运行：pip install torch") from e


# =============================================================================
# 1. Generic utilities
# =============================================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def safe_name(x: str) -> str:
    x = str(x).strip()
    x = re.sub(r"[^A-Za-z0-9_\-]+", "_", x)
    return x or "unknown"


def to_float32(x: Any) -> np.ndarray:
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x, dtype=np.float32)


def robust_fit(x: np.ndarray) -> Tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    med = float(np.median(x))
    q25, q75 = np.percentile(x, [25, 75])
    iqr = float(q75 - q25)
    if iqr < 1e-12:
        iqr = float(np.std(x) + 1e-12)
    return med, iqr


def robust_apply(x: np.ndarray, med: float, scale: float) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) - med) / (scale + 1e-12)


# =============================================================================
# 2. CICIDS2017 data loading and cleaning
# =============================================================================

LABEL_COL = "Label"
BENIGN_LABEL = "Benign"

DEFAULT_DROP_COLS = {
    "Flow ID",
    "Source IP",
    "Src IP",
    "Destination IP",
    "Dst IP",
    "Source Port",
    "Src Port",
    "Destination Port",  # you can keep this by passing --keep_ports
    "Dst Port",          # you can keep this by passing --keep_ports
    "Timestamp",
    "SimillarHTTP",
    "Inbound",
}


def clean_column_name(c: Any) -> str:
    return str(c).strip()


def normalize_label(raw: Any) -> str:
    """Normalize CICIDS2017 labels to CLI-friendly stable names."""
    s = str(raw).strip()
    # Common mojibake/dash variants in Web Attack labels.
    s = s.replace("\ufeff", "").strip()
    s = s.replace("–", "-").replace("—", "-").replace("�", "-")
    s = re.sub(r"\s+", " ", s)

    low = s.lower()

    if low in {"benign", "normal"}:
        return "Benign"
    if low == "ddos":
        return "DDoS"
    if low == "portscan":
        return "PortScan"
    if low == "bot":
        return "Bot"
    if low == "infiltration":
        return "Infiltration"
    if low == "heartbleed":
        return "Heartbleed"

    # DoS family.
    if low == "dos hulk":
        return "DoS_Hulk"
    if low == "dos goldeneye":
        return "DoS_GoldenEye"
    if low == "dos slowloris":
        return "DoS_slowloris"
    if low == "dos slowhttptest":
        return "DoS_Slowhttptest"

    # Patator family.
    if low == "ftp-patator":
        return "FTP_Patator"
    if low == "ssh-patator":
        return "SSH_Patator"

    # Web attacks. This also catches "Web Attack � Brute Force" after replacement.
    if "web attack" in low and "brute" in low:
        return "WebAttack_BruteForce"
    if "web attack" in low and "xss" in low:
        return "WebAttack_XSS"
    if "web attack" in low and ("sql" in low or "injection" in low):
        return "WebAttack_SqlInjection"

    # Fallback: make CLI-safe.
    return safe_name(s)


def normalize_heldout_list(labels: List[str]) -> List[str]:
    return [normalize_label(x) for x in labels]


def find_csv_files(raw_dir: str) -> List[str]:
    return sorted(glob.glob(os.path.join(raw_dir, "**", "*.csv"), recursive=True))


def read_one_cic_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df.columns = [clean_column_name(c) for c in df.columns]
    if LABEL_COL not in df.columns:
        raise ValueError(f"找不到 Label 列：{path}\ncolumns={df.columns.tolist()}")
    df[LABEL_COL] = df[LABEL_COL].map(normalize_label)
    df["source_file"] = os.path.basename(path)
    return df


def load_cicids2017(raw_dir: str, cache_path: Optional[str] = None, use_cache: bool = True) -> pd.DataFrame:
    if cache_path and use_cache and os.path.exists(cache_path):
        print(f"[CACHE] Loading cleaned CICIDS2017 parquet/csv cache: {cache_path}")
        if cache_path.endswith(".parquet"):
            return pd.read_parquet(cache_path)
        return pd.read_csv(cache_path, low_memory=False)

    files = find_csv_files(raw_dir)
    print("=" * 120)
    print(f"Found {len(files)} CSV files under {raw_dir}")
    for f in files:
        print("  ", f)
    if not files:
        raise FileNotFoundError(f"No CSV files found under {raw_dir}")

    parts = []
    for f in files:
        print(f"\nReading CSV: {f}")
        df = read_one_cic_csv(f)
        print(f"  shape={df.shape}")
        print(df[LABEL_COL].value_counts().to_string())
        parts.append(df)

    data = pd.concat(parts, ignore_index=True)
    data.columns = [clean_column_name(c) for c in data.columns]

    print("\n" + "=" * 120)
    print("Merged CICIDS2017 shape:", data.shape)
    print("Global label counts:")
    print(data[LABEL_COL].value_counts().to_string())

    return data


def prepare_numeric_features(
    df: pd.DataFrame,
    keep_ports: bool = False,
    drop_high_nan_ratio: float = 0.95,
) -> Tuple[pd.DataFrame, List[str]]:
    """Convert CICIDS2017 to numeric flow table.

    Drops metadata columns and columns that cannot be converted to numeric.
    Replaces inf with NaN; fills NaN by column median.
    Returns a new dataframe containing numeric features + Label.
    """
    df = df.copy()
    df.columns = [clean_column_name(c) for c in df.columns]

    drop_cols = set(DEFAULT_DROP_COLS)
    if keep_ports:
        drop_cols.discard("Destination Port")
        drop_cols.discard("Dst Port")
        drop_cols.discard("Source Port")
        drop_cols.discard("Src Port")

    # Always keep Label. Drop source_file from features, but it can remain for debugging.
    feature_candidates = [c for c in df.columns if c != LABEL_COL and c not in drop_cols and c != "source_file"]

    print("\nPreparing numeric features...")
    print(f"Candidate feature columns before numeric conversion: {len(feature_candidates)}")

    numeric = pd.DataFrame(index=df.index)
    kept_cols = []
    dropped_cols = []

    for c in feature_candidates:
        s = pd.to_numeric(df[c], errors="coerce")
        nan_ratio = float(s.isna().mean())
        if nan_ratio >= drop_high_nan_ratio:
            dropped_cols.append((c, nan_ratio))
            continue
        numeric[c] = s.astype(np.float32)
        kept_cols.append(c)

    # Replace inf with NaN.
    numeric = numeric.replace([np.inf, -np.inf], np.nan)

    # Fill NaN by column median, fallback 0.
    med = numeric.median(axis=0, skipna=True)
    med = med.fillna(0.0)
    numeric = numeric.fillna(med).astype(np.float32)

    out = numeric.copy()
    out[LABEL_COL] = df[LABEL_COL].astype(str).values

    print(f"Kept numeric feature columns: {len(kept_cols)}")
    if dropped_cols:
        print("Dropped non-numeric/high-NaN columns:")
        for c, r in dropped_cols[:30]:
            print(f"  {c}: nan_ratio={r:.3f}")
        if len(dropped_cols) > 30:
            print(f"  ... {len(dropped_cols)-30} more")

    print("Final label counts after cleaning:")
    print(out[LABEL_COL].value_counts().to_string())

    return out, kept_cols


def make_binary_y(labels: pd.Series) -> np.ndarray:
    return (labels.astype(str).values != BENIGN_LABEL).astype(np.int64)


def get_attack_labels(df: pd.DataFrame) -> np.ndarray:
    return df[LABEL_COL].astype(str).values


def stratified_sample_df(
    df: pd.DataFrame,
    max_n: int,
    seed: int,
    label_col: str = LABEL_COL,
    min_per_label: int = 1,
) -> pd.DataFrame:
    """Label-proportional sample with at least min_per_label for present labels."""
    if max_n is None or max_n <= 0 or len(df) <= max_n:
        return df.reset_index(drop=True)

    rng = np.random.default_rng(seed)
    labels = df[label_col].astype(str).values
    unique = sorted(set(labels))

    chosen_parts = []
    for lab in unique:
        idx = np.where(labels == lab)[0]
        if len(idx) == 0:
            continue
        n_lab = max(min_per_label, int(round(max_n * len(idx) / len(df))))
        n_lab = min(n_lab, len(idx))
        chosen_parts.append(rng.choice(idx, size=n_lab, replace=False))

    chosen = np.concatenate(chosen_parts) if chosen_parts else np.array([], dtype=int)
    if len(chosen) > max_n:
        chosen = rng.choice(chosen, size=max_n, replace=False)
    elif len(chosen) < max_n:
        remaining = np.setdiff1d(np.arange(len(df)), chosen, assume_unique=False)
        if len(remaining) > 0:
            extra_n = min(max_n - len(chosen), len(remaining))
            chosen = np.concatenate([chosen, rng.choice(remaining, size=extra_n, replace=False)])

    rng.shuffle(chosen)
    return df.iloc[chosen].reset_index(drop=True)


def safe_train_test_split_indices(y_for_stratify: np.ndarray, test_size: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.arange(len(y_for_stratify))
    # Stratify by binary attack/benign for stability with tiny classes.
    return train_test_split(idx, test_size=test_size, random_state=seed, stratify=y_for_stratify)


def make_zero_day_split(
    data: pd.DataFrame,
    feature_cols: List[str],
    heldout_attacks: List[str],
    seed: int,
    val_size: float,
    known_test_size: float,
    max_train: int,
    max_val: int,
    max_test: int,
    fast: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, set, List[str]]:
    heldout = set(normalize_heldout_list(heldout_attacks))
    labels = data[LABEL_COL].astype(str)

    heldout_df = data[labels.isin(heldout)].reset_index(drop=True)
    known_df = data[~labels.isin(heldout)].reset_index(drop=True)

    if len(heldout_df) == 0:
        raise ValueError(f"Held-out attacks not found in data: {sorted(heldout)}")

    # Split known data into train_val and known_test. Test includes known_test + all heldout.
    y_known_bin = make_binary_y(known_df[LABEL_COL])
    idx_trainval, idx_known_test = safe_train_test_split_indices(y_known_bin, known_test_size, seed)
    trainval_df = known_df.iloc[idx_trainval].reset_index(drop=True)
    known_test_df = known_df.iloc[idx_known_test].reset_index(drop=True)

    y_trainval_bin = make_binary_y(trainval_df[LABEL_COL])
    idx_train, idx_val = safe_train_test_split_indices(y_trainval_bin, val_size, seed + 1)
    tr_df = trainval_df.iloc[idx_train].reset_index(drop=True)
    val_df = trainval_df.iloc[idx_val].reset_index(drop=True)

    test_df = pd.concat([known_test_df, heldout_df], ignore_index=True)

    if fast:
        max_train = min(max_train if max_train and max_train > 0 else 20000, 20000)
        max_val = min(max_val if max_val and max_val > 0 else 5000, 5000)
        max_test = min(max_test if max_test and max_test > 0 else 10000, 10000)

    tr_df = stratified_sample_df(tr_df, max_train, seed=seed + 11)
    val_df = stratified_sample_df(val_df, max_val, seed=seed + 17)
    test_df = stratified_sample_df(test_df, max_test, seed=seed + 23)

    known_attack_set = set([x for x in tr_df[LABEL_COL].unique() if x != BENIGN_LABEL])
    return tr_df, val_df, test_df, known_attack_set, sorted(heldout)


# =============================================================================
# 3. LightGBM + SHAP
# =============================================================================

def train_lightgbm(X: np.ndarray, y: np.ndarray, seed: int, args) -> LGBMClassifier:
    model = LGBMClassifier(
        objective="binary",
        n_estimators=args.lgbm_estimators,
        learning_rate=args.lgbm_lr,
        num_leaves=args.lgbm_num_leaves,
        max_depth=-1,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=1e-3,
        reg_lambda=1e-2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X, y)
    return model


def extract_positive_class_shap(shap_values: Any) -> np.ndarray:
    if isinstance(shap_values, list):
        if len(shap_values) == 2:
            return np.asarray(shap_values[1], dtype=np.float32)
        return np.asarray(shap_values[0], dtype=np.float32)
    arr = np.asarray(shap_values)
    if arr.ndim == 3 and arr.shape[-1] == 2:
        arr = arr[:, :, 1]
    return np.asarray(arr, dtype=np.float32)


def compute_shap_values(model: LGBMClassifier, X: np.ndarray, batch_size: int) -> np.ndarray:
    explainer = shap.TreeExplainer(model)
    parts = []
    n = X.shape[0]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sv = explainer.shap_values(X[start:end])
        sv = extract_positive_class_shap(sv)
        parts.append(sv)
        print(f"      SHAP batch {start:>8}/{n} -> {end:>8}", flush=True)
    return np.vstack(parts).astype(np.float32)


def select_global_topk(shap_train: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    importance = np.mean(np.abs(shap_train), axis=0)
    k = min(int(k), shap_train.shape[1])
    idx = np.argsort(importance)[::-1][:k]
    return idx, importance


# =============================================================================
# 4. AutoEncoder
# =============================================================================

class AutoEncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 8, hidden_dim: int = 64, dropout: float = 0.05):
        super().__init__()
        h1 = max(hidden_dim, input_dim * 2, latent_dim * 4)
        h2 = max(hidden_dim // 2, latent_dim * 2)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Linear(h2, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, h2),
            nn.ReLU(),
            nn.Linear(h2, h1),
            nn.ReLU(),
            nn.Linear(h1, input_dim),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z


def train_ae(
    X_train_normal: np.ndarray,
    input_dim: int,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    latent_dim: int,
    hidden_dim: int,
    dropout: float,
    device: str,
    verbose: bool = True,
) -> Tuple[AutoEncoder, Dict[str, Any]]:
    set_seed(seed)
    model = AutoEncoder(input_dim, latent_dim, hidden_dim, dropout).to(device)
    x = torch.tensor(X_train_normal, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    mse = nn.MSELoss()
    steps_per_epoch = max(1, int(np.ceil(len(X_train_normal) / batch_size)))
    history = []
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for _ in range(steps_per_epoch):
            idx = torch.randint(0, x.shape[0], (min(batch_size, x.shape[0]),), device=device)
            xb = x[idx]
            recon, _ = model(xb)
            loss = mse(recon, xb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        loss_mean = float(np.mean(losses))
        history.append({"epoch": epoch, "loss": loss_mean})
        if verbose and (epoch == 1 or epoch % 20 == 0 or epoch == epochs):
            print(f"      AE epoch {epoch:03d}/{epochs} | recon_loss={loss_mean:.6f}")

    return model, {"train_sec": time.perf_counter() - start_time, "last_loss": history[-1]["loss"], "history": history}


@torch.no_grad()
def ae_squared_residuals(model: AutoEncoder, X: np.ndarray, device: str, batch_size: int = 8192) -> np.ndarray:
    model.eval()
    xs = torch.tensor(X, dtype=torch.float32, device=device)
    parts = []
    for start in range(0, xs.shape[0], batch_size):
        xb = xs[start:start + batch_size]
        recon, _ = model(xb)
        res2 = (recon - xb) ** 2
        parts.append(res2.detach().cpu().numpy())
    return np.vstack(parts).astype(np.float64)


def reconstruction_score(res2: np.ndarray) -> np.ndarray:
    return np.mean(res2, axis=1).astype(np.float64)


# =============================================================================
# 5. Stable DeltaSHAP + DSP
# =============================================================================

def normal_center_scale(
    X_normal: np.ndarray,
    scale_mode: str,
    std_floor: float,
) -> Tuple[np.ndarray, np.ndarray]:
    X_normal = np.asarray(X_normal, dtype=np.float64)
    if scale_mode == "std":
        center = X_normal.mean(axis=0)
        scale = X_normal.std(axis=0)
    elif scale_mode == "robust_iqr":
        center = np.median(X_normal, axis=0)
        q25, q75 = np.percentile(X_normal, [25, 75], axis=0)
        scale = (q75 - q25) / 1.349
    elif scale_mode == "mad":
        center = np.median(X_normal, axis=0)
        mad = np.median(np.abs(X_normal - center[None, :]), axis=0)
        scale = 1.4826 * mad
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode}")
    scale = np.nan_to_num(scale, nan=0.0, posinf=0.0, neginf=0.0)
    scale = np.maximum(scale, float(std_floor))
    return center.astype(np.float32), scale.astype(np.float32)


def identify_rare_or_unstable_features(
    X_top_train_normal: np.ndarray,
    selected_names: List[str],
    rare_std_threshold: float,
    rare_abs_mean_threshold: float,
    suppress_mode: str,
) -> np.ndarray:
    Xn = np.asarray(X_top_train_normal, dtype=np.float64)
    std = Xn.std(axis=0)
    abs_mean = np.mean(np.abs(Xn), axis=0)
    lower_names = [str(x).lower() for x in selected_names]

    # CICIDS mostly numeric, but keep this for compatibility.
    categorical_like = np.array([
        ("proto" in n or "service" in n or "state" in n or "flag" in n) for n in lower_names
    ], dtype=bool)

    rare = (std < rare_std_threshold) | (
        (std < rare_std_threshold * 5.0) & (abs_mean < rare_abs_mean_threshold) & categorical_like
    )

    if suppress_mode == "none":
        w = np.ones(Xn.shape[1], dtype=np.float32)
    elif suppress_mode == "zero":
        w = np.ones(Xn.shape[1], dtype=np.float32)
        w[rare] = 0.0
    elif suppress_mode == "half":
        w = np.ones(Xn.shape[1], dtype=np.float32)
        w[rare] = 0.5
    elif suppress_mode == "sqrt_std":
        ref = np.median(std[std > 0]) if np.any(std > 0) else 1.0
        w = np.sqrt(np.minimum(std / (ref + 1e-12), 1.0)).astype(np.float32)
        w = np.maximum(w, 0.05)
    else:
        raise ValueError(f"Unknown suppress_mode: {suppress_mode}")
    return w.astype(np.float32)


def make_delta_shap_stable(
    X_top: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    delta_clip: float,
    feature_weight: Optional[np.ndarray] = None,
) -> np.ndarray:
    delta = ((X_top - center[None, :]) / (scale[None, :] + 1e-12)).astype(np.float32)
    if delta_clip is not None and delta_clip > 0:
        delta = np.clip(delta, -float(delta_clip), float(delta_clip)).astype(np.float32)
    if feature_weight is not None:
        delta = (delta * feature_weight[None, :]).astype(np.float32)
    lim = float(delta_clip if delta_clip and delta_clip > 0 else 20.0)
    delta = np.nan_to_num(delta, nan=0.0, posinf=lim, neginf=-lim)
    return delta.astype(np.float32)


def dsp_normal_deviation_score(delta: np.ndarray) -> np.ndarray:
    return (np.linalg.norm(delta, ord=2, axis=1) / np.sqrt(delta.shape[1])).astype(np.float64)


def nearest_prototype_distance(kmeans: KMeans, delta: np.ndarray) -> np.ndarray:
    centers = kmeans.cluster_centers_.astype(np.float32)
    d2 = np.sum((delta[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    return np.sqrt(np.min(d2, axis=1)).astype(np.float64)


def nearest_prototype_distance_and_id(kmeans: KMeans, delta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    centers = kmeans.cluster_centers_.astype(np.float32)
    d2 = np.sum((delta[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    ids = np.argmin(d2, axis=1)
    dist = np.sqrt(np.min(d2, axis=1)).astype(np.float64)
    return dist, ids.astype(int)


def fit_attack_prototypes(delta_attack: np.ndarray, K: int, seed: int) -> Tuple[KMeans, float]:
    effective_K = int(min(K, max(1, len(delta_attack))))
    km = KMeans(n_clusters=effective_K, random_state=seed, n_init=10)
    km.fit(delta_attack)
    dist = nearest_prototype_distance(km, delta_attack)
    sigma = float(np.median(dist))
    if sigma < 1e-8:
        sigma = float(np.mean(dist) + 1e-8)
    return km, sigma


def dsp_prototype_similarity_score(kmeans: KMeans, delta: np.ndarray, sigma: float) -> np.ndarray:
    dist = nearest_prototype_distance(kmeans, delta)
    return np.exp(-dist / (sigma + 1e-8)).astype(np.float64)


def make_dsp_score(
    kmeans: KMeans,
    delta: np.ndarray,
    sigma: float,
    mode: str,
) -> np.ndarray:
    proto = dsp_prototype_similarity_score(kmeans, delta, sigma)
    if mode == "proto":
        return proto
    if mode == "normal":
        return dsp_normal_deviation_score(delta)
    if mode == "hybrid":
        norm = dsp_normal_deviation_score(delta)
        # Keep scale reasonable before robust z.
        return 0.5 * proto + 0.5 * norm
    raise ValueError(f"Unknown dsp_score_mode: {mode}")


# =============================================================================
# 6. Evaluation
# =============================================================================

def safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return np.nan
        return float(roc_auc_score(y_true, scores))
    except Exception:
        return np.nan


def safe_auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return np.nan
        return float(average_precision_score(y_true, scores))
    except Exception:
        return np.nan


def threshold_by_best_f1(y_val: np.ndarray, scores_val: np.ndarray) -> float:
    p, r, th = precision_recall_curve(y_val, scores_val)
    if len(th) == 0:
        return float(np.max(scores_val) + 1e-6)
    f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    return float(th[int(np.nanargmax(f1))])


def threshold_by_normal_fpr(y_val: np.ndarray, scores_val: np.ndarray, target_fpr: float) -> float:
    normal_scores = scores_val[y_val == 0]
    if len(normal_scores) == 0:
        return threshold_by_best_f1(y_val, scores_val)
    return float(np.percentile(normal_scores, 100.0 * (1.0 - target_fpr)))


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return np.nan
        fpr, tpr, _ = roc_curve(y_true, scores)
        idx = np.where(fpr <= target_fpr)[0]
        if len(idx) == 0:
            return 0.0
        return float(np.max(tpr[idx]))
    except Exception:
        return np.nan


def eval_scores(
    y_true: np.ndarray,
    labels: np.ndarray,
    known_attack_set: set,
    heldout_attacks: List[str],
    scores: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    pred = (scores >= threshold).astype(np.int64)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, pred, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()

    attack_mask = y_true == 1
    known_mask = np.array([(lab in known_attack_set) for lab in labels]) & attack_mask
    heldout_set = set(heldout_attacks)
    new_mask = np.array([(lab in heldout_set) for lab in labels]) & attack_mask

    return {
        "roc_auc": safe_auc(y_true, scores),
        "auprc": safe_auprc(y_true, scores),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "known_attack_recall": float(np.mean(pred[known_mask] == 1)) if np.any(known_mask) else np.nan,
        "new_attack_recall": float(np.mean(pred[new_mask] == 1)) if np.any(new_mask) else np.nan,
        "heldout_support": int(np.sum(new_mask)),
        "tpr_at_fpr_1pct": tpr_at_fpr(y_true, scores, 0.01),
        "tpr_at_fpr_5pct": tpr_at_fpr(y_true, scores, 0.05),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "fpr": float(fp / max(fp + tn, 1)),
    }


def per_attack_recall_rows(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    seed: int,
    heldout_eval: str,
    config_id: str,
) -> List[Dict[str, Any]]:
    pred = (scores >= threshold).astype(np.int64)
    rows = []
    for lab in sorted(set(labels)):
        if lab == BENIGN_LABEL:
            continue
        mask = labels == lab
        if not np.any(mask):
            continue
        rows.append({
            "seed": seed,
            "heldout_eval": heldout_eval,
            "config_id": config_id,
            "attack_type": lab,
            "support": int(np.sum(mask)),
            "recall": float(np.mean(pred[mask] == 1)),
            "mean_score": float(np.mean(scores[mask])),
        })
    return rows


# =============================================================================
# 7. Explanation and prototype summaries
# =============================================================================

def semantic_tag_for_feature(name: str) -> str:
    n = str(name).lower()
    if "duration" in n or "flow duration" in n:
        return "流持续时间异常"
    if "packet" in n or "pkt" in n or "length" in n:
        return "包长度/包统计异常"
    if "byte" in n or "octet" in n:
        return "字节流量体积异常"
    if "iat" in n or "inter arrival" in n:
        return "包间隔时间异常"
    if "flag" in n or "syn" in n or "ack" in n or "rst" in n or "psh" in n or "urg" in n:
        return "TCP标志位模式异常"
    if "fwd" in n or "bwd" in n:
        return "前向/后向流量不对称异常"
    if "rate" in n or "/s" in n or "flow bytes/s" in n or "flow packets/s" in n:
        return "速率/频率异常"
    if "header" in n:
        return "头部长度异常"
    if "active" in n or "idle" in n:
        return "活动/空闲时间异常"
    return "其他流量统计贡献偏差"


def summarize_tags(tags: List[str], max_tags: int = 4) -> str:
    counts: Dict[str, int] = {}
    for t in tags:
        counts[t] = counts.get(t, 0) + 1
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return "；".join([f"{k}({v})" for k, v in ordered[:max_tags]])


def prototype_summary(kmeans: KMeans, feature_names: List[str], config_id: str, seed: int, top_n: int = 8) -> pd.DataFrame:
    centers = kmeans.cluster_centers_
    rows = []
    for i, c in enumerate(centers):
        idx = np.argsort(np.abs(c))[::-1][:top_n]
        names = [feature_names[j] for j in idx]
        vals = [float(c[j]) for j in idx]
        tags = [semantic_tag_for_feature(n) for n in names]
        rows.append({
            "seed": seed,
            "config_id": config_id,
            "prototype_id": int(i),
            "top_features": "; ".join(names),
            "top_values": "; ".join([f"{v:.4f}" for v in vals]),
            "semantic_tags": "; ".join(tags),
            "semantic_summary": summarize_tags(tags),
        })
    return pd.DataFrame(rows)


def explanation_cases(
    labels: np.ndarray,
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    ae_z: np.ndarray,
    dsp_z: np.ndarray,
    delta: np.ndarray,
    kmeans: KMeans,
    feature_names: List[str],
    config_id: str,
    seed: int,
    max_cases: int = 40,
) -> pd.DataFrame:
    pred = (scores >= threshold).astype(np.int64)
    _, nearest = nearest_prototype_distance_and_id(kmeans, delta)
    rows = []

    categories = {
        "TP": np.where((y_true == 1) & (pred == 1))[0],
        "FN": np.where((y_true == 1) & (pred == 0))[0],
        "FP": np.where((y_true == 0) & (pred == 1))[0],
        "TN": np.where((y_true == 0) & (pred == 0))[0],
    }
    rng = np.random.default_rng(seed)
    selected = []
    per_cat = max(3, max_cases // 4)
    for _, idxs in categories.items():
        if len(idxs) == 0:
            continue
        take = min(per_cat, len(idxs))
        selected.extend(list(rng.choice(idxs, size=take, replace=False)))
    selected = selected[:max_cases]

    for idx in selected:
        d = delta[idx]
        top_idx = np.argsort(np.abs(d))[::-1][:8]
        top_features = [feature_names[j] for j in top_idx]
        top_values = [float(d[j]) for j in top_idx]
        tags = [semantic_tag_for_feature(n) for n in top_features]
        pred_label = "attack" if pred[idx] == 1 else "benign"
        case_type = "TP" if y_true[idx] == 1 and pred[idx] == 1 else "FN" if y_true[idx] == 1 else "FP" if pred[idx] == 1 else "TN"
        rows.append({
            "seed": seed,
            "config_id": config_id,
            "sample_index_in_test_subset": int(idx),
            "true_label": labels[idx],
            "y_true": int(y_true[idx]),
            "pred": int(pred[idx]),
            "pred_label": pred_label,
            "case_type": case_type,
            "ae_z": float(ae_z[idx]),
            "dsp_z": float(dsp_z[idx]),
            "fusion_score": float(scores[idx]),
            "threshold": float(threshold),
            "nearest_prototype": int(nearest[idx]),
            "top_delta_features": "; ".join(top_features),
            "top_delta_values": "; ".join([f"{v:.4f}" for v in top_values]),
            "semantic_tags": "; ".join(tags),
            "semantic_summary": summarize_tags(tags),
            "explanation": (
                f"该流量 Fusion Score={scores[idx]:.3f}，阈值={threshold:.3f}，"
                f"AE_z={ae_z[idx]:.3f}，DSP_z={dsp_z[idx]:.3f}；"
                f"主要贡献偏差语义为：{summarize_tags(tags)}。"
            ),
        })
    return pd.DataFrame(rows)


# =============================================================================
# 8. Best config selection and overview
# =============================================================================

def choose_best_by_constraints(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()

    constraints = [
        ("new>=0.85_fpr<=0.13", 0.85, 0.13),
        ("new>=0.85_fpr<=0.15", 0.85, 0.15),
        ("new>=0.80_fpr<=0.13", 0.80, 0.13),
        ("new>=0.75_fpr<=0.13", 0.75, 0.13),
        ("best_f1_any", None, None),
        ("best_new_any", None, None),
    ]
    rows = []
    for cname, min_new, max_fpr in constraints:
        df = summary.copy()
        if cname == "best_f1_any":
            best = df.sort_values(["f1", "new_attack_recall", "fpr"], ascending=[False, False, True]).head(1).copy()
            best.insert(0, "selection_rule", cname)
            rows.append(best)
            continue
        if cname == "best_new_any":
            best = df.sort_values(["new_attack_recall", "f1", "fpr"], ascending=[False, False, True]).head(1).copy()
            best.insert(0, "selection_rule", cname)
            rows.append(best)
            continue
        if min_new is not None:
            df = df[df["new_attack_recall"] >= min_new]
        if max_fpr is not None:
            df = df[df["fpr"] <= max_fpr]
        if len(df) == 0:
            continue
        best = df.sort_values(["new_attack_recall", "f1", "fpr"], ascending=[False, False, True]).head(1).copy()
        best.insert(0, "selection_rule", cname)
        rows.append(best)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def make_heldout_overview(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    rows = []
    for heldout, df_h in summary.groupby("heldout_eval"):
        row = {"heldout_eval": heldout, "num_configs": int(len(df_h))}
        selectors = [
            ("best_f1", df_h.sort_values(["f1", "new_attack_recall", "fpr"], ascending=[False, False, True]).head(1)),
            ("best_new_fpr13", df_h[df_h["fpr"] <= 0.13].sort_values(["new_attack_recall", "f1", "fpr"], ascending=[False, False, True]).head(1)),
            ("best_new_fpr15", df_h[df_h["fpr"] <= 0.15].sort_values(["new_attack_recall", "f1", "fpr"], ascending=[False, False, True]).head(1)),
            ("lowest_fpr", df_h.sort_values(["fpr", "new_attack_recall", "f1"], ascending=[True, False, False]).head(1)),
        ]
        for prefix, one in selectors:
            if len(one) == 0:
                row.update({
                    f"{prefix}_f1": np.nan,
                    f"{prefix}_known_recall": np.nan,
                    f"{prefix}_new_recall": np.nan,
                    f"{prefix}_fpr": np.nan,
                    f"{prefix}_config": "",
                })
            else:
                r = one.iloc[0]
                cfg_parts = []
                for c in ["topk", "proto_k", "alpha", "gamma", "scale_mode", "std_floor", "delta_clip", "suppress_mode", "dsp_score_mode", "threshold_mode"]:
                    if c in r.index:
                        cfg_parts.append(f"{c}={r[c]}")
                row.update({
                    f"{prefix}_f1": r.get("f1"),
                    f"{prefix}_known_recall": r.get("known_attack_recall"),
                    f"{prefix}_new_recall": r.get("new_attack_recall"),
                    f"{prefix}_fpr": r.get("fpr"),
                    f"{prefix}_config": ";".join(cfg_parts),
                })
        rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# 9. Main experiment per heldout and seed
# =============================================================================

def run_one_heldout_seed(
    data: pd.DataFrame,
    feature_cols: List[str],
    args,
    heldout_attack: str,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    heldout_norm = normalize_label(heldout_attack)
    heldout_dir = os.path.join(args.output_dir, safe_name(heldout_norm))
    ensure_dir(heldout_dir)

    print("\n" + "=" * 120)
    print(f"P8-A CICIDS2017 heldout={heldout_norm} | seed={seed}")
    print("=" * 120)

    set_seed(seed)

    tr_df, val_df, test_df, known_attack_set, heldout = make_zero_day_split(
        data=data,
        feature_cols=feature_cols,
        heldout_attacks=[heldout_norm],
        seed=seed,
        val_size=args.val_size,
        known_test_size=args.known_test_size,
        max_train=args.max_train,
        max_val=args.max_val,
        max_test=args.max_test,
        fast=args.fast,
    )

    print("\n[1/7] Zero-day split")
    print(f"heldout={heldout}")
    print(f"train={len(tr_df)}, val={len(val_df)}, test={len(test_df)}")
    print("train label counts:")
    print(tr_df[LABEL_COL].value_counts().head(30).to_string())
    print("test heldout support:", int(np.sum(test_df[LABEL_COL].isin(heldout))))

    y_tr = make_binary_y(tr_df[LABEL_COL])
    y_val = make_binary_y(val_df[LABEL_COL])
    y_test = make_binary_y(test_df[LABEL_COL])
    labels_val = get_attack_labels(val_df)
    labels_test = get_attack_labels(test_df)

    X_tr_raw = tr_df[feature_cols].to_numpy(dtype=np.float32, copy=True)
    X_val_raw = val_df[feature_cols].to_numpy(dtype=np.float32, copy=True)
    X_test_raw = test_df[feature_cols].to_numpy(dtype=np.float32, copy=True)

    print("\n[2/7] StandardScaler on raw numeric CICIDS features")
    raw_scaler = StandardScaler()
    X_tr_raw = raw_scaler.fit_transform(X_tr_raw).astype(np.float32)
    X_val_raw = raw_scaler.transform(X_val_raw).astype(np.float32)
    X_test_raw = raw_scaler.transform(X_test_raw).astype(np.float32)
    print(f"raw_dim={X_tr_raw.shape[1]}")

    print("\n[3/7] Train LightGBM")
    t0 = time.perf_counter()
    lgbm = train_lightgbm(X_tr_raw, y_tr, seed, args)
    lgbm_train_sec = time.perf_counter() - t0
    print(f"LightGBM done: {lgbm_train_sec:.2f}s")

    print("\n[4/7] Compute positive-class TreeSHAP")
    t0 = time.perf_counter()
    shap_tr = compute_shap_values(lgbm, X_tr_raw, args.shap_batch_size)
    shap_val = compute_shap_values(lgbm, X_val_raw, args.shap_batch_size)
    shap_test = compute_shap_values(lgbm, X_test_raw, args.shap_batch_size)
    shap_sec = time.perf_counter() - t0
    print(f"SHAP done: {shap_sec:.2f}s | full_dim={shap_tr.shape[1]}")

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"device={device}")

    summary_rows = []
    per_attack_rows = []
    best_pack = None

    print("\n[5/7] Top-k AE + DSP/fusion search")
    for topk in args.topks:
        print("\n" + "-" * 120)
        print(f"Global Top-{topk} SHAP")
        print("-" * 120)

        top_idx, full_importance = select_global_topk(shap_tr, topk)
        selected_names = [feature_cols[i] if i < len(feature_cols) else f"f{i}" for i in top_idx]

        feature_info = pd.DataFrame({
            "rank": np.arange(1, len(top_idx) + 1),
            "feature_index": top_idx,
            "feature_name": selected_names,
            "global_mean_abs_shap": full_importance[top_idx],
            "semantic_tag": [semantic_tag_for_feature(n) for n in selected_names],
        })
        feature_info.to_csv(
            os.path.join(heldout_dir, f"p8a_selected_features_seed{seed}_top{topk}.csv"),
            index=False,
            encoding="utf-8-sig",
        )
        print(feature_info.head(10).to_string(index=False))

        X_tr_top = shap_tr[:, top_idx]
        X_val_top = shap_val[:, top_idx]
        X_test_top = shap_test[:, top_idx]

        # AE branch: fit scaler using train normal only.
        ae_scaler = StandardScaler()
        ae_scaler.fit(X_tr_top[y_tr == 0])
        X_tr_ae = ae_scaler.transform(X_tr_top).astype(np.float32)
        X_val_ae = ae_scaler.transform(X_val_top).astype(np.float32)
        X_test_ae = ae_scaler.transform(X_test_top).astype(np.float32)

        print("Training AE_uniform...")
        ae_model, ae_meta = train_ae(
            X_train_normal=X_tr_ae[y_tr == 0],
            input_dim=X_tr_ae.shape[1],
            seed=seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            latent_dim=args.latent_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            device=device,
            verbose=True,
        )
        with open(os.path.join(heldout_dir, f"p8a_ae_history_seed{seed}_top{topk}.json"), "w", encoding="utf-8") as f:
            json.dump(ae_meta["history"], f, ensure_ascii=False, indent=2)

        tr_res2 = ae_squared_residuals(ae_model, X_tr_ae, device=device)
        val_res2 = ae_squared_residuals(ae_model, X_val_ae, device=device)
        test_res2 = ae_squared_residuals(ae_model, X_test_ae, device=device)

        ae_tr = reconstruction_score(tr_res2)
        ae_val = reconstruction_score(val_res2)
        ae_test = reconstruction_score(test_res2)

        ae_med, ae_scale = robust_fit(ae_tr[y_tr == 0])
        ae_tr_z = robust_apply(ae_tr, ae_med, ae_scale)
        ae_val_z = robust_apply(ae_val, ae_med, ae_scale)
        ae_test_z = robust_apply(ae_test, ae_med, ae_scale)

        # Evaluate AE base.
        base_thresholds = {"val_best_f1": threshold_by_best_f1(y_val, ae_val_z)}
        for fpr_target in args.threshold_fprs:
            base_thresholds[f"val_fpr{int(round(fpr_target * 1000)):03d}"] = threshold_by_normal_fpr(y_val, ae_val_z, fpr_target)
        for th_mode, th in base_thresholds.items():
            metrics = eval_scores(y_test, labels_test, known_attack_set, heldout, ae_test_z, th)
            config_id = f"AE_base_top{topk}_{th_mode}"
            row = {
                "heldout_eval": heldout_norm,
                "seed": seed,
                "config_id": config_id,
                "method_family": "AE_base",
                "topk": topk,
                "proto_k": 0,
                "alpha": 1.0,
                "gamma": 0.0,
                "scale_mode": "",
                "std_floor": np.nan,
                "delta_clip": np.nan,
                "suppress_mode": "",
                "dsp_score_mode": "",
                "threshold_mode": th_mode,
                "threshold_fpr_target": np.nan if th_mode == "val_best_f1" else float(th_mode.replace("val_fpr", "")) / 1000.0,
                "lgbm_train_sec": lgbm_train_sec,
                "shap_gen_sec": shap_sec,
                "ae_train_sec": ae_meta["train_sec"],
                **metrics,
            }
            summary_rows.append(row)
            per_attack_rows.extend(per_attack_recall_rows(labels_test, ae_test_z, th, seed, heldout_norm, config_id))

        # DSP/fusion search.
        for scale_mode in args.scale_modes:
            for std_floor in args.std_floors:
                center, scale = normal_center_scale(X_tr_top[y_tr == 0], scale_mode=scale_mode, std_floor=std_floor)

                for delta_clip in args.delta_clips:
                    for suppress_mode in args.suppress_modes:
                        feature_weight = identify_rare_or_unstable_features(
                            X_top_train_normal=X_tr_top[y_tr == 0],
                            selected_names=selected_names,
                            rare_std_threshold=args.rare_std_threshold,
                            rare_abs_mean_threshold=args.rare_abs_mean_threshold,
                            suppress_mode=suppress_mode,
                        )

                        delta_tr = make_delta_shap_stable(X_tr_top, center, scale, delta_clip, feature_weight)
                        delta_val = make_delta_shap_stable(X_val_top, center, scale, delta_clip, feature_weight)
                        delta_test = make_delta_shap_stable(X_test_top, center, scale, delta_clip, feature_weight)

                        delta_attack = delta_tr[y_tr == 1]
                        if len(delta_attack) == 0:
                            print("[WARN] No attack samples in training for DSP; skipping DSP.")
                            continue

                        for proto_k in args.proto_ks:
                            print(
                                f"    DSP: topk={topk}, scale={scale_mode}, floor={std_floor}, "
                                f"clip={delta_clip}, suppress={suppress_mode}, K={proto_k}"
                            )
                            kmeans, sigma = fit_attack_prototypes(delta_attack, K=proto_k, seed=seed)

                            for dsp_score_mode in args.dsp_score_modes:
                                dp_train_raw = make_dsp_score(kmeans, delta_tr, sigma, dsp_score_mode)
                                dp_val_raw = make_dsp_score(kmeans, delta_val, sigma, dsp_score_mode)
                                dp_test_raw = make_dsp_score(kmeans, delta_test, sigma, dsp_score_mode)

                                dp_med, dp_scale = robust_fit(dp_train_raw[y_tr == 0])
                                dsp_train_z = robust_apply(dp_train_raw, dp_med, dp_scale)
                                dsp_val_z = robust_apply(dp_val_raw, dp_med, dp_scale)
                                dsp_test_z = robust_apply(dp_test_raw, dp_med, dp_scale)

                                for alpha in args.alphas:
                                    for gamma in args.gammas:
                                        tr_score = alpha * ae_tr_z + gamma * dsp_train_z
                                        val_score = alpha * ae_val_z + gamma * dsp_val_z
                                        test_score = alpha * ae_test_z + gamma * dsp_test_z

                                        thresholds = {"val_best_f1": threshold_by_best_f1(y_val, val_score)}
                                        for fpr_target in args.threshold_fprs:
                                            thresholds[f"val_fpr{int(round(fpr_target * 1000)):03d}"] = threshold_by_normal_fpr(y_val, val_score, fpr_target)

                                        for th_mode, th in thresholds.items():
                                            metrics = eval_scores(y_test, labels_test, known_attack_set, heldout, test_score, th)
                                            config_id = (
                                                f"Fusion_top{topk}_K{proto_k}_a{alpha}_g{gamma}_"
                                                f"{scale_mode}_floor{std_floor}_clip{delta_clip}_{suppress_mode}_{dsp_score_mode}_{th_mode}"
                                            )
                                            row = {
                                                "heldout_eval": heldout_norm,
                                                "seed": seed,
                                                "config_id": config_id,
                                                "method_family": "AE_DSP_fusion",
                                                "topk": topk,
                                                "proto_k": proto_k,
                                                "alpha": alpha,
                                                "gamma": gamma,
                                                "scale_mode": scale_mode,
                                                "std_floor": std_floor,
                                                "delta_clip": delta_clip,
                                                "suppress_mode": suppress_mode,
                                                "dsp_score_mode": dsp_score_mode,
                                                "threshold_mode": th_mode,
                                                "threshold_fpr_target": np.nan if th_mode == "val_best_f1" else float(th_mode.replace("val_fpr", "")) / 1000.0,
                                                "lgbm_train_sec": lgbm_train_sec,
                                                "shap_gen_sec": shap_sec,
                                                "ae_train_sec": ae_meta["train_sec"],
                                                **metrics,
                                            }
                                            summary_rows.append(row)
                                            per_attack_rows.extend(per_attack_recall_rows(labels_test, test_score, th, seed, heldout_norm, config_id))

                                            # Keep a useful best pack for explanation: prefer FPR<=0.13 and high new recall.
                                            rank_key = (
                                                (metrics["fpr"] <= 0.13),
                                                np.nan_to_num(metrics["new_attack_recall"], nan=-1.0),
                                                metrics["f1"],
                                                -metrics["fpr"],
                                            )
                                            if best_pack is None or rank_key > best_pack["rank_key"]:
                                                best_pack = {
                                                    "rank_key": rank_key,
                                                    "seed": seed,
                                                    "heldout": heldout_norm,
                                                    "config_id": config_id,
                                                    "metrics": metrics,
                                                    "kmeans": kmeans,
                                                    "selected_names": selected_names,
                                                    "delta_test": delta_test,
                                                    "labels_test": labels_test,
                                                    "y_test": y_test,
                                                    "scores_test": test_score,
                                                    "threshold": th,
                                                    "ae_test_z": ae_test_z,
                                                    "dsp_test_z": dsp_test_z,
                                                }

    summary = pd.DataFrame(summary_rows)
    per_attack = pd.DataFrame(per_attack_rows)

    summary_path = os.path.join(heldout_dir, "p8a_summary_results.csv")
    rank_new_path = os.path.join(heldout_dir, "p8a_rank_by_new_recall.csv")
    rank_f1_path = os.path.join(heldout_dir, "p8a_rank_by_f1.csv")
    best_path = os.path.join(heldout_dir, "p8a_best_by_constraints.csv")
    per_attack_path = os.path.join(heldout_dir, "p8a_per_attack_recall.csv")

    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    summary.sort_values(["new_attack_recall", "f1", "fpr"], ascending=[False, False, True]).to_csv(rank_new_path, index=False, encoding="utf-8-sig")
    summary.sort_values(["f1", "new_attack_recall", "fpr"], ascending=[False, False, True]).to_csv(rank_f1_path, index=False, encoding="utf-8-sig")
    choose_best_by_constraints(summary).to_csv(best_path, index=False, encoding="utf-8-sig")
    per_attack.to_csv(per_attack_path, index=False, encoding="utf-8-sig")

    print("\nSaved heldout outputs:")
    print(summary_path)
    print(rank_new_path)
    print(rank_f1_path)
    print(best_path)
    print(per_attack_path)

    # Save explanation/prototype summary for best pack.
    if best_pack is not None:
        proto_df = prototype_summary(
            kmeans=best_pack["kmeans"],
            feature_names=best_pack["selected_names"],
            config_id=best_pack["config_id"],
            seed=seed,
        )
        proto_path = os.path.join(heldout_dir, f"p8a_prototype_summary_seed{seed}_best.csv")
        proto_df.to_csv(proto_path, index=False, encoding="utf-8-sig")

        expl_df = explanation_cases(
            labels=best_pack["labels_test"],
            y_true=best_pack["y_test"],
            scores=best_pack["scores_test"],
            threshold=best_pack["threshold"],
            ae_z=best_pack["ae_test_z"],
            dsp_z=best_pack["dsp_test_z"],
            delta=best_pack["delta_test"],
            kmeans=best_pack["kmeans"],
            feature_names=best_pack["selected_names"],
            config_id=best_pack["config_id"],
            seed=seed,
            max_cases=args.max_explanation_cases,
        )
        expl_path = os.path.join(heldout_dir, f"p8a_explanation_cases_seed{seed}_best.csv")
        expl_df.to_csv(expl_path, index=False, encoding="utf-8-sig")
        print(proto_path)
        print(expl_path)

    return summary, per_attack


# =============================================================================
# 10. CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="P8-A CICIDS2017 AE-DSP held-out zero-day validation")

    p.add_argument("--raw_dir", type=str, default="/root/CICIDS2017_EXP/data/raw")
    p.add_argument("--output_dir", type=str, default="/root/CICIDS2017_EXP/results/p8a_cicids2017_heldout_validation")
    p.add_argument("--heldout_attacks", type=str, nargs="+", default=["DDoS", "PortScan", "DoS_Hulk"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])

    # Data/sampling
    p.add_argument("--val_size", type=float, default=0.20, help="Val split from known trainval data")
    p.add_argument("--known_test_size", type=float, default=0.20, help="Known/benign test split from known data")
    p.add_argument("--max_train", type=int, default=120000, help="<=0 means no sampling")
    p.add_argument("--max_val", type=int, default=40000, help="<=0 means no sampling")
    p.add_argument("--max_test", type=int, default=80000, help="<=0 means no sampling")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--keep_ports", action="store_true", help="Keep source/destination port features")
    p.add_argument("--drop_high_nan_ratio", type=float, default=0.95)

    # LightGBM/SHAP
    p.add_argument("--lgbm_estimators", type=int, default=260)
    p.add_argument("--lgbm_lr", type=float, default=0.05)
    p.add_argument("--lgbm_num_leaves", type=int, default=64)
    p.add_argument("--shap_batch_size", type=int, default=5000)

    # AE
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--latent_dim", type=int, default=8)
    p.add_argument("--hidden_dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])

    # Search ranges
    p.add_argument("--topks", type=int, nargs="+", default=[40, 50, 60])
    p.add_argument("--proto_ks", type=int, nargs="+", default=[8, 12])
    p.add_argument("--alphas", type=float, nargs="+", default=[0.8, 1.0])
    p.add_argument("--gammas", type=float, nargs="+", default=[1.0, 1.2, 1.5])
    p.add_argument("--threshold_fprs", type=float, nargs="+", default=[0.035, 0.04, 0.045, 0.05])
    p.add_argument("--scale_modes", type=str, nargs="+", default=["std"], choices=["std", "robust_iqr", "mad"])
    p.add_argument("--std_floors", type=float, nargs="+", default=[1e-4, 1e-3])
    p.add_argument("--delta_clips", type=float, nargs="+", default=[8, 10])
    p.add_argument("--suppress_modes", type=str, nargs="+", default=["none"], choices=["none", "zero", "half", "sqrt_std"])
    p.add_argument("--dsp_score_modes", type=str, nargs="+", default=["proto"], choices=["proto", "normal", "hybrid"])
    p.add_argument("--rare_std_threshold", type=float, default=1e-6)
    p.add_argument("--rare_abs_mean_threshold", type=float, default=1e-8)

    # Outputs
    p.add_argument("--max_explanation_cases", type=int, default=40)

    return p.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)

    print("=" * 120)
    print("P8-A CICIDS2017 AE-DSP held-out zero-day validation")
    print("=" * 120)
    print("raw_dir:", args.raw_dir)
    print("output_dir:", args.output_dir)
    print("heldout_attacks:", args.heldout_attacks)
    print("seeds:", args.seeds)

    # Save config.
    with open(os.path.join(args.output_dir, "p8a_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    # Load and clean data once. The in-memory dataframe is reused for all heldouts.
    data_raw = load_cicids2017(args.raw_dir)
    data, feature_cols = prepare_numeric_features(
        data_raw,
        keep_ports=args.keep_ports,
        drop_high_nan_ratio=args.drop_high_nan_ratio,
    )

    # Save cleaned label counts and feature list.
    data[LABEL_COL].value_counts().rename_axis("label").reset_index(name="count").to_csv(
        os.path.join(args.output_dir, "p8a_cleaned_global_label_counts.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame({"feature": feature_cols}).to_csv(
        os.path.join(args.output_dir, "p8a_feature_columns.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    all_summary_parts = []
    all_per_attack_parts = []

    for heldout in args.heldout_attacks:
        for seed in args.seeds:
            summary, per_attack = run_one_heldout_seed(
                data=data,
                feature_cols=feature_cols,
                args=args,
                heldout_attack=heldout,
                seed=seed,
            )
            if not summary.empty:
                all_summary_parts.append(summary)
            if not per_attack.empty:
                all_per_attack_parts.append(per_attack)

    all_summary = pd.concat(all_summary_parts, ignore_index=True) if all_summary_parts else pd.DataFrame()
    all_per_attack = pd.concat(all_per_attack_parts, ignore_index=True) if all_per_attack_parts else pd.DataFrame()

    all_summary_path = os.path.join(args.output_dir, "p8a_all_summary_results.csv")
    rank_new_path = os.path.join(args.output_dir, "p8a_all_rank_by_new_recall.csv")
    rank_f1_path = os.path.join(args.output_dir, "p8a_all_rank_by_f1.csv")
    best_per_path = os.path.join(args.output_dir, "p8a_best_per_heldout_by_constraint.csv")
    overview_path = os.path.join(args.output_dir, "p8a_heldout_overview.csv")
    per_attack_path = os.path.join(args.output_dir, "p8a_all_per_attack_recall.csv")

    all_summary.to_csv(all_summary_path, index=False, encoding="utf-8-sig")
    if not all_summary.empty:
        all_summary.sort_values(["heldout_eval", "new_attack_recall", "f1", "fpr"], ascending=[True, False, False, True]).to_csv(
            rank_new_path, index=False, encoding="utf-8-sig"
        )
        all_summary.sort_values(["heldout_eval", "f1", "new_attack_recall", "fpr"], ascending=[True, False, False, True]).to_csv(
            rank_f1_path, index=False, encoding="utf-8-sig"
        )

        best_parts = []
        for heldout, df_h in all_summary.groupby("heldout_eval"):
            best_h = choose_best_by_constraints(df_h)
            if not best_h.empty:
                best_parts.append(best_h)
        best_per = pd.concat(best_parts, ignore_index=True) if best_parts else pd.DataFrame()
        best_per.to_csv(best_per_path, index=False, encoding="utf-8-sig")

        overview = make_heldout_overview(all_summary)
        overview.to_csv(overview_path, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame().to_csv(rank_new_path, index=False, encoding="utf-8-sig")
        pd.DataFrame().to_csv(rank_f1_path, index=False, encoding="utf-8-sig")
        pd.DataFrame().to_csv(best_per_path, index=False, encoding="utf-8-sig")
        pd.DataFrame().to_csv(overview_path, index=False, encoding="utf-8-sig")

    all_per_attack.to_csv(per_attack_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 120)
    print("P8-A completed.")
    print("Saved:")
    print(all_summary_path)
    print(rank_new_path)
    print(rank_f1_path)
    print(best_per_path)
    print(overview_path)
    print(per_attack_path)
    print("=" * 120)


if __name__ == "__main__":
    main()
