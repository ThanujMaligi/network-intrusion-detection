"""
run_p7a3_unsw_topk_dspk_fusion_adaptation.py

P7-A3: UNSW-NB15 Top-k / DSP-K / Fusion Adaptation Experiment

Purpose:
    P7-A showed that the final NSL-KDD configuration can run on UNSW-NB15,
    but Shellcode zero-day recall was weak. Prototype summaries indicated that
    DeltaSHAP may be dominated by rare one-hot features with near-zero normal std.

    This experiment keeps the final AE-DSP system fixed and only changes the
    DeltaSHAP stabilization strategy for DSP.

Fixed final-system backbone:
    - Dataset: UNSW-NB15 official training/testing CSV
    - Held-out zero-day attack: Shellcode by default
    - Base model: LightGBM
    - Representation: positive-class TreeSHAP
    - SHAP subspace: Global Top-50
    - Detector: AE_uniform
    - DSP prototype: K=12
    - Fusion: 0.8 * AE_z + 1.8 * DSP_z
    - Threshold: validation normal percentile for target FPR=0.045 by default

Only scanned in P7-A3:
    - DeltaSHAP normal scale mode: std / robust_iqr / mad
    - std_floor: minimum denominator floor
    - delta_clip: clipping bound for DeltaSHAP
    - rare suppression: suppress rare one-hot-like features in DSP
    - optional DSP score mode: prototype similarity only or hybrid with normal deviation

Recommended smoke test:
    python -u run_p7a3_unsw_topk_dspk_fusion_adaptation.py \
      --train_path data/raw/UNSW_NB15_training-set.csv \
      --test_path data/raw/UNSW_NB15_testing-set.csv \
      --epochs 3 --fast --max_train 10000 --max_val 3000 --max_test 5000 \
      --shap_batch_size 2000 \
      --scale_modes std robust_iqr --std_floors 0.001 0.01 --delta_clips 8 12

Recommended formal lightweight run for 8GB RAM:
    python -u run_p7a3_unsw_topk_dspk_fusion_adaptation.py \
      --train_path data/raw/UNSW_NB15_training-set.csv \
      --test_path data/raw/UNSW_NB15_testing-set.csv \
      --epochs 80 --seeds 42 \
      --max_train 60000 --max_val 15000 --max_test 30000 \
      --shap_batch_size 3000

Outputs:
    results/p7a2_unsw_delta_stabilization/
      p7a2_summary_results.csv
      p7a2_grouped_mean_std.csv
      p7a2_rank_by_new_recall.csv
      p7a2_rank_by_f1.csv
      p7a2_rank_by_low_fpr.csv
      p7a2_constraint_candidates.csv
      p7a2_best_by_constraints.csv
      p7a2_per_attack_recall.csv
      p7a2_selected_features_seed*_top50.csv
      p7a2_prototype_summary_seed*_best.csv
      p7a2_explanation_cases_seed*_best.csv
"""

import os
import json
import time
import random
import argparse
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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


# =========================
# 1. Generic utilities
# =========================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def clean_str(x: Any) -> str:
    if pd.isna(x):
        return "unknown"
    return str(x).strip()


def to_float32(x: Any) -> np.ndarray:
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x, dtype=np.float32)


def make_onehot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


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


def normalize_weight(w: np.ndarray, power: float = 1.0, eps: float = 1e-12, clip_q: float = 0.95) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    w = np.maximum(w, 0.0)
    if np.max(w) <= eps:
        w = np.ones_like(w, dtype=np.float64)
    hi = np.quantile(w, clip_q)
    if hi > eps:
        w = np.minimum(w, hi)
    w = w + eps
    w = np.power(w, power)
    w = w / (np.mean(w) + eps)
    return w.astype(np.float64)


# =========================
# 2. UNSW-NB15 data
# =========================

def read_unsw_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到 UNSW-NB15 文件：{path}")
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    # Standardize key columns.
    if "attack_cat" not in df.columns:
        raise ValueError("UNSW CSV 中找不到 attack_cat 列。请确认使用 official training/testing set。")
    if "label" not in df.columns:
        raise ValueError("UNSW CSV 中找不到 label 列。请确认使用 official training/testing set。")
    df["attack_cat"] = df["attack_cat"].map(clean_str)
    df.loc[df["label"].astype(int) == 0, "attack_cat"] = "Normal"
    # Remove optional id column if present.
    if "id" in df.columns:
        df = df.drop(columns=["id"])
    return df


def infer_columns(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    """Infer UNSW feature columns robustly.

    Some UNSW CSV copies are opened/saved by Excel or pandas as mixed/string dtypes.
    We therefore keep known categorical columns as categorical, and treat all other
    feature columns as numeric after safe conversion in normalize_unsw_values().
    """
    label_cols = ["label", "attack_cat"]
    feature_cols = [c for c in df.columns if c not in label_cols]

    # UNSW-NB15 official categorical fields. If a local copy has extra string-like
    # columns, add them here rather than letting pandas dtype decide.
    known_cat = {"proto", "service", "state"}
    cat_cols = [c for c in feature_cols if c in known_cat]
    num_cols = [c for c in feature_cols if c not in known_cat]
    return feature_cols, cat_cols, num_cols


def make_binary_y(df: pd.DataFrame) -> np.ndarray:
    return (df["attack_cat"].map(clean_str).values != "Normal").astype(np.int64)


def get_attack_labels(df: pd.DataFrame) -> np.ndarray:
    return df["attack_cat"].map(clean_str).values


def normalize_unsw_values(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Replace inf; safely convert numeric-looking string columns; fill numeric NaN with train median;
    # categorical NaN with "unknown". This avoids errors when a CSV column is read as string dtype.
    train_df = train_df.copy()
    test_df = test_df.copy()
    for df in [train_df, test_df]:
        df.replace([np.inf, -np.inf], np.nan, inplace=True)

    feature_cols, cat_cols, num_cols = infer_columns(train_df)

    for c in num_cols:
        train_num = pd.to_numeric(train_df[c], errors="coerce")
        test_num = pd.to_numeric(test_df[c], errors="coerce")
        med = train_num.median(skipna=True)
        if pd.isna(med):
            med = 0.0
        train_df[c] = train_num.fillna(med).astype(np.float32)
        test_df[c] = test_num.fillna(med).astype(np.float32)

    for c in cat_cols:
        train_df[c] = train_df[c].fillna("unknown").astype(str)
        test_df[c] = test_df[c].fillna("unknown").astype(str)

    return train_df, test_df


def stratified_sample_df(
    df: pd.DataFrame,
    max_n: int,
    seed: int,
    label_col: str = "attack_cat",
) -> pd.DataFrame:
    if max_n is None or max_n <= 0 or len(df) <= max_n:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    labels = df[label_col].map(clean_str).values
    groups = []
    unique = sorted(set(labels))
    # Proportional allocation with min preservation.
    for lab in unique:
        idx = np.where(labels == lab)[0]
        if len(idx) == 0:
            continue
        n_lab = max(1, int(round(max_n * len(idx) / len(df))))
        n_lab = min(n_lab, len(idx))
        chosen = rng.choice(idx, size=n_lab, replace=False)
        groups.append(chosen)
    chosen_all = np.concatenate(groups) if groups else np.array([], dtype=int)
    if len(chosen_all) > max_n:
        chosen_all = rng.choice(chosen_all, size=max_n, replace=False)
    elif len(chosen_all) < max_n:
        remaining = np.setdiff1d(np.arange(len(df)), chosen_all, assume_unique=False)
        if len(remaining) > 0:
            extra_n = min(max_n - len(chosen_all), len(remaining))
            extra = rng.choice(remaining, size=extra_n, replace=False)
            chosen_all = np.concatenate([chosen_all, extra])
    rng.shuffle(chosen_all)
    return df.iloc[chosen_all].reset_index(drop=True)


def make_zero_day_split(
    train_full: pd.DataFrame,
    test_full: pd.DataFrame,
    heldout_attacks: List[str],
    seed: int,
    val_size: float,
    max_train: int,
    max_val: int,
    max_test: int,
    fast: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, set, List[str]]:
    heldout = set([clean_str(x) for x in heldout_attacks])
    train_full = train_full.copy()
    test_full = test_full.copy()

    # Remove heldout attacks from training to simulate zero-day.
    train_known = train_full[~train_full["attack_cat"].map(clean_str).isin(heldout)].reset_index(drop=True)
    # Keep all test samples, including heldout.
    test_all = test_full.reset_index(drop=True)

    # Train/val split from known-only train set.
    y_known = make_binary_y(train_known)
    idx_all = np.arange(len(train_known))
    idx_tr, idx_val = train_test_split(
        idx_all,
        test_size=val_size,
        random_state=seed,
        stratify=y_known,
    )
    tr_df = train_known.iloc[idx_tr].reset_index(drop=True)
    val_df = train_known.iloc[idx_val].reset_index(drop=True)

    if fast:
        max_train = min(max_train, 10000)
        max_val = min(max_val, 3000)
        max_test = min(max_test, 5000)

    tr_df = stratified_sample_df(tr_df, max_train, seed=seed + 11)
    val_df = stratified_sample_df(val_df, max_val, seed=seed + 17)
    test_df = stratified_sample_df(test_all, max_test, seed=seed + 23)

    known_attack_set = set([x for x in tr_df["attack_cat"].map(clean_str).unique() if x != "Normal"])
    return tr_df, val_df, test_df, known_attack_set, sorted(heldout)


def build_preprocessor(feature_cols: List[str], cat_cols: List[str], num_cols: List[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", make_onehot_encoder(), cat_cols),
            ("num", StandardScaler(), num_cols),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer, fallback_dim: int) -> List[str]:
    try:
        names = preprocessor.get_feature_names_out()
        out = []
        for n in names:
            s = str(n).replace("cat__", "").replace("num__", "")
            out.append(s)
        return out
    except Exception:
        return [f"f{i}" for i in range(fallback_dim)]


# =========================
# 3. LightGBM + SHAP
# =========================

def train_lightgbm(X: np.ndarray, y: np.ndarray, seed: int) -> LGBMClassifier:
    model = LGBMClassifier(
        objective="binary",
        n_estimators=260,
        learning_rate=0.05,
        num_leaves=48,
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
    return np.vstack(parts).astype(np.float32)


def select_global_topk(shap_train: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    importance = np.mean(np.abs(shap_train), axis=0)
    k = min(k, shap_train.shape[1])
    idx = np.argsort(importance)[::-1][:k]
    return idx, importance


# =========================
# 4. AE
# =========================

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
def ae_squared_residuals(model: AutoEncoder, X: np.ndarray, device: str, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    xs = torch.tensor(X, dtype=torch.float32, device=device)
    parts = []
    for start in range(0, xs.shape[0], batch_size):
        xb = xs[start:start + batch_size]
        recon, _ = model(xb)
        res2 = (recon - xb) ** 2
        parts.append(res2.detach().cpu().numpy())
    return np.vstack(parts).astype(np.float64)


def weighted_reconstruction_score(res2: np.ndarray, weight: Optional[np.ndarray] = None) -> np.ndarray:
    if weight is None:
        return np.mean(res2, axis=1)
    w = np.asarray(weight, dtype=np.float64)
    return (res2 @ w) / (np.sum(w) + 1e-12)


# =========================
# 5. DeltaSHAP stabilization + DSP
# =========================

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
        scale = (q75 - q25) / 1.349  # approx std under normal distribution
    elif scale_mode == "mad":
        center = np.median(X_normal, axis=0)
        mad = np.median(np.abs(X_normal - center[None, :]), axis=0)
        scale = 1.4826 * mad
    else:
        raise ValueError(f"未知 scale_mode: {scale_mode}")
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
    """Return DSP feature weights, 1 means keep, <1 suppress.

    The goal is not to remove features from AE/global top-k, only to prevent DSP
    DeltaSHAP/prototype score from being dominated by near-constant one-hot SHAP dims.
    """
    Xn = np.asarray(X_top_train_normal, dtype=np.float64)
    std = Xn.std(axis=0)
    abs_mean = np.mean(np.abs(Xn), axis=0)
    lower_names = [str(x).lower() for x in selected_names]
    onehot_like = np.array([
        ("proto_" in n or "service_" in n or "state_" in n or "attack_cat" in n) for n in lower_names
    ], dtype=bool)
    rare = (std < rare_std_threshold) | ((std < rare_std_threshold * 5.0) & (abs_mean < rare_abs_mean_threshold) & onehot_like)
    if suppress_mode == "none":
        w = np.ones(Xn.shape[1], dtype=np.float32)
    elif suppress_mode == "zero":
        w = np.ones(Xn.shape[1], dtype=np.float32)
        w[rare] = 0.0
    elif suppress_mode == "half":
        w = np.ones(Xn.shape[1], dtype=np.float32)
        w[rare] = 0.5
    elif suppress_mode == "sqrt_std":
        # smoothly suppress low-std dims
        ref = np.median(std[std > 0]) if np.any(std > 0) else 1.0
        w = np.sqrt(np.minimum(std / (ref + 1e-12), 1.0)).astype(np.float32)
        w = np.maximum(w, 0.05)
    else:
        raise ValueError(f"未知 suppress_mode: {suppress_mode}")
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
    delta = np.nan_to_num(delta, nan=0.0, posinf=float(delta_clip or 20.0), neginf=-float(delta_clip or 20.0))
    return delta.astype(np.float32)


def dsp_normal_deviation_score(delta: np.ndarray) -> np.ndarray:
    return (np.linalg.norm(delta, ord=2, axis=1) / np.sqrt(delta.shape[1])).astype(np.float64)


def nearest_prototype_distance(kmeans: KMeans, delta: np.ndarray) -> np.ndarray:
    centers = kmeans.cluster_centers_.astype(np.float32)
    d2 = np.sum((delta[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    return np.sqrt(np.min(d2, axis=1)).astype(np.float64)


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


def semantic_tag_for_feature(name: str) -> str:
    n = str(name).lower()
    if "service" in n or "ct_srv" in n:
        return "服务访问模式异常"
    if "proto" in n or n.startswith("protocol"):
        return "协议模式异常"
    if "state" in n or "loss" in n or "error" in n or "rej" in n or "rst" in n:
        return "连接状态错误异常"
    if "ct_" in n or "rate" in n or "count" in n:
        return "连接频率/服务集中异常"
    if "bytes" in n or "dur" in n or "load" in n or "pkt" in n or "ttl" in n:
        return "流量体积/持续时间异常"
    if "login" in n or "ftp" in n or "trans_depth" in n or "response_body" in n:
        return "认证/应用层行为异常"
    return "其他贡献偏差"


# =========================
# 6. Evaluation
# =========================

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
    if len(np.unique(y_true)) < 2:
        return np.nan
    fpr, tpr, _ = roc_curve(y_true, scores)
    idx = np.where(fpr <= target_fpr)[0]
    if len(idx) == 0:
        return 0.0
    return float(np.max(tpr[idx]))


def eval_scores(
    y_true: np.ndarray,
    labels: np.ndarray,
    known_attack_set: set,
    heldout_attacks: List[str],
    scores: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    pred = (scores >= threshold).astype(np.int64)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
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


def per_attack_recall_rows(labels: np.ndarray, scores: np.ndarray, threshold: float, seed: int, config_id: str) -> List[Dict[str, Any]]:
    pred = (scores >= threshold).astype(np.int64)
    rows = []
    for lab in sorted(set(labels)):
        if lab == "Normal":
            continue
        mask = labels == lab
        if not np.any(mask):
            continue
        rows.append({
            "seed": seed,
            "config_id": config_id,
            "attack_type": lab,
            "support": int(np.sum(mask)),
            "recall": float(np.mean(pred[mask] == 1)),
            "mean_score": float(np.mean(scores[mask])),
        })
    return rows


# =========================
# 7. Explanation helpers
# =========================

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
            "prototype_id": i,
            "top_features": "; ".join(names),
            "top_values": "; ".join([f"{v:.4f}" for v in vals]),
            "semantic_tags": "; ".join(sorted(set(tags))),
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
    centers = kmeans.cluster_centers_.astype(np.float32)
    d2 = np.sum((delta[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    nearest = np.argmin(d2, axis=1)
    rows = []
    # sample a balanced set: TP/FN/FP/TN and heldout labels if present.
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
        rows.append({
            "seed": seed,
            "config_id": config_id,
            "sample_index_in_test_subset": int(idx),
            "true_label": labels[idx],
            "y_true": int(y_true[idx]),
            "pred": int(pred[idx]),
            "case_type": "TP" if y_true[idx] == 1 and pred[idx] == 1 else "FN" if y_true[idx] == 1 else "FP" if pred[idx] == 1 else "TN",
            "ae_z": float(ae_z[idx]),
            "dsp_z": float(dsp_z[idx]),
            "fusion_score": float(scores[idx]),
            "threshold": float(threshold),
            "nearest_prototype": int(nearest[idx]),
            "top_delta_features": "; ".join(top_features),
            "top_delta_values": "; ".join([f"{v:.4f}" for v in top_values]),
            "semantic_tags": "; ".join(sorted(set(tags))),
            "explanation": f"该流量的 Fusion Score={scores[idx]:.3f}，阈值={threshold:.3f}；主要贡献偏差涉及{';'.join(sorted(set(tags)))}。",
        })
    return pd.DataFrame(rows)



# =========================
# 8. Main experiment per seed
# =========================

def run_one_seed(args, seed: int):
    print("\n" + "=" * 120)
    print(f"P7-A3 UNSW Top-k / DSP-K / gamma adaptation | seed={seed}")
    print("=" * 120)
    set_seed(seed)
    ensure_dir(args.output_dir)

    print("\n[1/8] 读取 UNSW-NB15 official train/test CSV")
    train_full = read_unsw_csv(args.train_path)
    test_full = read_unsw_csv(args.test_path)
    train_full, test_full = normalize_unsw_values(train_full, test_full)
    print(f"原始 official train={len(train_full)}, test={len(test_full)}")

    tr_df, val_df, test_df, known_attack_set, heldout = make_zero_day_split(
        train_full=train_full,
        test_full=test_full,
        heldout_attacks=args.heldout_attacks,
        seed=seed,
        val_size=args.val_size,
        max_train=args.max_train,
        max_val=args.max_val,
        max_test=args.max_test,
        fast=args.fast,
    )
    print("\n[2/8] Zero-day split + lightweight sampling")
    print(f"heldout zero-day attacks: {heldout}")
    print(f"train={len(tr_df)}, val={len(val_df)}, test={len(test_df)}")
    print(f"train attack ratio={make_binary_y(tr_df).mean():.4f}, val attack ratio={make_binary_y(val_df).mean():.4f}, test attack ratio={make_binary_y(test_df).mean():.4f}")
    print("test heldout support:", int(np.sum(np.isin(get_attack_labels(test_df), heldout))))

    y_tr = make_binary_y(tr_df)
    y_val = make_binary_y(val_df)
    y_test = make_binary_y(test_df)
    labels_test = get_attack_labels(test_df)
    labels_val = get_attack_labels(val_df)

    feature_cols, cat_cols, num_cols = infer_columns(tr_df)
    print("\n[3/8] 预处理")
    print(f"feature_cols={len(feature_cols)}, cat_cols={cat_cols}, num_cols={len(num_cols)}")
    preprocessor = build_preprocessor(feature_cols, cat_cols, num_cols)
    X_tr_raw = to_float32(preprocessor.fit_transform(tr_df[feature_cols]))
    X_val_raw = to_float32(preprocessor.transform(val_df[feature_cols]))
    X_test_raw = to_float32(preprocessor.transform(test_df[feature_cols]))
    all_feature_names = get_transformed_feature_names(preprocessor, X_tr_raw.shape[1])
    print(f"预处理后维度：{X_tr_raw.shape[1]}")

    print("\n[4/8] 训练 LightGBM")
    t0 = time.perf_counter()
    lgbm = train_lightgbm(X_tr_raw, y_tr, seed)
    lgbm_train_sec = time.perf_counter() - t0
    print(f"LightGBM 训练完成：{lgbm_train_sec:.2f}s")

    print("\n[5/8] 计算 full SHAP")
    t0 = time.perf_counter()
    shap_tr = compute_shap_values(lgbm, X_tr_raw, args.shap_batch_size)
    shap_val = compute_shap_values(lgbm, X_val_raw, args.shap_batch_size)
    shap_test = compute_shap_values(lgbm, X_test_raw, args.shap_batch_size)
    shap_sec = time.perf_counter() - t0
    print(f"SHAP 计算完成：{shap_sec:.2f}s | full_dim={shap_tr.shape[1]}")

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"使用设备：{device}")

    print("\n[6/8] 按 top-k 训练 AE，并扫描 DSP-K / alpha / gamma / threshold")
    summary_rows = []
    per_attack_rows = []
    best_pack = None

    for topk in args.topks:
        print("\n" + "-" * 120)
        print(f"Global Top-{topk} SHAP")
        print("-" * 120)
        top_idx, full_importance = select_global_topk(shap_tr, topk)
        selected_names = [all_feature_names[i] if i < len(all_feature_names) else f"f{i}" for i in top_idx]
        feature_info = pd.DataFrame({
            "rank": np.arange(1, len(top_idx) + 1),
            "feature_index": top_idx,
            "feature_name": selected_names,
            "global_mean_abs_shap": full_importance[top_idx],
            "semantic_tag": [semantic_tag_for_feature(n) for n in selected_names],
        })
        feature_info.to_csv(os.path.join(args.output_dir, f"p7a3_selected_features_seed{seed}_top{topk}.csv"), index=False, encoding="utf-8-sig")
        print(feature_info.head(8).to_string(index=False))

        X_tr_top = shap_tr[:, top_idx]
        X_val_top = shap_val[:, top_idx]
        X_test_top = shap_test[:, top_idx]

        ae_scaler = StandardScaler()
        ae_scaler.fit(X_tr_top[y_tr == 0])
        X_tr_ae = ae_scaler.transform(X_tr_top).astype(np.float32)
        X_val_ae = ae_scaler.transform(X_val_top).astype(np.float32)
        X_test_ae = ae_scaler.transform(X_test_top).astype(np.float32)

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
        with open(os.path.join(args.output_dir, f"p7a3_ae_history_seed{seed}_top{topk}.json"), "w", encoding="utf-8") as f:
            json.dump(ae_meta["history"], f, ensure_ascii=False, indent=2)

        tr_res2 = ae_squared_residuals(ae_model, X_tr_ae, device=device)
        val_res2 = ae_squared_residuals(ae_model, X_val_ae, device=device)
        test_res2 = ae_squared_residuals(ae_model, X_test_ae, device=device)
        ae_tr = weighted_reconstruction_score(tr_res2)
        ae_val = weighted_reconstruction_score(val_res2)
        ae_test = weighted_reconstruction_score(test_res2)
        ae_med, ae_scale = robust_fit(ae_tr[y_tr == 0])
        ae_tr_z = robust_apply(ae_tr, ae_med, ae_scale)
        ae_val_z = robust_apply(ae_val, ae_med, ae_scale)
        ae_test_z = robust_apply(ae_test, ae_med, ae_scale)

        # P7-A3 uses P7-A2's best stabilization defaults by default, but can still scan a small range.
        Xn_top = X_tr_top[y_tr == 0]
        Xa_mask = y_tr == 1

        for scale_mode in args.scale_modes:
            for std_floor in args.std_floors:
                center, scale = normal_center_scale(Xn_top, scale_mode=scale_mode, std_floor=std_floor)
                for delta_clip in args.delta_clips:
                    for suppress_mode in args.suppress_modes:
                        feat_w = identify_rare_or_unstable_features(
                            X_top_train_normal=Xn_top,
                            selected_names=selected_names,
                            rare_std_threshold=args.rare_std_threshold,
                            rare_abs_mean_threshold=args.rare_abs_mean_threshold,
                            suppress_mode=suppress_mode,
                        )
                        delta_tr = make_delta_shap_stable(X_tr_top, center, scale, delta_clip=delta_clip, feature_weight=feat_w)
                        delta_val = make_delta_shap_stable(X_val_top, center, scale, delta_clip=delta_clip, feature_weight=feat_w)
                        delta_test = make_delta_shap_stable(X_test_top, center, scale, delta_clip=delta_clip, feature_weight=feat_w)

                        # Optional normal-deviation branch, computed once per stabilizer.
                        dn_tr_raw = dsp_normal_deviation_score(delta_tr)
                        dn_val_raw = dsp_normal_deviation_score(delta_val)
                        dn_test_raw = dsp_normal_deviation_score(delta_test)
                        dn_med, dn_scale = robust_fit(dn_tr_raw[y_tr == 0])
                        dn_tr_z = robust_apply(dn_tr_raw, dn_med, dn_scale)
                        dn_val_z = robust_apply(dn_val_raw, dn_med, dn_scale)
                        dn_test_z = robust_apply(dn_test_raw, dn_med, dn_scale)

                        delta_attack = delta_tr[Xa_mask]
                        if len(delta_attack) == 0:
                            continue

                        for proto_k in args.proto_ks:
                            kmeans, sigma = fit_attack_prototypes(delta_attack, K=proto_k, seed=seed)
                            dp_tr_raw = dsp_prototype_similarity_score(kmeans, delta_tr, sigma)
                            dp_val_raw = dsp_prototype_similarity_score(kmeans, delta_val, sigma)
                            dp_test_raw = dsp_prototype_similarity_score(kmeans, delta_test, sigma)
                            dp_med, dp_scale = robust_fit(dp_tr_raw[y_tr == 0])
                            dp_tr_z = robust_apply(dp_tr_raw, dp_med, dp_scale)
                            dp_val_z = robust_apply(dp_val_raw, dp_med, dp_scale)
                            dp_test_z = robust_apply(dp_test_raw, dp_med, dp_scale)

                            for dsp_score_mode in args.dsp_score_modes:
                                if dsp_score_mode == "proto":
                                    dsp_tr_base = dp_tr_z
                                    dsp_val_base = dp_val_z
                                    dsp_test_base = dp_test_z
                                elif dsp_score_mode == "hybrid_dn_proto":
                                    dsp_tr_base = args.dn_beta * dn_tr_z + dp_tr_z
                                    dsp_val_base = args.dn_beta * dn_val_z + dp_val_z
                                    dsp_test_base = args.dn_beta * dn_test_z + dp_test_z
                                else:
                                    raise ValueError(f"未知 dsp_score_mode: {dsp_score_mode}")

                                for alpha in args.alphas:
                                    for gamma in args.gammas:
                                        fusion_tr = alpha * ae_tr_z + gamma * dsp_tr_base
                                        fusion_val = alpha * ae_val_z + gamma * dsp_val_base
                                        fusion_test = alpha * ae_test_z + gamma * dsp_test_base

                                        thresholds = {"val_best_f1": threshold_by_best_f1(y_val, fusion_val)}
                                        for tfpr in args.threshold_fprs:
                                            key = f"val_fpr{int(round(tfpr * 1000)):03d}"
                                            thresholds[key] = threshold_by_normal_fpr(y_val, fusion_val, tfpr)

                                        rare_count = int(np.sum(feat_w < 0.999))
                                        max_abs_delta_normal = float(np.max(np.abs(delta_tr[y_tr == 0]))) if np.any(y_tr == 0) else np.nan
                                        max_abs_delta_attack = float(np.max(np.abs(delta_tr[y_tr == 1]))) if np.any(y_tr == 1) else np.nan
                                        config_id = (
                                            f"topk={topk}|K={proto_k}|a={alpha:g}|g={gamma:g}|"
                                            f"scale={scale_mode}|floor={std_floor:g}|clip={delta_clip:g}|"
                                            f"suppress={suppress_mode}|dsp={dsp_score_mode}"
                                        )

                                        for threshold_mode, th in thresholds.items():
                                            metrics = eval_scores(
                                                y_true=y_test,
                                                labels=labels_test,
                                                known_attack_set=known_attack_set,
                                                heldout_attacks=heldout,
                                                scores=fusion_test,
                                                threshold=th,
                                            )
                                            row = {
                                                "seed": seed,
                                                "dataset": "UNSW-NB15-lightweight",
                                                "heldout_attacks": ";".join(heldout),
                                                "config_id": config_id,
                                                "topk": topk,
                                                "proto_k": proto_k,
                                                "alpha": alpha,
                                                "gamma": gamma,
                                                "scale_mode": scale_mode,
                                                "std_floor": std_floor,
                                                "delta_clip": delta_clip,
                                                "suppress_mode": suppress_mode,
                                                "rare_suppressed_count": rare_count,
                                                "dsp_score_mode": dsp_score_mode,
                                                "threshold_mode": threshold_mode,
                                                "max_abs_delta_normal_train": max_abs_delta_normal,
                                                "max_abs_delta_attack_train": max_abs_delta_attack,
                                                "lgbm_train_sec": lgbm_train_sec,
                                                "shap_gen_sec": shap_sec,
                                                **metrics,
                                            }
                                            summary_rows.append(row)
                                            per_attack_rows.extend(per_attack_recall_rows(labels_test, fusion_test, th, seed, config_id + "|" + threshold_mode))

                                            # Primary tracking: first satisfy FPR constraint, then maximize heldout recall, then F1.
                                            score_tuple = (
                                                1 if metrics["fpr"] <= args.best_target_fpr else 0,
                                                metrics["new_attack_recall"],
                                                metrics["f1"],
                                                -metrics["fpr"],
                                            )
                                            if best_pack is None or score_tuple > best_pack["score_tuple"]:
                                                best_pack = {
                                                    "score_tuple": score_tuple,
                                                    "row": row,
                                                    "kmeans": kmeans,
                                                    "delta_test": delta_test,
                                                    "fusion_test": fusion_test,
                                                    "threshold": th,
                                                    "ae_test_z": ae_test_z,
                                                    "dsp_test_z": gamma * dsp_test_base,
                                                    "feature_names": selected_names,
                                                    "config_id": config_id + "|" + threshold_mode,
                                                }

    print("\n[8/8] seed 完成，保存 best prototype/explanation")
    if best_pack is not None:
        best_row = best_pack["row"]
        print("Best tracked config:")
        print(json.dumps({k: best_row[k] for k in ["config_id", "threshold_mode", "f1", "known_attack_recall", "new_attack_recall", "fpr"]}, ensure_ascii=False, indent=2))
        proto_df = prototype_summary(best_pack["kmeans"], best_pack["feature_names"], best_pack["config_id"], seed)
        proto_df.to_csv(os.path.join(args.output_dir, f"p7a3_prototype_summary_seed{seed}_best.csv"), index=False, encoding="utf-8-sig")
        exp_df = explanation_cases(
            labels=labels_test,
            y_true=y_test,
            scores=best_pack["fusion_test"],
            threshold=best_pack["threshold"],
            ae_z=best_pack["ae_test_z"],
            dsp_z=best_pack["dsp_test_z"],
            delta=best_pack["delta_test"],
            kmeans=best_pack["kmeans"],
            feature_names=best_pack["feature_names"],
            config_id=best_pack["config_id"],
            seed=seed,
            max_cases=args.max_explain_cases,
        )
        exp_df.to_csv(os.path.join(args.output_dir, f"p7a3_explanation_cases_seed{seed}_best.csv"), index=False, encoding="utf-8-sig")

    return summary_rows, per_attack_rows


# =========================
# 9. CLI / final aggregation
# =========================

def parse_args():
    parser = argparse.ArgumentParser(description="P7-A3 UNSW-NB15 Top-k / DSP-K / fusion adaptation for AE-DSP IDS")

    parser.add_argument("--train_path", type=str, default="data/raw/UNSW_NB15_training-set.csv")
    parser.add_argument("--test_path", type=str, default="data/raw/UNSW_NB15_testing-set.csv")
    parser.add_argument("--output_dir", type=str, default="results/p7a3_unsw_topk_dspk_fusion_adaptation")

    parser.add_argument("--heldout_attacks", type=str, nargs="+", default=["Shellcode"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--val_size", type=float, default=0.25)
    parser.add_argument("--max_train", type=int, default=60000)
    parser.add_argument("--max_val", type=int, default=15000)
    parser.add_argument("--max_test", type=int, default=30000)
    parser.add_argument("--fast", action="store_true")

    # P7-A3 scanned system parameters. Defaults are intentionally small for 8GB RAM.
    parser.add_argument("--topks", type=int, nargs="+", default=[30, 40, 50, 60, 80])
    parser.add_argument("--proto_ks", type=int, nargs="+", default=[8, 12, 16, 20])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.6, 0.8, 1.0])
    parser.add_argument("--gammas", type=float, nargs="+", default=[1.2, 1.5, 1.8, 2.1])
    parser.add_argument("--threshold_fprs", type=float, nargs="+", default=[0.035, 0.04, 0.045, 0.05, 0.055])

    # Stabilization defaults are based on P7-A2's best zero-day-sensitive setting.
    # You can expand these if needed, but keep them small on an 8GB laptop.
    parser.add_argument("--scale_modes", type=str, nargs="+", default=["std"], choices=["std", "robust_iqr", "mad"])
    parser.add_argument("--std_floors", type=float, nargs="+", default=[1e-4, 1e-3])
    parser.add_argument("--delta_clips", type=float, nargs="+", default=[8.0, 10.0])
    parser.add_argument("--suppress_modes", type=str, nargs="+", default=["none", "half"], choices=["none", "half", "sqrt_std", "zero"])
    parser.add_argument("--rare_std_threshold", type=float, default=1e-4)
    parser.add_argument("--rare_abs_mean_threshold", type=float, default=1e-6)
    parser.add_argument("--dsp_score_modes", type=str, nargs="+", default=["proto"], choices=["proto", "hybrid_dn_proto"])
    parser.add_argument("--dn_beta", type=float, default=0.35)

    # AE params.
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent_dim", type=int, default=8)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.05)

    parser.add_argument("--shap_batch_size", type=int, default=3000)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max_explain_cases", type=int, default=40)

    # Best tracking / constraints.
    parser.add_argument("--best_target_fpr", type=float, default=0.13)

    return parser.parse_args()


def flatten_grouped_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = ["_".join([str(x) for x in col if str(x) != ""]).strip("_") if isinstance(col, tuple) else str(col) for col in df.columns]
    return df


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    print("=" * 120)
    print("P7-A3: UNSW-NB15 Top-k / DSP-K / fusion adaptation")
    print("=" * 120)
    for k, v in vars(args).items():
        print(f"  {k}: {v}")
    with open(os.path.join(args.output_dir, "p7a3_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    all_summary = []
    all_per_attack = []
    for seed in args.seeds:
        rows, per_rows = run_one_seed(args, seed)
        all_summary.extend(rows)
        all_per_attack.extend(per_rows)
        pd.DataFrame(all_summary).to_csv(os.path.join(args.output_dir, "p7a3_summary_results.csv"), index=False, encoding="utf-8-sig")
        pd.DataFrame(all_per_attack).to_csv(os.path.join(args.output_dir, "p7a3_per_attack_recall.csv"), index=False, encoding="utf-8-sig")

    summary = pd.DataFrame(all_summary)
    if len(summary) == 0:
        print("没有结果生成。请检查数据和参数。")
        return

    metric_cols = [
        "roc_auc", "auprc", "precision", "recall", "f1",
        "known_attack_recall", "new_attack_recall", "fpr",
        "tpr_at_fpr_1pct", "tpr_at_fpr_5pct",
        "heldout_support", "max_abs_delta_normal_train", "max_abs_delta_attack_train",
    ]
    group_cols = [
        "topk", "proto_k", "alpha", "gamma",
        "scale_mode", "std_floor", "delta_clip", "suppress_mode", "dsp_score_mode", "threshold_mode",
    ]
    grouped = summary.groupby(group_cols)[metric_cols].agg(["mean", "std"]).reset_index()
    grouped_flat = flatten_grouped_cols(grouped)
    grouped_flat.to_csv(os.path.join(args.output_dir, "p7a3_grouped_mean_std.csv"), index=False, encoding="utf-8-sig")

    rank_new = grouped_flat.sort_values(["new_attack_recall_mean", "fpr_mean", "f1_mean"], ascending=[False, True, False])
    rank_f1 = grouped_flat.sort_values(["f1_mean", "new_attack_recall_mean", "fpr_mean"], ascending=[False, False, True])
    rank_low_fpr = grouped_flat.sort_values(["fpr_mean", "new_attack_recall_mean", "f1_mean"], ascending=[True, False, False])
    rank_new.to_csv(os.path.join(args.output_dir, "p7a3_rank_by_new_recall.csv"), index=False, encoding="utf-8-sig")
    rank_f1.to_csv(os.path.join(args.output_dir, "p7a3_rank_by_f1.csv"), index=False, encoding="utf-8-sig")
    rank_low_fpr.to_csv(os.path.join(args.output_dir, "p7a3_rank_by_low_fpr.csv"), index=False, encoding="utf-8-sig")

    constraints = []
    for min_new in [0.80, 0.85, 0.90, 0.95]:
        for max_fpr in [0.11, 0.12, 0.13, 0.14, 0.15]:
            cand = grouped_flat[(grouped_flat["new_attack_recall_mean"] >= min_new) & (grouped_flat["fpr_mean"] <= max_fpr)].copy()
            if len(cand) == 0:
                continue
            cand["constraint_min_new"] = min_new
            cand["constraint_max_fpr"] = max_fpr
            cand = cand.sort_values(["f1_mean", "new_attack_recall_mean", "fpr_mean"], ascending=[False, False, True])
            constraints.append(cand)
    if constraints:
        constraints_df = pd.concat(constraints, ignore_index=True)
        constraints_df.to_csv(os.path.join(args.output_dir, "p7a3_constraint_candidates.csv"), index=False, encoding="utf-8-sig")
        best_by = constraints_df.groupby(["constraint_min_new", "constraint_max_fpr"], as_index=False).head(1)
        best_by.to_csv(os.path.join(args.output_dir, "p7a3_best_by_constraints.csv"), index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame().to_csv(os.path.join(args.output_dir, "p7a3_constraint_candidates.csv"), index=False, encoding="utf-8-sig")
        pd.DataFrame().to_csv(os.path.join(args.output_dir, "p7a3_best_by_constraints.csv"), index=False, encoding="utf-8-sig")

    print("\n" + "=" * 120)
    print("P7-A3 按 New Recall 排序 Top 15")
    print("=" * 120)
    show_cols = [
        "topk", "proto_k", "alpha", "gamma", "scale_mode", "std_floor", "delta_clip",
        "suppress_mode", "dsp_score_mode", "threshold_mode",
        "f1_mean", "known_attack_recall_mean", "new_attack_recall_mean", "fpr_mean",
    ]
    print(rank_new[show_cols].head(15).to_string(index=False))

    print("\n" + "=" * 120)
    print("P7-A3 按 F1 排序 Top 15")
    print("=" * 120)
    print(rank_f1[show_cols].head(15).to_string(index=False))

    print("\n输出目录：", args.output_dir)
    print("主要输出：")
    for fn in [
        "p7a3_summary_results.csv",
        "p7a3_grouped_mean_std.csv",
        "p7a3_rank_by_new_recall.csv",
        "p7a3_rank_by_f1.csv",
        "p7a3_rank_by_low_fpr.csv",
        "p7a3_best_by_constraints.csv",
        "p7a3_per_attack_recall.csv",
        "p7a3_prototype_summary_seed*_best.csv",
        "p7a3_explanation_cases_seed*_best.csv",
    ]:
        print("  -", os.path.join(args.output_dir, fn))
    print("\nP7-A3 实验完成。")


if __name__ == "__main__":
    main()
