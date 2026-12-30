"""
run_p6_final_zeroday_sensitive_system.py

P6：最终系统确认与解释 Demo 更新

最终敲定配置：
    Global Top-50 SHAP + AE-DSPprotoK12 Zero-day-sensitive IDS

    Base model: LightGBM
    SHAP space: positive-class TreeSHAP, Global Top-50 by train mean(abs(SHAP))
    AE branch: AE_uniform reconstruction score
    DSP branch: DeltaSHAP attack prototype similarity, K=12
    Fusion: weighted fusion
        Fusion Score = alpha * AE_z + gamma * DSP_z
        alpha = 0.8
        gamma = 1.8
    Threshold:
        validation normal percentile with target FPR = 0.045
        threshold = percentile(normal_val_scores, 95.5)

实验目的：
    1) 固定最终方案，不再做大规模搜索；
    2) 多 seed 复现实验指标；
    3) 输出 per-attack recall；
    4) 输出 Global Top-50 特征及语义标签；
    5) 输出 DSP prototype 语义摘要；
    6) 输出样本级解释 demo：AE_z、DSP_z、Fusion、threshold、nearest prototype、Top DeltaSHAP features、semantic tags、自然语言解释。

烟雾测试：
    python -u run_p6_final_zeroday_sensitive_system.py --epochs 3 --seeds 42 --fast

正式实验：
    python -u run_p6_final_zeroday_sensitive_system.py --epochs 120 --seeds 42 43 44

输出目录：
    results/p6_final_zeroday_sensitive_system/

主要输出：
    p6_final_config.json
    p6_final_summary_results.csv
    p6_final_grouped_mean_std.csv
    p6_final_per_attack_recall.csv
    p6_final_selected_features_seed*.csv
    p6_final_prototype_summary_seed*.csv
    p6_final_explanation_cases_seed*.csv
    p6_final_score_distribution_seed*.csv
    p6_final_all_test_scores_seed*.csv    # 可选，由 --save_all_test_scores 控制
"""

import os
import json
import time
import random
import argparse
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
# 1. NSL-KDD 配置
# =========================

NSL_KDD_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
    "difficulty",
]

CAT_COLS = ["protocol_type", "service", "flag"]
LABEL_COL = "label"
DIFFICULTY_COL = "difficulty"


# =========================
# 2. 通用工具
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


def clean_label(x: Any) -> str:
    return str(x).strip().rstrip(".")


def read_nsl_kdd(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"找不到数据文件：{path}\n"
            f"请确认存在 data/raw/KDDTrain+.txt 和 data/raw/KDDTest+.txt"
        )
    df = pd.read_csv(path, header=None, names=NSL_KDD_COLUMNS)
    df[LABEL_COL] = df[LABEL_COL].map(clean_label)
    return df


def make_binary_y(labels: pd.Series) -> np.ndarray:
    return (labels.map(clean_label).values != "normal").astype(np.int64)


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c not in [LABEL_COL, DIFFICULTY_COL]]


def make_onehot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(feature_cols: List[str]) -> ColumnTransformer:
    num_cols = [c for c in feature_cols if c not in CAT_COLS]
    return ColumnTransformer(
        transformers=[
            ("cat", make_onehot_encoder(), CAT_COLS),
            ("num", StandardScaler(), num_cols),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def to_float32(x: Any) -> np.ndarray:
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x, dtype=np.float32)


def get_transformed_feature_names(preprocessor: ColumnTransformer, fallback_dim: int) -> List[str]:
    try:
        names = preprocessor.get_feature_names_out()
        return [str(n).replace("cat__", "").replace("num__", "") for n in names]
    except Exception:
        return [f"f{i}" for i in range(fallback_dim)]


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


def semantic_tag_for_feature(name: str) -> str:
    n = str(name).lower()
    if "service_" in n or n == "service":
        return "服务访问模式异常"
    if "protocol_type" in n or n.startswith("protocol"):
        return "协议模式异常"
    if "flag" in n or "serror" in n or "rerror" in n:
        return "连接状态错误异常"
    if (
        "count" in n or "srv_count" in n or "same_srv_rate" in n or
        "diff_srv_rate" in n or "same_src_port" in n or "srv_diff_host" in n
    ):
        return "连接频率/服务集中异常"
    if "src_bytes" in n or "dst_bytes" in n or "duration" in n:
        return "流量体积/持续时间异常"
    if (
        "logged_in" in n or "root" in n or "login" in n or
        "shell" in n or "access" in n or "compromised" in n or "su_attempted" in n
    ):
        return "认证/权限行为异常"
    return "其他贡献偏差"


def summarize_tags(tags: List[str], max_tags: int = 3) -> str:
    counts: Dict[str, int] = {}
    for t in tags:
        counts[t] = counts.get(t, 0) + 1
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return "；".join([f"{k}({v})" for k, v in ordered[:max_tags]])


def build_natural_explanation(pred_label: str, ae_z: float, dsp_z: float, fusion: float, threshold: float, proto_id: int, top_features: List[str], top_tags: List[str]) -> str:
    tag_summary = summarize_tags(top_tags, max_tags=3)
    feat_text = "、".join(top_features[:5])
    if pred_label == "attack":
        return (
            f"该流量的 Fusion Score={fusion:.4f} 高于阈值 {threshold:.4f}，判定为攻击。"
            f"其中 AE_z={ae_z:.4f} 表示其偏离正常 SHAP 流形，DSP_z={dsp_z:.4f} 表示其接近已学习的攻击偏差语义原型 #{proto_id}。"
            f"主要贡献偏差特征包括 {feat_text}，对应语义为：{tag_summary}。"
        )
    return (
        f"该流量的 Fusion Score={fusion:.4f} 低于阈值 {threshold:.4f}，判定为正常。"
        f"虽然存在局部贡献偏差特征 {feat_text}，但整体 AE/DSP 融合异常强度不足，未达到攻击阈值。"
    )


# =========================
# 3. LightGBM + SHAP
# =========================

def train_lightgbm(X: np.ndarray, y: np.ndarray, seed: int) -> LGBMClassifier:
    model = LGBMClassifier(
        objective="binary",
        n_estimators=350,
        learning_rate=0.05,
        num_leaves=64,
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
    for start in range(0, X.shape[0], batch_size):
        end = min(start + batch_size, X.shape[0])
        sv = explainer.shap_values(X[start:end])
        parts.append(extract_positive_class_shap(sv))
    return np.vstack(parts).astype(np.float32)


def select_global_topk(shap_train: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    importance = np.mean(np.abs(shap_train), axis=0)
    k = min(k, shap_train.shape[1])
    idx = np.argsort(importance)[::-1][:k]
    return idx, importance


# =========================
# 4. AutoEncoder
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
        parts.append(((recon - xb) ** 2).detach().cpu().numpy())
    return np.vstack(parts).astype(np.float64)


def uniform_reconstruction_score(res2: np.ndarray) -> np.ndarray:
    return np.mean(res2, axis=1).astype(np.float64)


# =========================
# 5. DSP
# =========================

def make_delta_shap(X_topk: np.ndarray, mu_normal: np.ndarray, std_normal: np.ndarray) -> np.ndarray:
    return ((X_topk - mu_normal) / (std_normal + 1e-8)).astype(np.float32)


def nearest_prototype_distance_and_id(kmeans: KMeans, delta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    centers = kmeans.cluster_centers_.astype(np.float32)
    d2 = np.sum((delta[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    ids = np.argmin(d2, axis=1)
    dist = np.sqrt(np.min(d2, axis=1)).astype(np.float64)
    return dist, ids.astype(int)


def nearest_prototype_distance(kmeans: KMeans, delta: np.ndarray) -> np.ndarray:
    dist, _ = nearest_prototype_distance_and_id(kmeans, delta)
    return dist


def fit_attack_prototypes(delta_attack: np.ndarray, K: int, seed: int) -> Tuple[KMeans, float]:
    effective_K = int(min(K, max(1, len(delta_attack))))
    km = KMeans(n_clusters=effective_K, random_state=seed, n_init=10)
    km.fit(delta_attack)
    train_dist = nearest_prototype_distance(km, delta_attack)
    sigma = float(np.median(train_dist))
    if sigma < 1e-8:
        sigma = float(np.mean(train_dist) + 1e-8)
    return km, sigma


def dsp_prototype_similarity_score(kmeans: KMeans, delta: np.ndarray, sigma: float) -> np.ndarray:
    dist = nearest_prototype_distance(kmeans, delta)
    return np.exp(-dist / (sigma + 1e-8)).astype(np.float64)


# =========================
# 6. 评价函数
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


def eval_scores(y_true: np.ndarray, labels: np.ndarray, known_attack_set: set, scores: np.ndarray, threshold: float) -> Dict[str, Any]:
    pred = (scores >= threshold).astype(np.int64)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    attack_mask = y_true == 1
    known_mask = np.array([(lab in known_attack_set) for lab in labels]) & attack_mask
    new_mask = np.array([(lab not in known_attack_set and lab != "normal") for lab in labels]) & attack_mask
    return {
        "roc_auc": safe_auc(y_true, scores),
        "auprc": safe_auprc(y_true, scores),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "known_attack_recall": float(np.mean(pred[known_mask] == 1)) if np.any(known_mask) else np.nan,
        "new_attack_recall": float(np.mean(pred[new_mask] == 1)) if np.any(new_mask) else np.nan,
        "tpr_at_fpr_1pct": tpr_at_fpr(y_true, scores, 0.01),
        "tpr_at_fpr_5pct": tpr_at_fpr(y_true, scores, 0.05),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "fpr": float(fp / max(fp + tn, 1)),
    }


def per_attack_recall_rows(labels: np.ndarray, scores: np.ndarray, threshold: float, seed: int) -> List[Dict[str, Any]]:
    pred = (scores >= threshold).astype(np.int64)
    rows = []
    for lab in sorted(set(labels)):
        if lab == "normal":
            continue
        mask = labels == lab
        support = int(np.sum(mask))
        if support == 0:
            continue
        rows.append({
            "seed": seed,
            "attack_type": lab,
            "support": support,
            "recall": float(np.mean(pred[mask] == 1)),
            "mean_fusion_score": float(np.mean(scores[mask])),
        })
    return rows


def score_distribution_rows(y: np.ndarray, labels: np.ndarray, ae_z: np.ndarray, dsp_z: np.ndarray, fusion: np.ndarray, seed: int) -> List[Dict[str, Any]]:
    groups = {
        "normal": y == 0,
        "attack_all": y == 1,
        "known_attack": np.array([(lab != "normal") for lab in labels]) & (y == 1),
    }
    rows = []
    for name, mask in groups.items():
        if not np.any(mask):
            continue
        for score_name, arr in [("ae_z", ae_z), ("dsp_z", dsp_z), ("fusion", fusion)]:
            vals = np.asarray(arr[mask], dtype=np.float64)
            rows.append({
                "seed": seed,
                "group": name,
                "score": score_name,
                "n": int(len(vals)),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "p50": float(np.percentile(vals, 50)),
                "p75": float(np.percentile(vals, 75)),
                "p90": float(np.percentile(vals, 90)),
                "p95": float(np.percentile(vals, 95)),
                "p99": float(np.percentile(vals, 99)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            })
    return rows


# =========================
# 7. 解释输出
# =========================

def prototype_summary_rows(kmeans: KMeans, feature_names: List[str], seed: int, top_n: int = 8) -> List[Dict[str, Any]]:
    centers = kmeans.cluster_centers_
    rows = []
    for pid, center in enumerate(centers):
        idx = np.argsort(np.abs(center))[::-1][:top_n]
        names = [feature_names[i] for i in idx]
        vals = [float(center[i]) for i in idx]
        tags = [semantic_tag_for_feature(n) for n in names]
        rows.append({
            "seed": seed,
            "prototype_id": int(pid),
            "top_features": ";".join(names),
            "top_delta_values": ";".join([f"{v:.6f}" for v in vals]),
            "semantic_tags": ";".join(tags),
            "semantic_summary": summarize_tags(tags, max_tags=4),
        })
    return rows


def pick_explanation_indices(y_test: np.ndarray, labels_test: np.ndarray, fusion: np.ndarray, threshold: float, max_cases: int) -> List[int]:
    pred = fusion >= threshold
    chosen: List[int] = []

    # 1) 高置信攻击样本
    attack_idx = np.where(y_test == 1)[0]
    if len(attack_idx) > 0:
        top_attack = attack_idx[np.argsort(fusion[attack_idx])[::-1][: max(2, max_cases // 4)]]
        chosen.extend([int(i) for i in top_attack])

    # 2) 高置信正常样本
    normal_idx = np.where(y_test == 0)[0]
    if len(normal_idx) > 0:
        low_normal = normal_idx[np.argsort(fusion[normal_idx])[: max(2, max_cases // 4)]]
        chosen.extend([int(i) for i in low_normal])

    # 3) 边界附近样本
    near = np.argsort(np.abs(fusion - threshold))[: max(2, max_cases // 4)]
    chosen.extend([int(i) for i in near])

    # 4) 尽量覆盖典型攻击名
    preferred = ["neptune", "smurf", "satan", "ipsweep", "portsweep", "nmap", "apache2", "mailbomb", "snmpgetattack", "processtable"]
    for lab in preferred:
        idx = np.where(labels_test == lab)[0]
        if len(idx) > 0:
            # 选该类中分数最高的一个
            chosen.append(int(idx[np.argmax(fusion[idx])]))

    # 去重并限制数量
    seen = set()
    uniq = []
    for i in chosen:
        if i not in seen:
            seen.add(i)
            uniq.append(i)
        if len(uniq) >= max_cases:
            break
    return uniq


def make_explanation_rows(
    seed: int,
    indices: List[int],
    labels_test: np.ndarray,
    y_test: np.ndarray,
    ae_z: np.ndarray,
    dsp_z: np.ndarray,
    fusion: np.ndarray,
    threshold: float,
    delta_test: np.ndarray,
    kmeans: KMeans,
    feature_names: List[str],
    top_explain: int,
) -> List[Dict[str, Any]]:
    _, proto_ids = nearest_prototype_distance_and_id(kmeans, delta_test)
    rows = []
    for i in indices:
        pred_label = "attack" if fusion[i] >= threshold else "normal"
        true_label = labels_test[i]
        top_idx = np.argsort(np.abs(delta_test[i]))[::-1][:top_explain]
        top_features = [feature_names[j] for j in top_idx]
        top_delta = [float(delta_test[i, j]) for j in top_idx]
        top_tags = [semantic_tag_for_feature(n) for n in top_features]
        explanation = build_natural_explanation(
            pred_label=pred_label,
            ae_z=float(ae_z[i]),
            dsp_z=float(dsp_z[i]),
            fusion=float(fusion[i]),
            threshold=float(threshold),
            proto_id=int(proto_ids[i]),
            top_features=top_features,
            top_tags=top_tags,
        )
        rows.append({
            "seed": seed,
            "test_index": int(i),
            "true_label": true_label,
            "true_binary": int(y_test[i]),
            "pred_label": pred_label,
            "is_correct": bool((pred_label == "attack") == (y_test[i] == 1)),
            "ae_z": float(ae_z[i]),
            "dsp_z": float(dsp_z[i]),
            "fusion_score": float(fusion[i]),
            "threshold": float(threshold),
            "nearest_prototype": int(proto_ids[i]),
            "top_delta_features": ";".join(top_features),
            "top_delta_values": ";".join([f"{v:.6f}" for v in top_delta]),
            "semantic_tags": ";".join(top_tags),
            "semantic_summary": summarize_tags(top_tags, max_tags=4),
            "natural_language_explanation": explanation,
        })
    return rows


# =========================
# 8. 单 seed 最终确认实验
# =========================

def run_one_seed(args, seed: int):
    print("\n" + "=" * 120)
    print(f"P6 最终系统确认开始 seed={seed}")
    print("=" * 120)
    set_seed(seed)
    ensure_dir(args.output_dir)

    train_df = read_nsl_kdd(args.train_path)
    test_df = read_nsl_kdd(args.test_path)
    feature_cols = get_feature_columns(train_df)
    y_all = make_binary_y(train_df[LABEL_COL])
    labels_all = train_df[LABEL_COL].values
    known_attack_set = set([lab for lab in labels_all if lab != "normal"])

    y_test = make_binary_y(test_df[LABEL_COL])
    labels_test = test_df[LABEL_COL].values

    idx_all = np.arange(len(train_df))
    idx_tr, idx_val = train_test_split(
        idx_all,
        test_size=args.val_size,
        random_state=seed,
        stratify=y_all,
    )
    tr_df = train_df.iloc[idx_tr].reset_index(drop=True)
    val_df = train_df.iloc[idx_val].reset_index(drop=True)
    y_tr = make_binary_y(tr_df[LABEL_COL])
    y_val = make_binary_y(val_df[LABEL_COL])
    labels_val = val_df[LABEL_COL].values

    print(f"数据规模：train_det={len(tr_df)}, val={len(val_df)}, test={len(test_df)}")
    print(f"训练集攻击比例：{y_tr.mean():.4f} | 验证集攻击比例：{y_val.mean():.4f} | 测试集攻击比例：{y_test.mean():.4f}")

    print("\n[1/7] 预处理")
    preprocessor = build_preprocessor(feature_cols)
    X_tr_raw = to_float32(preprocessor.fit_transform(tr_df[feature_cols]))
    X_val_raw = to_float32(preprocessor.transform(val_df[feature_cols]))
    X_test_raw = to_float32(preprocessor.transform(test_df[feature_cols]))
    all_feature_names = get_transformed_feature_names(preprocessor, X_tr_raw.shape[1])
    print(f"预处理后维度：{X_tr_raw.shape[1]}")

    if args.fast:
        print("FAST 模式：小样本跑通流程。正式实验不要加 --fast。")
        rng = np.random.default_rng(seed)

        def sub_sample(X, y, labels, max_n):
            if len(y) <= max_n:
                return X, y, labels
            idx = rng.choice(np.arange(len(y)), size=max_n, replace=False)
            return X[idx], y[idx], labels[idx]

        X_tr_raw, y_tr, _ = sub_sample(X_tr_raw, y_tr, tr_df[LABEL_COL].values, args.fast_train_n)
        X_val_raw, y_val, labels_val = sub_sample(X_val_raw, y_val, labels_val, args.fast_val_n)
        X_test_raw, y_test, labels_test = sub_sample(X_test_raw, y_test, labels_test, args.fast_test_n)

    print("\n[2/7] 训练 LightGBM")
    t0 = time.perf_counter()
    lgbm = train_lightgbm(X_tr_raw, y_tr, seed)
    lgbm_train_sec = time.perf_counter() - t0
    print(f"LightGBM 训练完成：{lgbm_train_sec:.2f}s")

    print("\n[3/7] 计算 full SHAP")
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

    print("\n[4/7] 固定 Global Top-50 SHAP")
    top_idx, full_importance = select_global_topk(shap_tr, args.topk)
    selected_names = [all_feature_names[i] if i < len(all_feature_names) else f"f{i}" for i in top_idx]
    feature_info = pd.DataFrame({
        "rank": np.arange(1, len(top_idx) + 1),
        "feature_index": top_idx,
        "feature_name": selected_names,
        "global_mean_abs_shap": full_importance[top_idx],
        "semantic_tag": [semantic_tag_for_feature(n) for n in selected_names],
    })
    feature_info.to_csv(
        os.path.join(args.output_dir, f"p6_final_selected_features_seed{seed}_top{args.topk}.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    print("Top 特征前 10 个：")
    print(feature_info.head(10).to_string(index=False))

    X_tr_top = shap_tr[:, top_idx]
    X_val_top = shap_val[:, top_idx]
    X_test_top = shap_test[:, top_idx]

    print("\n[5/7] 训练 AE_uniform 分支")
    ae_scaler = StandardScaler()
    ae_scaler.fit(X_tr_top[y_tr == 0])
    X_tr_ae = ae_scaler.transform(X_tr_top).astype(np.float32)
    X_val_ae = ae_scaler.transform(X_val_top).astype(np.float32)
    X_test_ae = ae_scaler.transform(X_test_top).astype(np.float32)

    t0 = time.perf_counter()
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
    ae_train_sec = time.perf_counter() - t0
    with open(os.path.join(args.output_dir, f"p6_final_ae_history_seed{seed}_top{args.topk}.json"), "w", encoding="utf-8") as f:
        json.dump(ae_meta["history"], f, ensure_ascii=False, indent=2)

    ae_tr = uniform_reconstruction_score(ae_squared_residuals(ae_model, X_tr_ae, device=device))
    ae_val = uniform_reconstruction_score(ae_squared_residuals(ae_model, X_val_ae, device=device))
    ae_test = uniform_reconstruction_score(ae_squared_residuals(ae_model, X_test_ae, device=device))
    ae_med, ae_scale = robust_fit(ae_tr[y_tr == 0])
    ae_tr_z = robust_apply(ae_tr, ae_med, ae_scale)
    ae_val_z = robust_apply(ae_val, ae_med, ae_scale)
    ae_test_z = robust_apply(ae_test, ae_med, ae_scale)

    print("\n[6/7] 构造 DSPprotoK12 分支")
    mu_n = X_tr_top[y_tr == 0].mean(axis=0)
    std_n = X_tr_top[y_tr == 0].std(axis=0)
    delta_tr = make_delta_shap(X_tr_top, mu_n, std_n)
    delta_val = make_delta_shap(X_val_top, mu_n, std_n)
    delta_test = make_delta_shap(X_test_top, mu_n, std_n)

    kmeans, sigma = fit_attack_prototypes(delta_tr[y_tr == 1], K=args.proto_k, seed=seed)
    dp_train_raw = dsp_prototype_similarity_score(kmeans, delta_tr, sigma)
    dp_val_raw = dsp_prototype_similarity_score(kmeans, delta_val, sigma)
    dp_test_raw = dsp_prototype_similarity_score(kmeans, delta_test, sigma)
    dp_med, dp_scale = robust_fit(dp_train_raw[y_tr == 0])
    dsp_train_z = robust_apply(dp_train_raw, dp_med, dp_scale)
    dsp_val_z = robust_apply(dp_val_raw, dp_med, dp_scale)
    dsp_test_z = robust_apply(dp_test_raw, dp_med, dp_scale)

    proto_rows = prototype_summary_rows(kmeans, selected_names, seed=seed, top_n=args.prototype_top_features)
    pd.DataFrame(proto_rows).to_csv(
        os.path.join(args.output_dir, f"p6_final_prototype_summary_seed{seed}.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    print("\n[7/7] 最终 weighted fusion + val_fpr045 阈值评估")
    fusion_tr = args.alpha * ae_tr_z + args.gamma * dsp_train_z
    fusion_val = args.alpha * ae_val_z + args.gamma * dsp_val_z
    fusion_test = args.alpha * ae_test_z + args.gamma * dsp_test_z

    threshold = threshold_by_normal_fpr(y_val, fusion_val, args.threshold_fpr)
    metrics = eval_scores(y_test, labels_test, known_attack_set, fusion_test, threshold)
    val_metrics = eval_scores(y_val, labels_val, known_attack_set, fusion_val, threshold)

    summary_row = {
        "seed": seed,
        "system_name": "GlobalTop50_AE_DSPprotoK12_ZeroDaySensitive_ControlledFPR",
        "topk": args.topk,
        "proto_k": args.proto_k,
        "alpha": args.alpha,
        "gamma": args.gamma,
        "fusion_mode": "weighted",
        "threshold_mode": "val_fpr045",
        "threshold_fpr_target": args.threshold_fpr,
        "threshold": threshold,
        "lgbm_train_sec": lgbm_train_sec,
        "shap_gen_sec": shap_sec,
        "ae_train_sec": ae_train_sec,
        "ae_median_normal": ae_med,
        "ae_iqr_normal": ae_scale,
        "dsp_median_normal": dp_med,
        "dsp_iqr_normal": dp_scale,
        "dsp_sigma": sigma,
        "val_f1": val_metrics["f1"],
        "val_precision": val_metrics["precision"],
        "val_recall": val_metrics["recall"],
        "val_fpr": val_metrics["fpr"],
        **metrics,
    }

    print("\nseed 最终结果：")
    for k in ["f1", "known_attack_recall", "new_attack_recall", "precision", "recall", "fpr", "roc_auc", "auprc", "threshold"]:
        print(f"  {k}: {summary_row[k]:.6f}")

    per_attack_rows_out = per_attack_recall_rows(labels_test, fusion_test, threshold, seed=seed)
    score_dist_rows = score_distribution_rows(y_test, labels_test, ae_test_z, dsp_test_z, fusion_test, seed=seed)

    explanation_indices = pick_explanation_indices(y_test, labels_test, fusion_test, threshold, max_cases=args.max_explain_cases)
    explanation_rows = make_explanation_rows(
        seed=seed,
        indices=explanation_indices,
        labels_test=labels_test,
        y_test=y_test,
        ae_z=ae_test_z,
        dsp_z=dsp_test_z,
        fusion=fusion_test,
        threshold=threshold,
        delta_test=delta_test,
        kmeans=kmeans,
        feature_names=selected_names,
        top_explain=args.top_explain_features,
    )
    pd.DataFrame(explanation_rows).to_csv(
        os.path.join(args.output_dir, f"p6_final_explanation_cases_seed{seed}.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    if args.save_all_test_scores:
        _, proto_ids = nearest_prototype_distance_and_id(kmeans, delta_test)
        all_scores = pd.DataFrame({
            "seed": seed,
            "test_index": np.arange(len(y_test)),
            "true_label": labels_test,
            "true_binary": y_test,
            "ae_z": ae_test_z,
            "dsp_z": dsp_test_z,
            "fusion_score": fusion_test,
            "threshold": threshold,
            "pred_binary": (fusion_test >= threshold).astype(int),
            "nearest_prototype": proto_ids,
        })
        all_scores.to_csv(
            os.path.join(args.output_dir, f"p6_final_all_test_scores_seed{seed}.csv"),
            index=False,
            encoding="utf-8-sig",
        )

    if args.save_model_bundle:
        try:
            import joblib
            bundle_dir = os.path.join(args.output_dir, f"model_bundle_seed{seed}")
            ensure_dir(bundle_dir)
            joblib.dump(preprocessor, os.path.join(bundle_dir, "preprocessor.joblib"))
            joblib.dump(lgbm, os.path.join(bundle_dir, "lightgbm.joblib"))
            joblib.dump(ae_scaler, os.path.join(bundle_dir, "ae_scaler.joblib"))
            joblib.dump(kmeans, os.path.join(bundle_dir, "dsp_kmeans.joblib"))
            torch.save(ae_model.state_dict(), os.path.join(bundle_dir, "ae_state_dict.pt"))
            np.savez(
                os.path.join(bundle_dir, "final_arrays_and_scalers.npz"),
                top_idx=top_idx,
                mu_normal=mu_n,
                std_normal=std_n,
                ae_med=np.array([ae_med]),
                ae_scale=np.array([ae_scale]),
                dsp_med=np.array([dp_med]),
                dsp_scale=np.array([dp_scale]),
                dsp_sigma=np.array([sigma]),
                threshold=np.array([threshold]),
                alpha=np.array([args.alpha]),
                gamma=np.array([args.gamma]),
            )
            with open(os.path.join(bundle_dir, "selected_feature_names.json"), "w", encoding="utf-8") as f:
                json.dump(selected_names, f, ensure_ascii=False, indent=2)
            print(f"模型包已保存：{bundle_dir}")
        except Exception as e:
            print(f"[WARN] 保存模型包失败：{e}")

    return summary_row, per_attack_rows_out, score_dist_rows


# =========================
# 9. 主函数
# =========================

def parse_args():
    parser = argparse.ArgumentParser(description="P6 Final Zero-day-sensitive AE-DSP IDS Confirmation and Explanation Demo")

    parser.add_argument("--train_path", type=str, default="data/raw/KDDTrain+.txt")
    parser.add_argument("--test_path", type=str, default="data/raw/KDDTest+.txt")
    parser.add_argument("--output_dir", type=str, default="results/p6_final_zeroday_sensitive_system")

    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--val_size", type=float, default=0.25)

    # Final fixed configuration
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--proto_k", type=int, default=12)
    parser.add_argument("--alpha", type=float, default=0.8)
    parser.add_argument("--gamma", type=float, default=1.8)
    parser.add_argument("--threshold_fpr", type=float, default=0.045)

    # AE params
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent_dim", type=int, default=8)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.05)

    parser.add_argument("--shap_batch_size", type=int, default=20000)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--fast", action="store_true", help="小样本快速检查流程。正式实验不要使用。")
    parser.add_argument("--fast_train_n", type=int, default=12000)
    parser.add_argument("--fast_val_n", type=int, default=5000)
    parser.add_argument("--fast_test_n", type=int, default=5000)

    # Explanation output
    parser.add_argument("--max_explain_cases", type=int, default=30)
    parser.add_argument("--top_explain_features", type=int, default=8)
    parser.add_argument("--prototype_top_features", type=int, default=8)
    parser.add_argument("--save_all_test_scores", action="store_true", help="保存每条测试样本的 AE/DSP/Fusion 分数。")
    parser.add_argument("--save_model_bundle", action="store_true", help="保存模型和必要推理对象。文件较多，只在最终需要部署/复现时使用。")

    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)

    final_config = {
        "experiment": "P6 final zero-day-sensitive controlled-FPR system confirmation",
        "system_name": "Global Top-50 SHAP + AE-DSPprotoK12 Zero-day-sensitive IDS",
        "topk": args.topk,
        "ae_branch": "AE_uniform reconstruction score",
        "dsp_branch": "DeltaSHAP attack prototype similarity",
        "proto_k": args.proto_k,
        "fusion_mode": "weighted",
        "fusion_formula": "Fusion Score = alpha * AE_z + gamma * DSP_z",
        "alpha": args.alpha,
        "gamma": args.gamma,
        "threshold_mode": "val_fpr045",
        "threshold_fpr_target": args.threshold_fpr,
        "seeds": args.seeds,
        "ae_params": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "latent_dim": args.latent_dim,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
        },
    }
    with open(os.path.join(args.output_dir, "p6_final_config.json"), "w", encoding="utf-8") as f:
        json.dump(final_config, f, ensure_ascii=False, indent=2)

    print("=" * 120)
    print("P6: Final Zero-day-sensitive AE-DSP IDS Confirmation")
    print("=" * 120)
    print("最终固定配置：")
    for k, v in final_config.items():
        if k != "ae_params":
            print(f"  {k}: {v}")
    print(f"  ae_params: {final_config['ae_params']}")

    all_summary = []
    all_per_attack = []
    all_score_dist = []

    for seed in args.seeds:
        summary_row, attack_rows, score_dist_rows = run_one_seed(args, seed)
        all_summary.append(summary_row)
        all_per_attack.extend(attack_rows)
        all_score_dist.extend(score_dist_rows)

        pd.DataFrame(all_summary).to_csv(
            os.path.join(args.output_dir, "p6_final_summary_results.csv"),
            index=False,
            encoding="utf-8-sig",
        )
        pd.DataFrame(all_per_attack).to_csv(
            os.path.join(args.output_dir, "p6_final_per_attack_recall.csv"),
            index=False,
            encoding="utf-8-sig",
        )
        pd.DataFrame(all_score_dist).to_csv(
            os.path.join(args.output_dir, "p6_final_score_distribution.csv"),
            index=False,
            encoding="utf-8-sig",
        )

    summary_df = pd.DataFrame(all_summary)
    metric_cols = [
        "roc_auc", "auprc", "precision", "recall", "f1",
        "known_attack_recall", "new_attack_recall",
        "tpr_at_fpr_1pct", "tpr_at_fpr_5pct", "fpr",
        "val_f1", "val_precision", "val_recall", "val_fpr",
        "lgbm_train_sec", "shap_gen_sec", "ae_train_sec",
    ]
    grouped = summary_df[metric_cols].agg(["mean", "std"]).T.reset_index().rename(columns={"index": "metric"})
    grouped_path = os.path.join(args.output_dir, "p6_final_grouped_mean_std.csv")
    grouped.to_csv(grouped_path, index=False, encoding="utf-8-sig")

    # per-attack mean/std summary
    per_attack_df = pd.DataFrame(all_per_attack)
    if not per_attack_df.empty:
        per_attack_summary = per_attack_df.groupby("attack_type").agg(
            support_mean=("support", "mean"),
            recall_mean=("recall", "mean"),
            recall_std=("recall", "std"),
            mean_score_mean=("mean_fusion_score", "mean"),
        ).reset_index().sort_values(["recall_mean", "support_mean"], ascending=[True, False])
        per_attack_summary.to_csv(
            os.path.join(args.output_dir, "p6_final_per_attack_recall_mean_std.csv"),
            index=False,
            encoding="utf-8-sig",
        )

    print("\n" + "=" * 120)
    print("P6 最终汇总 mean/std")
    print("=" * 120)
    show = grouped[grouped["metric"].isin(["f1", "known_attack_recall", "new_attack_recall", "precision", "recall", "fpr", "roc_auc", "auprc"])]
    print(show.to_string(index=False))

    print("\n输出文件：")
    print(f"  1) 最终配置：{os.path.join(args.output_dir, 'p6_final_config.json')}")
    print(f"  2) 最终指标明细：{os.path.join(args.output_dir, 'p6_final_summary_results.csv')}")
    print(f"  3) 最终指标 mean/std：{grouped_path}")
    print(f"  4) per-attack recall：{os.path.join(args.output_dir, 'p6_final_per_attack_recall.csv')}")
    print(f"  5) per-attack mean/std：{os.path.join(args.output_dir, 'p6_final_per_attack_recall_mean_std.csv')}")
    print(f"  6) score distribution：{os.path.join(args.output_dir, 'p6_final_score_distribution.csv')}")
    print(f"  7) 每个 seed 的解释 demo：p6_final_explanation_cases_seed*.csv")
    print(f"  8) 每个 seed 的 prototype 摘要：p6_final_prototype_summary_seed*.csv")
    print(f"  9) 每个 seed 的 selected features：p6_final_selected_features_seed*_top{args.topk}.csv")
    print("\nP6 最终系统确认完成。")


if __name__ == "__main__":
    main()
