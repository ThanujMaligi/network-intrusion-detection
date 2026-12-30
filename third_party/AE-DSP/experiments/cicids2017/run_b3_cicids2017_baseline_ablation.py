#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_b3_cicids2017_baseline_ablation.py

B3: CICIDS2017 simplified baseline + ablation

Purpose
-------
Run a compact but fair baseline/ablation study on CICIDS2017 MachineLearningCSV flow files.

This script reuses the implementation in:
    run_p8a_cicids2017_heldout_validation.py

Methods:
    1) Raw + AE
    2) SHAP Top-k + AE-only
    3) SHAP Top-k + DSP-only
    4) SHAP Top-k + AE-DSP

Default held-out attacks:
    DDoS, PortScan, DoS_Hulk, Bot, FTP_Patator, DoS_slowloris

Why these classes:
    - DDoS / FTP_Patator / DoS_slowloris: representative successful categories
    - PortScan: initially failed in P8-A but was improved by P8-B-style search
    - DoS_Hulk / Bot: known hard boundary cases

Recommended smoke test:
    python -u run_b3_cicids2017_baseline_ablation.py \
      --raw_dir /root/CICIDS2017_EXP/data/raw \
      --output_dir /root/CICIDS2017_EXP/results/b3_cicids2017_baseline_ablation_smoke \
      --heldout_attacks DDoS \
      --fast --epochs 3 \
      --max_train 20000 --max_val 5000 --max_test 10000 \
      --shap_batch_size 2000 \
      --topks 60 --proto_ks 8 \
      --threshold_fprs 0.08

Recommended formal sampled run:
    python -u run_b3_cicids2017_baseline_ablation.py \
      --raw_dir /root/CICIDS2017_EXP/data/raw \
      --output_dir /root/CICIDS2017_EXP/results/b3_cicids2017_baseline_ablation \
      --epochs 60 --seeds 42 \
      --max_train 120000 --max_val 40000 --max_test 80000 \
      --shap_batch_size 5000

Outputs:
    b3_config.json
    b3_cleaned_global_label_counts.csv
    b3_feature_columns.csv
    b3_all_summary_results.csv
    b3_grouped_mean_std.csv
    b3_heldout_overview.csv
    b3_rank_by_new_recall.csv
    b3_rank_by_f1.csv
    b3_per_attack_recall.csv
    b3_selected_features_seed*_heldout*_top*.csv
"""

import os
import json
import time
import argparse
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    import run_p8a_cicids2017_heldout_validation as p8a
except Exception as e:
    raise ImportError(
        "Cannot import run_p8a_cicids2017_heldout_validation.py.\n"
        "Please put this B3 script in the same directory as the P8-A script, "
        "for example /root/CICIDS2017_EXP/."
    ) from e


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def safe_name(x: str) -> str:
    import re
    s = str(x).strip()
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", s)
    return s or "unknown"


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


def reconstruction_score(res2: np.ndarray) -> np.ndarray:
    return np.mean(res2, axis=1).astype(np.float64)


def fit_raw_ae_scores(
    X_tr_raw: np.ndarray,
    X_val_raw: np.ndarray,
    X_test_raw: np.ndarray,
    y_tr: np.ndarray,
    seed: int,
    args,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Raw + AE baseline:
      raw standardized CICIDS numeric features -> AE trained on train Benign only
      reconstruction error -> robust z-score fitted on train Benign
    """
    raw_ae_scaler = StandardScaler()
    raw_ae_scaler.fit(X_tr_raw[y_tr == 0])
    X_tr_ae = raw_ae_scaler.transform(X_tr_raw).astype(np.float32)
    X_val_ae = raw_ae_scaler.transform(X_val_raw).astype(np.float32)
    X_test_ae = raw_ae_scaler.transform(X_test_raw).astype(np.float32)

    ae_model, ae_meta = p8a.train_ae(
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

    tr_res2 = p8a.ae_squared_residuals(ae_model, X_tr_ae, device=device)
    val_res2 = p8a.ae_squared_residuals(ae_model, X_val_ae, device=device)
    test_res2 = p8a.ae_squared_residuals(ae_model, X_test_ae, device=device)

    raw_tr = reconstruction_score(tr_res2)
    raw_val = reconstruction_score(val_res2)
    raw_test = reconstruction_score(test_res2)

    med, scale = p8a.robust_fit(raw_tr[y_tr == 0])
    return (
        p8a.robust_apply(raw_tr, med, scale),
        p8a.robust_apply(raw_val, med, scale),
        p8a.robust_apply(raw_test, med, scale),
        {"ae_train_sec": ae_meta.get("train_sec", np.nan), "raw_ae_med": med, "raw_ae_scale": scale},
    )


def evaluate_and_append(
    rows: List[Dict[str, Any]],
    per_attack_rows: List[Dict[str, Any]],
    *,
    seed: int,
    heldout: str,
    method_family: str,
    method_name: str,
    config_id: str,
    y_val: np.ndarray,
    y_test: np.ndarray,
    labels_test: np.ndarray,
    known_attack_set: set,
    heldout_list: List[str],
    val_scores: np.ndarray,
    test_scores: np.ndarray,
    extra: Dict[str, Any],
    args,
) -> None:
    thresholds = {"val_best_f1": threshold_by_best_f1(y_val, val_scores)}
    for fpr_target in args.threshold_fprs:
        thresholds[f"val_fpr{int(round(fpr_target * 1000)):03d}"] = threshold_by_normal_fpr(y_val, val_scores, fpr_target)

    for th_mode, th in thresholds.items():
        metrics = p8a.eval_scores(
            y_true=y_test,
            labels=labels_test,
            known_attack_set=known_attack_set,
            heldout_attacks=heldout_list,
            scores=test_scores,
            threshold=th,
        )
        row = {
            "seed": seed,
            "dataset": "CICIDS2017-sampled-heldout",
            "heldout_eval": heldout,
            "method_family": method_family,
            "method_name": method_name,
            "config_id": config_id,
            "threshold_mode": th_mode,
            "threshold_fpr_target": np.nan if th_mode == "val_best_f1" else float(th_mode.replace("val_fpr", "")) / 1000.0,
            **extra,
            **metrics,
        }
        rows.append(row)

        pred = (test_scores >= th).astype(np.int64)
        for lab in sorted(set(labels_test)):
            if lab == p8a.BENIGN_LABEL:
                continue
            mask = labels_test == lab
            if not np.any(mask):
                continue
            per_attack_rows.append({
                "seed": seed,
                "dataset": "CICIDS2017-sampled-heldout",
                "heldout_eval": heldout,
                "method_family": method_family,
                "method_name": method_name,
                "config_id": config_id,
                "threshold_mode": th_mode,
                "threshold_fpr_target": row["threshold_fpr_target"],
                "attack_type": lab,
                "support": int(np.sum(mask)),
                "recall": float(np.mean(pred[mask] == 1)),
                "mean_score": float(np.mean(test_scores[mask])),
                "threshold": float(th),
            })


def make_heldout_overview(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()

    rows = []
    for (heldout, method_name), df in summary.groupby(["heldout_eval", "method_name"]):
        row = {
            "heldout_eval": heldout,
            "method_name": method_name,
            "num_configs": int(len(df)),
        }
        selectors = [
            ("best_f1", df.sort_values(["f1", "new_attack_recall", "fpr"], ascending=[False, False, True]).head(1)),
            ("best_new_fpr13", df[df["fpr"] <= 0.13].sort_values(["new_attack_recall", "f1", "fpr"], ascending=[False, False, True]).head(1)),
            ("best_new_fpr15", df[df["fpr"] <= 0.15].sort_values(["new_attack_recall", "f1", "fpr"], ascending=[False, False, True]).head(1)),
            ("best_balanced", choose_balanced(df).head(1)),
        ]
        for prefix, one in selectors:
            if one.empty:
                row.update({
                    f"{prefix}_f1": np.nan,
                    f"{prefix}_known_recall": np.nan,
                    f"{prefix}_new_recall": np.nan,
                    f"{prefix}_fpr": np.nan,
                    f"{prefix}_threshold_mode": "",
                    f"{prefix}_config": "",
                })
            else:
                r = one.iloc[0]
                row.update({
                    f"{prefix}_f1": float(r["f1"]),
                    f"{prefix}_known_recall": float(r["known_attack_recall"]),
                    f"{prefix}_new_recall": float(r["new_attack_recall"]),
                    f"{prefix}_fpr": float(r["fpr"]),
                    f"{prefix}_threshold_mode": str(r["threshold_mode"]),
                    f"{prefix}_config": str(r["config_id"]),
                })
        rows.append(row)

    return pd.DataFrame(rows)


def choose_balanced(df: pd.DataFrame) -> pd.DataFrame:
    """
    Balanced selector for CICIDS-style pressure test:
      - Prefer new_attack_recall >= 0.90 and fpr <= 0.13, then best F1.
      - If unavailable, prefer new_attack_recall >= 0.75 and fpr <= 0.13.
      - If unavailable, fpr <= 0.13 with best New Recall/F1.
      - If unavailable, best F1 overall.
    This is used for overview only; all raw rows are preserved.
    """
    if df.empty:
        return df
    candidates = df[(df["new_attack_recall"] >= 0.90) & (df["fpr"] <= 0.13)]
    if not candidates.empty:
        return candidates.sort_values(["f1", "new_attack_recall", "fpr"], ascending=[False, False, True])
    candidates = df[(df["new_attack_recall"] >= 0.75) & (df["fpr"] <= 0.13)]
    if not candidates.empty:
        return candidates.sort_values(["f1", "new_attack_recall", "fpr"], ascending=[False, False, True])
    candidates = df[df["fpr"] <= 0.13]
    if not candidates.empty:
        return candidates.sort_values(["new_attack_recall", "f1", "fpr"], ascending=[False, False, True])
    return df.sort_values(["f1", "new_attack_recall", "fpr"], ascending=[False, False, True])


def run_one_heldout_seed(data: pd.DataFrame, feature_cols: List[str], args, heldout_attack: str, seed: int):
    heldout_norm = p8a.normalize_label(heldout_attack)
    heldout_dir = os.path.join(args.output_dir, safe_name(heldout_norm))
    ensure_dir(heldout_dir)

    print("\n" + "=" * 120, flush=True)
    print(f"B3 CICIDS2017 baseline/ablation | heldout={heldout_norm} | seed={seed}", flush=True)
    print("=" * 120, flush=True)

    p8a.set_seed(seed)

    tr_df, val_df, test_df, known_attack_set, heldout = p8a.make_zero_day_split(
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

    print("[1/7] Split", flush=True)
    print(f"heldout={heldout}", flush=True)
    print(f"train={len(tr_df)}, val={len(val_df)}, test={len(test_df)}", flush=True)
    print("train label counts:", flush=True)
    print(tr_df[p8a.LABEL_COL].value_counts().head(30).to_string(), flush=True)
    print("test heldout support:", int(np.sum(test_df[p8a.LABEL_COL].isin(heldout))), flush=True)

    y_tr = p8a.make_binary_y(tr_df[p8a.LABEL_COL])
    y_val = p8a.make_binary_y(val_df[p8a.LABEL_COL])
    y_test = p8a.make_binary_y(test_df[p8a.LABEL_COL])
    labels_test = p8a.get_attack_labels(test_df)

    X_tr_raw = tr_df[feature_cols].to_numpy(dtype=np.float32, copy=True)
    X_val_raw = val_df[feature_cols].to_numpy(dtype=np.float32, copy=True)
    X_test_raw = test_df[feature_cols].to_numpy(dtype=np.float32, copy=True)

    print("[2/7] StandardScaler on raw numeric features", flush=True)
    raw_scaler = StandardScaler()
    X_tr_raw = raw_scaler.fit_transform(X_tr_raw).astype(np.float32)
    X_val_raw = raw_scaler.transform(X_val_raw).astype(np.float32)
    X_test_raw = raw_scaler.transform(X_test_raw).astype(np.float32)
    print("raw_dim:", X_tr_raw.shape[1], flush=True)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print("device:", device, flush=True)

    summary_rows = []
    per_attack_rows = []

    # -------------------------------------------------------------------------
    # Method 1: Raw + AE.
    # -------------------------------------------------------------------------
    if not args.skip_raw_ae:
        print("\n[3/7] Method: Raw + AE", flush=True)
        t0 = time.perf_counter()
        raw_tr_z, raw_val_z, raw_test_z, raw_meta = fit_raw_ae_scores(
            X_tr_raw=X_tr_raw,
            X_val_raw=X_val_raw,
            X_test_raw=X_test_raw,
            y_tr=y_tr,
            seed=seed,
            args=args,
            device=device,
        )
        raw_total_sec = time.perf_counter() - t0

        evaluate_and_append(
            summary_rows,
            per_attack_rows,
            seed=seed,
            heldout=heldout_norm,
            method_family="Raw baseline",
            method_name="Raw + AE",
            config_id="Raw_AE",
            y_val=y_val,
            y_test=y_test,
            labels_test=labels_test,
            known_attack_set=known_attack_set,
            heldout_list=heldout,
            val_scores=raw_val_z,
            test_scores=raw_test_z,
            extra={
                "topk": 0,
                "proto_k": 0,
                "alpha": 1.0,
                "gamma": 0.0,
                "scale_mode": "",
                "std_floor": np.nan,
                "delta_clip": np.nan,
                "suppress_mode": "",
                "dsp_score_mode": "",
                "lgbm_train_sec": 0.0,
                "shap_gen_sec": 0.0,
                "method_train_sec": raw_total_sec,
                **raw_meta,
            },
            args=args,
        )

    # -------------------------------------------------------------------------
    # Shared LightGBM + SHAP for SHAP-space methods.
    # -------------------------------------------------------------------------
    print("\n[4/7] Train LightGBM and compute positive-class TreeSHAP", flush=True)
    t0 = time.perf_counter()
    lgbm = p8a.train_lightgbm(X_tr_raw, y_tr, seed, args)
    lgbm_train_sec = time.perf_counter() - t0
    print(f"LightGBM done: {lgbm_train_sec:.2f}s", flush=True)

    t0 = time.perf_counter()
    shap_tr = p8a.compute_shap_values(lgbm, X_tr_raw, args.shap_batch_size)
    shap_val = p8a.compute_shap_values(lgbm, X_val_raw, args.shap_batch_size)
    shap_test = p8a.compute_shap_values(lgbm, X_test_raw, args.shap_batch_size)
    shap_gen_sec = time.perf_counter() - t0
    print(f"SHAP done: {shap_gen_sec:.2f}s | full_dim={shap_tr.shape[1]}", flush=True)

    # -------------------------------------------------------------------------
    # SHAP-space AE / DSP / AE-DSP.
    # -------------------------------------------------------------------------
    for topk in args.topks:
        print("\n" + "-" * 120, flush=True)
        print(f"[5/7] SHAP Global Top-{topk}", flush=True)
        print("-" * 120, flush=True)

        top_idx, full_importance = p8a.select_global_topk(shap_tr, topk)
        selected_names = [feature_cols[i] if i < len(feature_cols) else f"f{i}" for i in top_idx]

        feature_info = pd.DataFrame({
            "rank": np.arange(1, len(top_idx) + 1),
            "feature_index": top_idx,
            "feature_name": selected_names,
            "global_mean_abs_shap": full_importance[top_idx],
            "semantic_tag": [p8a.semantic_tag_for_feature(n) for n in selected_names],
        })
        feature_path = os.path.join(heldout_dir, f"b3_selected_features_seed{seed}_heldout{safe_name(heldout_norm)}_top{topk}.csv")
        feature_info.to_csv(feature_path, index=False, encoding="utf-8-sig")
        print(feature_info.head(10).to_string(index=False), flush=True)

        X_tr_top = shap_tr[:, top_idx]
        X_val_top = shap_val[:, top_idx]
        X_test_top = shap_test[:, top_idx]

        # AE branch.
        print("[6/7] Train SHAP + AE branch", flush=True)
        ae_scaler = StandardScaler()
        ae_scaler.fit(X_tr_top[y_tr == 0])
        X_tr_ae = ae_scaler.transform(X_tr_top).astype(np.float32)
        X_val_ae = ae_scaler.transform(X_val_top).astype(np.float32)
        X_test_ae = ae_scaler.transform(X_test_top).astype(np.float32)

        t0 = time.perf_counter()
        ae_model, ae_meta = p8a.train_ae(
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
        ae_train_wall_sec = time.perf_counter() - t0

        tr_res2 = p8a.ae_squared_residuals(ae_model, X_tr_ae, device=device)
        val_res2 = p8a.ae_squared_residuals(ae_model, X_val_ae, device=device)
        test_res2 = p8a.ae_squared_residuals(ae_model, X_test_ae, device=device)

        ae_tr = p8a.reconstruction_score(tr_res2)
        ae_val = p8a.reconstruction_score(val_res2)
        ae_test = p8a.reconstruction_score(test_res2)

        ae_med, ae_scale = p8a.robust_fit(ae_tr[y_tr == 0])
        ae_tr_z = p8a.robust_apply(ae_tr, ae_med, ae_scale)
        ae_val_z = p8a.robust_apply(ae_val, ae_med, ae_scale)
        ae_test_z = p8a.robust_apply(ae_test, ae_med, ae_scale)

        evaluate_and_append(
            summary_rows,
            per_attack_rows,
            seed=seed,
            heldout=heldout_norm,
            method_family="SHAP ablation",
            method_name=f"SHAP Top-{topk} + AE-only",
            config_id=f"SHAP_top{topk}_AE_only",
            y_val=y_val,
            y_test=y_test,
            labels_test=labels_test,
            known_attack_set=known_attack_set,
            heldout_list=heldout,
            val_scores=ae_val_z,
            test_scores=ae_test_z,
            extra={
                "topk": topk,
                "proto_k": 0,
                "alpha": 1.0,
                "gamma": 0.0,
                "scale_mode": "",
                "std_floor": np.nan,
                "delta_clip": np.nan,
                "suppress_mode": "",
                "dsp_score_mode": "",
                "lgbm_train_sec": lgbm_train_sec,
                "shap_gen_sec": shap_gen_sec,
                "method_train_sec": ae_train_wall_sec,
                "ae_train_sec": ae_meta.get("train_sec", np.nan),
                "ae_med": ae_med,
                "ae_scale": ae_scale,
            },
            args=args,
        )

        # DSP and fusion.
        print("[7/7] Build stable DeltaSHAP DSP and AE-DSP fusion", flush=True)
        Xn_top = X_tr_top[y_tr == 0]
        Xa_mask = y_tr == 1

        for scale_mode in args.scale_modes:
            for std_floor in args.std_floors:
                center, scale = p8a.normal_center_scale(Xn_top, scale_mode=scale_mode, std_floor=std_floor)
                for delta_clip in args.delta_clips:
                    for suppress_mode in args.suppress_modes:
                        feature_weight = p8a.identify_rare_or_unstable_features(
                            X_top_train_normal=Xn_top,
                            selected_names=selected_names,
                            rare_std_threshold=args.rare_std_threshold,
                            rare_abs_mean_threshold=args.rare_abs_mean_threshold,
                            suppress_mode=suppress_mode,
                        )
                        delta_tr = p8a.make_delta_shap_stable(X_tr_top, center, scale, delta_clip, feature_weight)
                        delta_val = p8a.make_delta_shap_stable(X_val_top, center, scale, delta_clip, feature_weight)
                        delta_test = p8a.make_delta_shap_stable(X_test_top, center, scale, delta_clip, feature_weight)

                        delta_attack = delta_tr[Xa_mask]
                        if len(delta_attack) == 0:
                            continue

                        for proto_k in args.proto_ks:
                            kmeans, sigma = p8a.fit_attack_prototypes(delta_attack, K=proto_k, seed=seed)

                            for dsp_score_mode in args.dsp_score_modes:
                                dp_tr_raw = p8a.make_dsp_score(kmeans, delta_tr, sigma, dsp_score_mode)
                                dp_val_raw = p8a.make_dsp_score(kmeans, delta_val, sigma, dsp_score_mode)
                                dp_test_raw = p8a.make_dsp_score(kmeans, delta_test, sigma, dsp_score_mode)

                                dp_med, dp_scale = p8a.robust_fit(dp_tr_raw[y_tr == 0])
                                dsp_train_z = p8a.robust_apply(dp_tr_raw, dp_med, dp_scale)
                                dsp_val_z = p8a.robust_apply(dp_val_raw, dp_med, dp_scale)
                                dsp_test_z = p8a.robust_apply(dp_test_raw, dp_med, dp_scale)

                                # DSP-only ablation.
                                if not args.skip_dsp_only:
                                    evaluate_and_append(
                                        summary_rows,
                                        per_attack_rows,
                                        seed=seed,
                                        heldout=heldout_norm,
                                        method_family="SHAP ablation",
                                        method_name=f"SHAP Top-{topk} + DSP-only",
                                        config_id=(
                                            f"SHAP_top{topk}_DSP_only_K{proto_k}_"
                                            f"{scale_mode}_floor{std_floor}_clip{delta_clip}_"
                                            f"{suppress_mode}_{dsp_score_mode}"
                                        ),
                                        y_val=y_val,
                                        y_test=y_test,
                                        labels_test=labels_test,
                                        known_attack_set=known_attack_set,
                                        heldout_list=heldout,
                                        val_scores=dsp_val_z,
                                        test_scores=dsp_test_z,
                                        extra={
                                            "topk": topk,
                                            "proto_k": proto_k,
                                            "alpha": 0.0,
                                            "gamma": 1.0,
                                            "scale_mode": scale_mode,
                                            "std_floor": std_floor,
                                            "delta_clip": delta_clip,
                                            "suppress_mode": suppress_mode,
                                            "dsp_score_mode": dsp_score_mode,
                                            "lgbm_train_sec": lgbm_train_sec,
                                            "shap_gen_sec": shap_gen_sec,
                                            "method_train_sec": ae_train_wall_sec,
                                            "ae_train_sec": ae_meta.get("train_sec", np.nan),
                                            "dsp_sigma": sigma,
                                            "dsp_med": dp_med,
                                            "dsp_scale": dp_scale,
                                        },
                                        args=args,
                                    )

                                for alpha in args.alphas:
                                    for gamma in args.gammas:
                                        fusion_val = alpha * ae_val_z + gamma * dsp_val_z
                                        fusion_test = alpha * ae_test_z + gamma * dsp_test_z

                                        evaluate_and_append(
                                            summary_rows,
                                            per_attack_rows,
                                            seed=seed,
                                            heldout=heldout_norm,
                                            method_family="Full method",
                                            method_name=f"SHAP Top-{topk} + AE-DSP",
                                            config_id=(
                                                f"SHAP_top{topk}_AE_DSP_K{proto_k}_a{alpha}_g{gamma}_"
                                                f"{scale_mode}_floor{std_floor}_clip{delta_clip}_"
                                                f"{suppress_mode}_{dsp_score_mode}"
                                            ),
                                            y_val=y_val,
                                            y_test=y_test,
                                            labels_test=labels_test,
                                            known_attack_set=known_attack_set,
                                            heldout_list=heldout,
                                            val_scores=fusion_val,
                                            test_scores=fusion_test,
                                            extra={
                                                "topk": topk,
                                                "proto_k": proto_k,
                                                "alpha": alpha,
                                                "gamma": gamma,
                                                "scale_mode": scale_mode,
                                                "std_floor": std_floor,
                                                "delta_clip": delta_clip,
                                                "suppress_mode": suppress_mode,
                                                "dsp_score_mode": dsp_score_mode,
                                                "lgbm_train_sec": lgbm_train_sec,
                                                "shap_gen_sec": shap_gen_sec,
                                                "method_train_sec": ae_train_wall_sec,
                                                "ae_train_sec": ae_meta.get("train_sec", np.nan),
                                                "ae_med": ae_med,
                                                "ae_scale": ae_scale,
                                                "dsp_sigma": sigma,
                                                "dsp_med": dp_med,
                                                "dsp_scale": dp_scale,
                                            },
                                            args=args,
                                        )

    return pd.DataFrame(summary_rows), pd.DataFrame(per_attack_rows)


def parse_args():
    p = argparse.ArgumentParser(description="B3 CICIDS2017 simplified baseline + ablation")

    p.add_argument("--raw_dir", type=str, default="/root/CICIDS2017_EXP/data/raw")
    p.add_argument("--output_dir", type=str, default="/root/CICIDS2017_EXP/results/b3_cicids2017_baseline_ablation")
    p.add_argument(
        "--heldout_attacks",
        type=str,
        nargs="+",
        default=["DDoS", "PortScan", "DoS_Hulk", "Bot", "FTP_Patator", "DoS_slowloris"],
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42])

    # Data and sampling. Keep consistent with P8 sampled pressure tests.
    p.add_argument("--val_size", type=float, default=0.20)
    p.add_argument("--known_test_size", type=float, default=0.20)
    p.add_argument("--max_train", type=int, default=120000)
    p.add_argument("--max_val", type=int, default=40000)
    p.add_argument("--max_test", type=int, default=80000)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--keep_ports", action="store_true")
    p.add_argument("--drop_high_nan_ratio", type=float, default=0.95)
    p.add_argument("--cache_path", type=str, default="")
    p.add_argument("--use_cache", action="store_true")

    # Compact P8-B-style search for CICIDS.
    p.add_argument("--topks", type=int, nargs="+", default=[60, 80])
    p.add_argument("--proto_ks", type=int, nargs="+", default=[8, 12])
    p.add_argument("--alphas", type=float, nargs="+", default=[0.8, 1.0])
    p.add_argument("--gammas", type=float, nargs="+", default=[1.0, 1.2, 1.5])
    p.add_argument("--threshold_fprs", type=float, nargs="+", default=[0.06, 0.08, 0.10, 0.12, 0.13])
    p.add_argument("--scale_modes", type=str, nargs="+", default=["std", "robust_iqr"], choices=["std", "robust_iqr", "mad"])
    p.add_argument("--std_floors", type=float, nargs="+", default=[0.0001, 0.001])
    p.add_argument("--delta_clips", type=float, nargs="+", default=[8.0, 10.0])
    p.add_argument("--suppress_modes", type=str, nargs="+", default=["none"], choices=["none", "half", "sqrt_std", "zero"])
    p.add_argument("--dsp_score_modes", type=str, nargs="+", default=["proto", "hybrid"], choices=["proto", "normal", "hybrid"])

    p.add_argument("--rare_std_threshold", type=float, default=1e-4)
    p.add_argument("--rare_abs_mean_threshold", type=float, default=1e-6)

    # LightGBM, matching P8-A defaults.
    p.add_argument("--lgbm_estimators", type=int, default=260)
    p.add_argument("--lgbm_lr", type=float, default=0.05)
    p.add_argument("--lgbm_num_leaves", type=int, default=48)

    # AE params.
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--latent_dim", type=int, default=8)
    p.add_argument("--hidden_dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.05)

    p.add_argument("--shap_batch_size", type=int, default=5000)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])

    p.add_argument("--skip_raw_ae", action="store_true")
    p.add_argument("--skip_dsp_only", action="store_true")
    p.add_argument("--no_incremental_save", action="store_true")

    return p.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)

    with open(os.path.join(args.output_dir, "b3_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    print("=" * 120, flush=True)
    print("B3 CICIDS2017 simplified baseline + ablation", flush=True)
    print("=" * 120, flush=True)
    print("raw_dir:", args.raw_dir, flush=True)
    print("output_dir:", args.output_dir, flush=True)
    print("heldouts:", args.heldout_attacks, flush=True)

    # Load and clean using P8-A functions.
    cache_path = args.cache_path if args.cache_path else None
    data_raw = p8a.load_cicids2017(args.raw_dir, cache_path=cache_path, use_cache=args.use_cache)
    data, feature_cols = p8a.prepare_numeric_features(
        data_raw,
        keep_ports=args.keep_ports,
        drop_high_nan_ratio=args.drop_high_nan_ratio,
    )

    data[p8a.LABEL_COL].value_counts().rename_axis("label").reset_index(name="count").to_csv(
        os.path.join(args.output_dir, "b3_cleaned_global_label_counts.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame({"feature": feature_cols}).to_csv(
        os.path.join(args.output_dir, "b3_feature_columns.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    all_summary_parts = []
    all_per_attack_parts = []

    for seed in args.seeds:
        for heldout in args.heldout_attacks:
            summary, per_attack = run_one_heldout_seed(data, feature_cols, args, heldout, seed)
            if not summary.empty:
                all_summary_parts.append(summary)
            if not per_attack.empty:
                all_per_attack_parts.append(per_attack)

            if not args.no_incremental_save:
                tmp_summary = pd.concat(all_summary_parts, ignore_index=True) if all_summary_parts else pd.DataFrame()
                tmp_per_attack = pd.concat(all_per_attack_parts, ignore_index=True) if all_per_attack_parts else pd.DataFrame()
                tmp_summary.to_csv(os.path.join(args.output_dir, "b3_all_summary_results.csv"), index=False, encoding="utf-8-sig")
                tmp_per_attack.to_csv(os.path.join(args.output_dir, "b3_per_attack_recall.csv"), index=False, encoding="utf-8-sig")

    summary = pd.concat(all_summary_parts, ignore_index=True) if all_summary_parts else pd.DataFrame()
    per_attack = pd.concat(all_per_attack_parts, ignore_index=True) if all_per_attack_parts else pd.DataFrame()

    summary_path = os.path.join(args.output_dir, "b3_all_summary_results.csv")
    grouped_path = os.path.join(args.output_dir, "b3_grouped_mean_std.csv")
    overview_path = os.path.join(args.output_dir, "b3_heldout_overview.csv")
    rank_new_path = os.path.join(args.output_dir, "b3_rank_by_new_recall.csv")
    rank_f1_path = os.path.join(args.output_dir, "b3_rank_by_f1.csv")
    per_attack_path = os.path.join(args.output_dir, "b3_per_attack_recall.csv")

    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    per_attack.to_csv(per_attack_path, index=False, encoding="utf-8-sig")

    if not summary.empty:
        metric_cols = [
            "f1", "precision", "recall", "known_attack_recall", "new_attack_recall",
            "fpr", "roc_auc", "auprc", "heldout_support", "threshold"
        ]
        group_cols = ["method_family", "method_name", "threshold_mode"]
        grouped = summary.groupby(group_cols)[metric_cols].agg(["mean", "std"]).reset_index()
        grouped.columns = ["_".join([str(x) for x in c if str(x) != ""]).rstrip("_") for c in grouped.columns]
        grouped.to_csv(grouped_path, index=False, encoding="utf-8-sig")

        overview = make_heldout_overview(summary)
        overview.to_csv(overview_path, index=False, encoding="utf-8-sig")

        summary.sort_values(
            ["new_attack_recall", "f1", "fpr"],
            ascending=[False, False, True],
        ).to_csv(rank_new_path, index=False, encoding="utf-8-sig")

        summary.sort_values(
            ["f1", "new_attack_recall", "fpr"],
            ascending=[False, False, True],
        ).to_csv(rank_f1_path, index=False, encoding="utf-8-sig")

        print("\nControlled-FPR quick table: threshold_mode == val_fpr100", flush=True)
        q = summary[summary["threshold_mode"] == "val_fpr100"].copy()
        if not q.empty:
            quick = q.groupby("method_name")[["f1", "known_attack_recall", "new_attack_recall", "fpr"]].mean().reset_index()
            print(quick.sort_values("new_attack_recall", ascending=False).to_string(index=False), flush=True)

        print("\nBalanced overview quick table:", flush=True)
        if not overview.empty:
            bal_cols = [
                "heldout_eval", "method_name",
                "best_balanced_f1", "best_balanced_known_recall",
                "best_balanced_new_recall", "best_balanced_fpr",
                "best_balanced_threshold_mode"
            ]
            print(overview[bal_cols].to_string(index=False), flush=True)

    print("\nSaved outputs:", flush=True)
    for pth in [summary_path, grouped_path, overview_path, rank_new_path, rank_f1_path, per_attack_path]:
        print("  ", pth, flush=True)

    print("=" * 120, flush=True)
    print("B3 completed.", flush=True)
    print("=" * 120, flush=True)


if __name__ == "__main__":
    main()
