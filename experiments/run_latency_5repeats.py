import os
import sys
import time
import numpy as np
import pandas as pd

project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_dir)

from src.preprocessing.scaler import NetFlowScaler
from src.models.dae_model import DenoisingAutoencoder
from src.models.sre_calculator import SRECalculator
from src.pipeline.alert_pipeline import NIDSAlertPipeline
from src.pipeline.async_pipeline import AsyncExplanationQueue


def main():
    d = os.path.join(project_dir, "data", "cache_unsw", "seed_42")
    X_tr = np.load(os.path.join(d, "X_train_b.npy"))[:50000]
    X_va = np.load(os.path.join(d, "X_val_a_b.npy"))
    X_te = np.load(os.path.join(d, "X_test_b.npy"))[:500]

    pipeline = NIDSAlertPipeline(llm_provider="none")
    pipeline.scaler = NetFlowScaler().fit(X_tr)
    X_va_n = pipeline.scaler.transform(X_va)
    pipeline.dae = DenoisingAutoencoder(in_dim=41, hidden_dims=[32, 16], latent_dim=8, noise_factor=0.15)
    rec_va = pipeline.dae.reconstruct(X_va_n)
    pipeline.sre_calc = SRECalculator(eps=1e-8, percentile_cap=99.9).fit_benign_variances(X_va_n, rec_va)
    pipeline.is_fitted = True

    # Warmup JIT/PyTorch allocator once
    _ = pipeline.dae.reconstruct(pipeline.scaler.transform(X_te[:10]))

    async_q = AsyncExplanationQueue(provider="none")
    records = []
    batch_latencies = []

    for rep in range(1, 6):
        res = async_q.benchmark_detection_latency(pipeline, X_te, num_flows=500)
        # Also measure batched inference latency per flow on the same 500 flows
        t0 = time.perf_counter()
        x_b = pipeline.scaler.transform(X_te)
        rec_b = pipeline.dae.reconstruct(x_b)
        _ = pipeline.sre_calc.compute_sre(x_b, rec_b)
        t1 = time.perf_counter()
        batched_ms_per_flow = ((t1 - t0) * 1000.0) / len(X_te)
        batch_latencies.append(batched_ms_per_flow)

        records.append({
            "Repeat": rep,
            "Num_Flows": 500,
            "Idle_ms_per_flow": res["mean_detection_latency_idle_ms"],
            "Busy_ms_per_flow": res["mean_detection_latency_busy_ms"],
            "Impact_ms": res["latency_impact_ms"],
            "Batched_500_ms_per_flow": batched_ms_per_flow,
        })

    df = pd.DataFrame(records)
    out_csv = os.path.join(project_dir, "results", "reconciled_latency_5repeats.csv")
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    print("\nSummary (5 repeats, Mean +/- Std):")
    print(f"  Single-flow Idle : {df['Idle_ms_per_flow'].mean():.4f} +/- {df['Idle_ms_per_flow'].std(ddof=1):.4f} ms/flow")
    print(f"  Single-flow Busy : {df['Busy_ms_per_flow'].mean():.4f} +/- {df['Busy_ms_per_flow'].std(ddof=1):.4f} ms/flow")
    print(f"  Busy - Idle Delta: {df['Impact_ms'].mean():+.4f} +/- {df['Impact_ms'].std(ddof=1):.4f} ms/flow")
    print(f"  Batched (500)    : {df['Batched_500_ms_per_flow'].mean():.4f} +/- {df['Batched_500_ms_per_flow'].std(ddof=1):.4f} ms/flow")


if __name__ == "__main__":
    main()
