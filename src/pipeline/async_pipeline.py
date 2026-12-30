import os
import time
import queue
import threading
import numpy as np
import pandas as pd

from src.advisory.advisory_generator import SecurityAdvisoryGenerator
from src.llm.advisory_service import LLMAdvisoryService

class AsyncExplanationQueue:
    """
    Phase 7: Asynchronous Explanation Plane Queue & Worker Thread.
    Decouples real-time flow detection (detection plane) from LLM advisory generation (explanation plane).
    Measures per-flow detection plane latency under idle vs busy worker thread conditions.
    """
    def __init__(self, provider="none"):
        self.explanation_queue = queue.Queue()
        self.advisory_service = LLMAdvisoryService(provider=provider)
        self.worker_thread = None
        self.is_running = False

        self.processed_advisories = []
        self.latency_records = []

    def start_worker(self):
        self.is_running = True
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()

    def stop_worker(self):
        self.is_running = False
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.0)

    def _worker_loop(self):
        while self.is_running:
            try:
                alert_ctx = self.explanation_queue.get(timeout=0.1)
                # Simulate heavy LLM advisory generation work
                time.sleep(0.05)
                res = self.advisory_service.generate_advisory_json(alert_ctx)
                self.processed_advisories.append(res)
                self.explanation_queue.task_done()
            except queue.Empty:
                continue

    def enqueue_explanation(self, alert_ctx):
        self.explanation_queue.put(alert_ctx)

    def benchmark_detection_latency(self, pipeline, flow_vectors, num_flows=500):
        """
        Benchmarks per-flow detection plane latency with worker thread idle vs busy.
        """
        flows = flow_vectors[:num_flows]

        # 1. Benchmark Detection Plane with Worker IDLE
        self.stop_worker()
        idle_latencies = []
        for i, f in enumerate(flows):
            t0 = time.perf_counter()
            # Fast detection plane execution
            x_norm = pipeline.scaler.transform(f.reshape(1, -1))[0]
            _ = pipeline.dae.reconstruct(x_norm.reshape(1, -1))
            _ = pipeline.sre_calc.compute_sre(x_norm.reshape(1, -1), x_norm.reshape(1, -1))
            t1 = time.perf_counter()
            idle_latencies.append((t1 - t0) * 1000.0) # ms

        # 2. Benchmark Detection Plane with Worker BUSY (Queue filled)
        self.start_worker()
        # Fill queue with 50 synthetic explanation tasks
        for j in range(50):
            self.enqueue_explanation({'flow_id': j, 'sre_score': 15.0})

        busy_latencies = []
        for i, f in enumerate(flows):
            t0 = time.perf_counter()
            x_norm = pipeline.scaler.transform(f.reshape(1, -1))[0]
            _ = pipeline.dae.reconstruct(x_norm.reshape(1, -1))
            _ = pipeline.sre_calc.compute_sre(x_norm.reshape(1, -1), x_norm.reshape(1, -1))
            
            # Non-blocking async queue push
            self.enqueue_explanation({'flow_id': i, 'sre_score': 12.0})
            t1 = time.perf_counter()
            busy_latencies.append((t1 - t0) * 1000.0)

        self.stop_worker()

        mean_idle = float(np.mean(idle_latencies))
        mean_busy = float(np.mean(busy_latencies))

        return {
            'mean_detection_latency_idle_ms': mean_idle,
            'mean_detection_latency_busy_ms': mean_busy,
            'latency_impact_ms': mean_busy - mean_idle,
            'num_flows_benchmarked': len(flows)
        }
