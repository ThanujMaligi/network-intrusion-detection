import pytest
import numpy as np
import sys
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.insert(0, project_dir)

from src.drift.ks_drift import DriftMonitor
from src.threshold.safety_gate import SafetyGate

def test_drift_monitor_no_drift_same_distribution():
    np.random.seed(42)
    base = np.random.normal(loc=1.0, scale=0.2, size=1000)
    window = np.random.normal(loc=1.0, scale=0.2, size=500)

    monitor = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
    monitor.fit_baseline(base)
    monitor.add_samples(window)

    is_drift, p_val, stat = monitor.detect_drift()
    assert not is_drift

def test_drift_monitor_detects_significant_shift():
    np.random.seed(42)
    base = np.random.normal(loc=1.0, scale=0.2, size=1000)
    shifted = np.random.normal(loc=2.5, scale=0.5, size=500)

    monitor = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
    monitor.fit_baseline(base)
    monitor.add_samples(shifted)

    is_drift, p_val, stat = monitor.detect_drift()
    assert is_drift
    assert p_val < 0.01
    assert stat > 0.10

def test_safety_gate_approves_gradual_benign_shift():
    gate = SafetyGate(max_anomaly_ratio=0.09, beta=0.2, cooldown_flows=500)
    curr_th = 5.0
    cand_th = 6.0
    recent_sre = np.random.normal(loc=1.2, scale=0.3, size=500)

    approved, new_th, review, reason = gate.evaluate_adaptation(curr_th, cand_th, recent_sre, current_flow_idx=1000)
    assert approved
    assert "APPROVED" in reason
    assert not review

def test_safety_gate_needs_review_alert_on_persistent_rejection():
    gate = SafetyGate(max_anomaly_ratio=0.09, beta=0.2, cooldown_flows=0, review_trigger_count=5)
    curr_th = 2.0
    cand_th = 10.0
    # High SRE buffer (100% anomaly ratio)
    recent_sre = np.random.normal(loc=10.0, scale=1.0, size=500)

    for idx in range(4):
        app, th, review, reason = gate.evaluate_adaptation(curr_th, cand_th, recent_sre, current_flow_idx=idx*100)
        assert not app
        assert not review

    # 5th rejection triggers NEEDS REVIEW alert
    app, th, review, reason = gate.evaluate_adaptation(curr_th, cand_th, recent_sre, current_flow_idx=500)
    assert not app
    assert review
    assert "NEEDS REVIEW" in reason
