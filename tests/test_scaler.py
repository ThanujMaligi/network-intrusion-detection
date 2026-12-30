import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.preprocessing.scaler import NetFlowScaler

def test_netflow_scaler():
    X_train = np.array([[0.0, 10.0], [100.0, 1000.0], [50.0, 500.0]], dtype=np.float32)
    scaler = NetFlowScaler()
    X_norm = scaler.fit_transform(X_train)
    assert X_norm.shape == X_train.shape
    assert not np.isnan(X_norm).any()
    assert not np.isinf(X_norm).any()
