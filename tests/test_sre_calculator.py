import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models.sre_calculator import SRECalculator

def test_sre_calculator():
    X_val = np.random.randn(100, 41)
    X_val_recon = X_val + np.random.randn(100, 41) * 0.1
    sre_calc = SRECalculator()
    sre_calc.fit_benign_variances(X_val, X_val_recon)
    
    X_test = np.random.randn(20, 41)
    X_test_recon = X_test + np.random.randn(20, 41) * 0.5
    sre_scores = sre_calc.compute_sre(X_test, X_test_recon)
    assert len(sre_scores) == 20
    assert (sre_scores >= 0).all()
