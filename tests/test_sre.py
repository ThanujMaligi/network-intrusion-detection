import pytest
import numpy as np
import sys
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.insert(0, project_dir)

from src.models.sre_calculator import SRECalculator

def test_sre_raises_value_error_if_unfitted():
    sre_calc = SRECalculator()
    X = np.ones((5, 10))
    with pytest.raises(ValueError, match="must be fitted"):
        sre_calc.compute_sre(X, X)

def test_sre_variance_of_error_not_squared_error():
    sre_calc = SRECalculator()
    # Create synthetic error (X_orig - X_recon)
    # Feature 0 error: [-2, 2], mean error = 0, variance of error = 4.
    # Note: squared error is [4, 4], variance of squared error = 0.
    # Feature 1 error: [1, 1], mean error = 1, variance of error = 0 (floored to 1e-6).
    X_orig = np.array([[0.0, 1.0], [4.0, 1.0]])
    X_recon = np.array([[2.0, 0.0], [2.0, 0.0]])
    
    sre_calc.fit_benign_variances(X_orig, X_recon)
    
    # Check that variance of error is calculated, not variance of squared error
    # Feature 0: error is [-2, 2], var(error) = 4.0
    # Feature 1: error is [1, 1], var(error) = 0.0 -> floored to 1e-6
    np.testing.assert_allclose(sre_calc.feature_variances_[0], 4.0, rtol=1e-5)
    np.testing.assert_allclose(sre_calc.feature_variances_[1], 1e-6, rtol=1e-5)

def test_sre_computation_correctness():
    sre_calc = SRECalculator(eps=1e-8)
    X_orig = np.array([[1.0, 2.0]])
    X_recon = np.array([[0.0, 0.0]])
    sre_calc.feature_variances_ = np.array([1.0, 4.0])
    
    # err = [1.0, 2.0]
    # sq_err = [1.0, 4.0]
    # weighted = [1.0 / (1 + 1e-8), 4.0 / (4 + 1e-8)] ~ [1.0, 1.0]
    # mean over 2 features = 1.0
    sre = sre_calc.compute_sre(X_orig, X_recon)
    np.testing.assert_allclose(sre[0], 1.0, rtol=1e-5)
