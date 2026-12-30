import pytest
import numpy as np
from src.models.sre_calculator import SRECalculator
from src.explanation.xai_attribution import FeatureAttributionCalculator

def test_xai_attribution_unfitted_raises_error():
    sre_calc = SRECalculator()
    feature_names = ['f1', 'f2', 'f3']
    xai = FeatureAttributionCalculator(sre_calc, feature_names)
    with pytest.raises(ValueError, match="sre_calculator must be fitted"):
        xai.compute_attribution_single([1, 2, 3], [1, 2, 3])

def test_xai_attribution_sum_to_100_and_sorting():
    np.random.seed(42)
    X_val = np.random.randn(100, 5).astype(np.float32)
    X_val_recon = X_val + np.random.randn(100, 5).astype(np.float32) * 0.1

    sre_calc = SRECalculator(percentile_cap=99.9)
    sre_calc.fit_benign_variances(X_val, X_val_recon)

    feature_names = ['IN_BYTES', 'OUT_BYTES', 'L4_SRC_PORT', 'L4_DST_PORT', 'PROTOCOL']
    xai = FeatureAttributionCalculator(sre_calc, feature_names)

    # Anomaly vector with huge deviation in feature index 2 ('L4_SRC_PORT')
    x_orig = np.array([0.5, 0.5, 10.0, 0.5, 0.5], dtype=np.float32)
    x_recon = np.array([0.5, 0.5, 0.0, 0.5, 0.5], dtype=np.float32)

    res = xai.compute_attribution_single(x_orig, x_recon, top_k=3)

    assert 'total_sre' in res
    assert 'top_features' in res
    assert 'full_attributions' in res

    top_feats = res['top_features']
    assert len(top_feats) == 3
    # Top feature should be L4_SRC_PORT
    assert top_feats[0]['feature'] == 'L4_SRC_PORT'

    # Sum of percentage contributions across all 5 features must equal 100%
    full_df = res['full_attributions']
    assert pytest.approx(full_df['contribution_pct'].sum(), abs=1e-4) == 100.0

def test_xai_attribution_batch():
    np.random.seed(42)
    X_val = np.random.randn(100, 4).astype(np.float32)
    X_val_recon = X_val + np.random.randn(100, 4).astype(np.float32) * 0.1

    sre_calc = SRECalculator()
    sre_calc.fit_benign_variances(X_val, X_val_recon)

    feature_names = ['f1', 'f2', 'f3', 'f4']
    xai = FeatureAttributionCalculator(sre_calc, feature_names)

    X_test = np.random.randn(10, 4).astype(np.float32)
    X_recon = np.random.randn(10, 4).astype(np.float32)

    batch_res = xai.compute_attribution_batch(X_test, X_recon, top_k=2)
    assert len(batch_res) == 10
    for item in batch_res:
        assert len(item['top_features']) == 2
