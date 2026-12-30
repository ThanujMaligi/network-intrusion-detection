import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.threshold.mad_threshold import MADThreshold

def test_mad_threshold():
    sre_val = np.random.normal(loc=1.0, scale=0.2, size=1000)
    mad_th = MADThreshold(k=3.5)
    mad_th.fit(sre_val)
    assert mad_th.threshold_ > mad_th.median_
    
    sre_test = np.array([0.9, 1.1, 5.0, 8.0])
    preds = mad_th.predict(sre_test)
    assert preds[0] == 0
    assert preds[1] == 0
    assert preds[2] == 1
    assert preds[3] == 1
