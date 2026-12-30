import numpy as np

class MADThreshold:
    def __init__(self, k=3.5, use_log=False, eps=1e-8):
        self.k = k
        self.use_log = use_log
        self.eps = eps
        self.median_ = None
        self.mad_ = None
        self.threshold_ = None

    def _transform(self, sre_scores):
        arr = np.array(sre_scores, dtype=np.float64)
        if self.use_log:
            return np.log(np.maximum(arr, 0) + self.eps)
        return arr

    def fit(self, sre_val):
        trans_val = self._transform(sre_val)
        self.median_ = float(np.median(trans_val))
        self.mad_ = float(np.median(np.abs(trans_val - self.median_)))
        if self.mad_ == 0:
            self.mad_ = 1e-6
        self.threshold_ = self.median_ + self.k * self.mad_
        return self

    def predict(self, sre_scores):
        if self.threshold_ is None:
            raise ValueError("MADThreshold must be fitted on validation SRE scores first.")
        trans_scores = self._transform(sre_scores)
        return (trans_scores > self.threshold_).astype(int)
