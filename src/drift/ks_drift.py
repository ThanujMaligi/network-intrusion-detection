import numpy as np
from scipy.stats import ks_2samp

class DriftMonitor:
    def __init__(self, window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True):
        self.window_size = window_size
        self.alpha_drift = alpha_drift
        self.min_d = min_d
        self.use_effect_size = use_effect_size
        self.baseline_sre_ = None
        self.buffer_ = []

    def fit_baseline(self, sre_baseline):
        """
        Set reference baseline distribution of SRE scores.
        """
        self.baseline_sre_ = np.array(sre_baseline, dtype=np.float64)
        return self

    def add_samples(self, sre_samples):
        """
        Append incoming SRE samples to the sliding window buffer.
        """
        if isinstance(sre_samples, (int, float)):
            sre_samples = [sre_samples]
        self.buffer_.extend(sre_samples)
        if len(self.buffer_) > self.window_size:
            self.buffer_ = self.buffer_[-self.window_size:]

    def detect_drift(self):
        """
        Run Two-Sample Kolmogorov-Smirnov (KS) Test comparing sliding buffer against baseline.
        Returns:
            is_drift (bool): True if (p_value < alpha_drift) AND (stat > min_d if use_effect_size else True).
            p_value (float): p-value from KS test.
            statistic (float): KS test statistic D.
        """
        if self.baseline_sre_ is None:
            raise ValueError("DriftMonitor must be fitted with fit_baseline before detecting drift.")
        
        if len(self.buffer_) < 50:
            return False, 1.0, 0.0

        stat, p_val = ks_2samp(self.baseline_sre_, self.buffer_)
        
        if self.use_effect_size:
            is_drift = bool((p_val < self.alpha_drift) and (stat > self.min_d))
        else:
            is_drift = bool(p_val < self.alpha_drift)

        return is_drift, float(p_val), float(stat)
