import numpy as np

class SRECalculator:
    def __init__(self, eps=1e-8, percentile_cap=99.9):
        self.eps = eps
        self.percentile_cap = percentile_cap
        self.feature_variances_ = None
        self.feature_caps_ = None

    def fit_benign_variances(self, X_val_orig, X_val_recon):
        """
        Fit error variance sigma_j^2 per feature on benign validation set.
        Error is (X_val_orig - X_val_recon), variance is over rows (axis=0).
        If percentile_cap is provided (e.g. 99.9), compute 99.9th percentile cap per feature.
        """
        err = X_val_orig - X_val_recon
        variances = np.var(err, axis=0)
        self.feature_variances_ = np.maximum(variances, 1e-6)

        sq_err = err ** 2
        terms = sq_err / (self.feature_variances_ + self.eps)
        if self.percentile_cap is not None:
            self.feature_caps_ = np.percentile(terms, self.percentile_cap, axis=0)
        return self

    def compute_sre(self, X_orig, X_recon):
        """
        Compute SRE(x) = mean_j min( (x_j - xhat_j)^2 / (sigma_j^2 + eps), Cap_j ).
        Raises ValueError if called before fit_benign_variances.
        """
        if self.feature_variances_ is None:
            raise ValueError("SRECalculator must be fitted using fit_benign_variances before calling compute_sre.")
        
        diff = X_orig - X_recon
        sq_err = diff ** 2
        terms = sq_err / (self.feature_variances_ + self.eps)

        if self.feature_caps_ is not None:
            terms = np.minimum(terms, self.feature_caps_)

        sre_scores = np.nan_to_num(np.mean(terms, axis=1), nan=0.0, posinf=1e6, neginf=0.0)
        return sre_scores
