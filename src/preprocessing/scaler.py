import numpy as np

class NetFlowScaler:
    def __init__(self, eps=1e-8):
        self.eps = eps
        self.median_ = None
        self.iqr_ = None

    def fit(self, X):
        X_log = np.log1p(np.maximum(0, X))
        self.median_ = np.median(X_log, axis=0)
        q75 = np.percentile(X_log, 75, axis=0)
        q25 = np.percentile(X_log, 25, axis=0)
        self.iqr_ = q75 - q25
        self.iqr_[self.iqr_ == 0] = 1.0
        return self

    def transform(self, X):
        if self.median_ is None or self.iqr_ is None:
            raise ValueError('NetFlowScaler must be fitted before transforming data.')
        X_log = np.log1p(np.maximum(0, X))
        return (X_log - self.median_) / (self.iqr_ + self.eps)

    def fit_transform(self, X):
        return self.fit(X).transform(X)
