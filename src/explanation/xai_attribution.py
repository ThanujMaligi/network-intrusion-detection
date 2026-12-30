import numpy as np
import pandas as pd

class FeatureAttributionCalculator:
    """
    Feature Attribution Calculator (XAI Engine) for anomalous network flows.
    Computes per-feature Standardized Reconstruction Error (SRE) contributions
    and ranks top anomalous features for down-stream behavioral abstraction and MITRE ATT&CK RAG.
    """
    def __init__(self, sre_calculator, feature_names):
        self.sre_calc = sre_calculator
        self.feature_names = feature_names

    def compute_attribution_single(self, x_orig, x_recon, top_k=5):
        """
        Compute feature attribution for a single flow vector (1D numpy array).
        Returns a dict containing:
        - total_sre: Total SRE score
        - top_features: List of dicts for top_k features sorted by contribution %
        - full_attributions: DataFrame of all features and their attributions
        """
        if self.sre_calc.feature_variances_ is None:
            raise ValueError("sre_calculator must be fitted before computing feature attributions.")
        
        x_orig = np.asarray(x_orig, dtype=np.float32).ravel()
        x_recon = np.asarray(x_recon, dtype=np.float32).ravel()

        diff = x_orig - x_recon
        sq_err = diff ** 2
        terms = sq_err / (self.sre_calc.feature_variances_ + self.sre_calc.eps)

        if self.sre_calc.feature_caps_ is not None:
            terms = np.minimum(terms, self.sre_calc.feature_caps_)

        total_sre = float(np.mean(terms))
        sum_terms = float(np.sum(terms)) + 1e-12

        pct_contributions = (terms / sum_terms) * 100.0

        records = []
        for idx, f_name in enumerate(self.feature_names):
            records.append({
                'feature': f_name,
                'orig_value': float(x_orig[idx]),
                'recon_value': float(x_recon[idx]),
                'sq_error': float(sq_err[idx]),
                'sre_term': float(terms[idx]),
                'contribution_pct': float(pct_contributions[idx])
            })

        df_attr = pd.DataFrame(records).sort_values(by='contribution_pct', ascending=False).reset_index(drop=True)
        top_features = df_attr.head(top_k).to_dict(orient='records')

        return {
            'total_sre': total_sre,
            'top_features': top_features,
            'full_attributions': df_attr
        }

    def compute_attribution_batch(self, X_orig, X_recon, top_k=5):
        """
        Compute feature attributions for a 2D batch of flow vectors.
        """
        X_orig = np.asarray(X_orig, dtype=np.float32)
        X_recon = np.asarray(X_recon, dtype=np.float32)

        results = []
        for i in range(len(X_orig)):
            res = self.compute_attribution_single(X_orig[i], X_recon[i], top_k=top_k)
            results.append(res)
        return results
