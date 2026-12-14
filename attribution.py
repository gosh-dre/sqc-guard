"""Signed component contributions to the exact squared ABRS used for signalling."""
import numpy as np
import pandas as pd


class MYTDecomposition:
    def __init__(self, config):
        self.S_0 = np.asarray(config.get_model_object('S_0'), dtype=float)
        self.Sigma_inv = np.asarray(config.get_model_object('Sigma_shrunk_inv'), dtype=float)
        self.mpsv_components = list(config.get_model_object('mpsv_components') or
                                    config.get('mpsv_components') or [])
        n = len(self.mpsv_components)
        if not n or self.S_0.shape != (n,) or self.Sigma_inv.shape != (n, n):
            raise ValueError('Missing or inconsistent MYT baseline')
        if not np.isfinite(self.S_0).all() or not np.isfinite(self.Sigma_inv).all():
            raise ValueError('MYT baseline must be finite')
        if not np.allclose(self.Sigma_inv, self.Sigma_inv.T):
            raise ValueError('MYT precision must be symmetric')
        if np.linalg.eigvalsh(self.Sigma_inv).min() <= 0:
            raise ValueError('MYT precision must be positive definite')

    def decompose(self, S_t):
        if isinstance(S_t, pd.Series):
            if not S_t.index.is_unique or set(S_t.index) != set(self.mpsv_components):
                raise ValueError('MYT Series labels must exactly match the baseline metrics')
            S_t = S_t.loc[self.mpsv_components].to_numpy()
        vector = np.asarray(S_t, dtype=float)
        if vector.shape != self.S_0.shape or not np.isfinite(vector).all():
            raise ValueError('MYT needs a finite vector in the baseline metric order')
        delta = vector - self.S_0
        raw = delta * (self.Sigma_inv @ delta)
        squared_distance = float(raw.sum())
        if squared_distance < -1e-12:
            raise ValueError('Negative squared distance from invalid precision')
        if not np.any(delta):
            percentages = np.zeros_like(raw)
            squared_distance = 0.0
        elif squared_distance <= 0:
            raise ValueError('Nonzero deviation has nonpositive squared distance')
        else:
            percentages = 100.0 * raw / squared_distance
        # Signed terms can be negative or exceed 100; their sum is 100 for a
        # nonzero distance. Zero distance has no attribution and returns zeros.
        contributions = dict(zip(self.mpsv_components, percentages.tolist()))
        return squared_distance, dict(sorted(contributions.items(),
                                            key=lambda pair: abs(pair[1]), reverse=True))
