"""Multivariate monitoring: PCA T2 / Q, Isolation Forest, CUSUM drift, alert persistence."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class ResidualMonitor:
    """Scaler + PCA(T2, Q) + Isolation Forest fitted on out-of-fold healthy residuals."""

    def __init__(self, n_components=3, limit_quantile=0.99, contamination=0.05,
                 n_estimators=200, seed=42):
        self.n_components, self.limit_quantile = n_components, limit_quantile
        self.contamination, self.n_estimators, self.seed = contamination, n_estimators, seed

    def _stats(self, Z):
        s = self.pca_.transform(Z)
        t2 = np.sum(s ** 2 / self.pca_.explained_variance_, axis=1)
        q = np.sum((Z - self.pca_.inverse_transform(s)) ** 2, axis=1)
        return t2, q

    def fit(self, R: np.ndarray) -> ResidualMonitor:
        self.scaler_ = StandardScaler().fit(R)
        Z = self.scaler_.transform(R)
        self.pca_ = PCA(n_components=self.n_components, random_state=self.seed).fit(Z)
        t2, q = self._stats(Z)
        self.t2_limit_ = float(np.quantile(t2, self.limit_quantile))
        self.q_limit_ = float(np.quantile(q, self.limit_quantile))
        self.iforest_ = IsolationForest(n_estimators=self.n_estimators, contamination=self.contamination,
                                        random_state=self.seed).fit(Z)
        return self

    def transform(self, R: np.ndarray) -> dict:
        Z = self.scaler_.transform(R)
        t2, q = self._stats(Z)
        return {"Z": Z, "t2": t2, "q": q,
                "if_score": -self.iforest_.score_samples(Z),
                "if_flag": self.iforest_.predict(Z) == -1}


def cusum(z: np.ndarray, k: float = 0.5, h: float = 8.0, clip: float = 5.0, upper_only=None,
          cap_factor: float = 1.25) -> np.ndarray:
    """Two-sided tabular CUSUM per column (in sigma units).

    z is winsorised at +-clip and the statistic is capped at cap_factor*h, so it returns
    below h within a few jobs after a fault ends (no long alarm tail).
    """
    z = np.clip(np.asarray(z, float), -clip, clip)
    n, p = z.shape
    cap = cap_factor * h
    up = np.zeros(p, bool) if upper_only is None else np.asarray(upper_only, bool)
    sp, sn, out = np.zeros(p), np.zeros(p), np.zeros((n, p))
    for t in range(n):
        sp = np.minimum(np.maximum(0.0, sp + z[t] - k), cap)
        sn = np.minimum(np.maximum(0.0, sn - z[t] - k), cap)
        sn = np.where(up, 0.0, sn)
        out[t] = np.maximum(sp, sn)
    return out


def persist(raw, k: int, n: int) -> np.ndarray:
    """Causal k-of-n rule: alert at job t if >= k raw alarms among jobs t-n+1..t."""
    raw = np.asarray(raw, int)
    if k <= 1 and n <= 1:
        return raw.astype(bool)
    return np.convolve(raw, np.ones(n, int))[: len(raw)] >= k
