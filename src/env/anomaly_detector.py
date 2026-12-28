"""
EWMA z-score anomaly detector.

Tracks a running exponentially-weighted mean and variance of the KPI vector,
and outputs an aggregate anomaly score = how many std-devs the current KPIs
are from their recent baseline. General (fires on ANY deviation: overload,
floods, latency surges, instance failures) -> preserves partial observability;
the agent must do implicit fault diagnosis from the pattern, not a labelled flag.
"""
from __future__ import annotations
import numpy as np


class EWMAAnomalyDetector:
    def __init__(self, n_features: int, alpha: float = 0.1, warmup: int = 10):
        """
        alpha  : EWMA smoothing (higher = faster adaptation, shorter memory)
        warmup : steps before the score is considered reliable (returns 0 during warmup)
        """
        self.alpha = float(alpha)
        self.warmup = int(warmup)
        self.n = int(n_features)
        self.reset()

    def reset(self):
        self.mean = np.zeros(self.n)
        self.var = np.ones(self.n)      # start at unit variance to avoid div-by-zero
        self.count = 0

    def update(self, kpis: np.ndarray) -> float:
        """Feed the current KPI vector, return an aggregate anomaly score >= 0."""
        kpis = np.asarray(kpis, dtype=float)
        self.count += 1

        # z-score against current baseline (before updating it)
        std = np.sqrt(np.clip(self.var, 1e-8, None))
        z = np.abs(kpis - self.mean) / std
        score = float(np.mean(z))       # aggregate deviation across features

        # EWMA update of mean and variance
        diff = kpis - self.mean
        self.mean = self.mean + self.alpha * diff
        self.var = (1 - self.alpha) * (self.var + self.alpha * diff * diff)

        if self.count <= self.warmup:
            return 0.0                  # not reliable yet
        return score
