"""
Statistical analysis for RL comparisons, following Henderson 2018 & Colas 2019:
  - Welch's t-test (unequal variances) as the parametric comparison
  - bootstrap confidence intervals
  - effect size (Cohen's d) — report alongside p-values, never p alone
  - multiple-comparison correction (Holm / Bonferroni)
"""
from __future__ import annotations
from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy import stats


def welch_ttest(a: Sequence[float], b: Sequence[float]) -> Dict:
    """Welch's t-test (does NOT assume equal variance)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return {"t": float(t), "p": float(p),
            "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "diff": float(a.mean() - b.mean())}


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """Cohen's d effect size with pooled std."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / max(na + nb - 2, 1))
    if sp < 1e-12:
        return 0.0
    return float((a.mean() - b.mean()) / sp)


def bootstrap_ci(x: Sequence[float], n_boot: int = 10_000, ci: float = 0.95,
                 rng_seed: int = 0) -> Tuple[float, float, float]:
    """Bootstrap CI for the mean. Returns (mean, lo, hi)."""
    x = np.asarray(x, float)
    rng = np.random.RandomState(rng_seed)
    boots = np.array([rng.choice(x, size=len(x), replace=True).mean() for _ in range(n_boot)])
    lo = np.percentile(boots, 100 * (1 - ci) / 2)
    hi = np.percentile(boots, 100 * (1 - (1 - ci) / 2))
    return float(x.mean()), float(lo), float(hi)


def bootstrap_diff_ci(a: Sequence[float], b: Sequence[float], n_boot: int = 10_000,
                      ci: float = 0.95, rng_seed: int = 0) -> Dict:
    """Bootstrap CI for the difference of means (a - b)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    rng = np.random.RandomState(rng_seed)
    diffs = np.array([rng.choice(a, len(a), replace=True).mean()
                      - rng.choice(b, len(b), replace=True).mean() for _ in range(n_boot)])
    lo = np.percentile(diffs, 100 * (1 - ci) / 2)
    hi = np.percentile(diffs, 100 * (1 - (1 - ci) / 2))
    return {"diff": float(a.mean() - b.mean()), "lo": float(lo), "hi": float(hi),
            "significant": bool(lo > 0 or hi < 0)}


def holm_correction(pvals: List[float]) -> List[float]:
    """Holm-Bonferroni step-down correction. Returns adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        prev = max(prev, val)
        adj[idx] = min(prev, 1.0)
    return adj.tolist()


def compare(a: Sequence[float], b: Sequence[float], name_a="A", name_b="B",
            rng_seed: int = 0) -> Dict:
    """Full comparison: Welch t, Cohen's d, bootstrap CIs. The standard bundle."""
    w = welch_ttest(a, b)
    d = cohens_d(a, b)
    ma, la, ha = bootstrap_ci(a, rng_seed=rng_seed)
    mb, lb, hb = bootstrap_ci(b, rng_seed=rng_seed)
    diff = bootstrap_diff_ci(a, b, rng_seed=rng_seed)
    return {
        "name_a": name_a, "name_b": name_b, "n_a": len(a), "n_b": len(b),
        "mean_a": ma, "ci_a": (la, ha), "mean_b": mb, "ci_b": (lb, hb),
        "welch_t": w["t"], "welch_p": w["p"], "cohens_d": d,
        "diff": diff["diff"], "diff_ci": (diff["lo"], diff["hi"]),
        "significant": diff["significant"],
    }


def paired_ttest(a, b):
    """Paired t-test on matched observations (a[i], b[i] from the same run).
    Correct when comparing two methods on the SAME operator+seed conditions."""
    from scipy import stats
    a = np.asarray(a, float); b = np.asarray(b, float)
    diffs = a - b
    t, p = stats.ttest_rel(a, b)
    return {"t": float(t), "p": float(p), "mean_diff": float(diffs.mean()),
            "n": len(a)}


def paired_cohens_d(a, b):
    """Cohen's d for paired data (d_z): mean difference / std of differences."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 1e-12 else 0.0


def paired_bootstrap_ci(a, b, n_boot=10000, ci=0.95, rng_seed=0):
    """Bootstrap CI for the mean paired difference (a - b)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    diffs = a - b
    rng = np.random.RandomState(rng_seed)
    boots = np.array([rng.choice(diffs, len(diffs), replace=True).mean() for _ in range(n_boot)])
    lo = np.percentile(boots, 100*(1-ci)/2); hi = np.percentile(boots, 100*(1-(1-ci)/2))
    return float(diffs.mean()), float(lo), float(hi)
