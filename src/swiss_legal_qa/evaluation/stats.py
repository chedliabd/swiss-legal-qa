"""Small statistics helpers: bootstrap confidence intervals for per-group means."""
from __future__ import annotations

import numpy as np
import pandas as pd


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Return ``(mean, lo, hi)``: the mean and its percentile bootstrap (1-alpha) interval.

    NaNs are ignored (e.g. answers without any verifiable citation). With fewer than
    two valid values the interval collapses to the mean.
    """
    v = np.asarray([x for x in values if not pd.isna(x)], dtype=float)
    if v.size == 0:
        return (float("nan"),) * 3
    mean = float(v.mean())
    if v.size < 2:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    boots = rng.choice(v, size=(n_boot, v.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return mean, float(lo), float(hi)


def summarize_with_ci(df: pd.DataFrame, group_cols: list[str], value_cols: list[str], **kw) -> pd.DataFrame:
    """Per-group mean and 95% bootstrap CI for every value column (long format)."""
    rows = []
    for key, g in df.groupby(group_cols):
        key = key if isinstance(key, tuple) else (key,)
        for col in value_cols:
            mean, lo, hi = bootstrap_ci(g[col].to_numpy(), **kw)
            rows.append({**dict(zip(group_cols, key)), "metric": col, "n": int(g[col].notna().sum()),
                         "mean": mean, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def paired_diff_ci(a, b, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float, float]:
    """Compare two systems scored on the SAME cases: ``(mean(b - a), lo, hi, p_not_better)``.

    ``a`` and ``b`` are per-case values in the same order (e.g. hit@5 of the baseline and of a new retriever).
    The interval is a percentile bootstrap over cases; ``p_not_better`` is the share of bootstrap
    samples in which ``b`` is not better than ``a`` (a one-sided bootstrap p-value)."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, size=(n_boot, d.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(d.mean()), float(lo), float(hi), float((boots <= 0).mean())
