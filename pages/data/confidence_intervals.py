"""Confidence interval methods shared by plots and exports."""

import numpy as np
import pandas as pd
from scipy.stats import t

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261218
CI_METHODS = {
    "normal": "Normal approximation (default)",
    "bootstrap": "Participant bootstrap (2,000 resamples)",
    "t": "Student's t",
}


def ci_options():
    return [{"value": key, "label": label} for key, label in CI_METHODS.items()]


def confidence_interval(values, method="normal"):
    """Return a 95% interval for independent participant values."""
    if method not in CI_METHODS:
        raise ValueError(f"Unknown confidence interval method: {method!r}")
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 2:
        return np.nan, np.nan
    mean = values.mean()
    if method == "bootstrap":
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        distinct, counts = np.unique(values, return_counts=True)
        samples = rng.multinomial(n, counts / n, size=BOOTSTRAP_RESAMPLES)
        estimates = samples @ distinct / n
        return tuple(np.percentile(estimates, [2.5, 97.5]))
    critical = 1.96 if method == "normal" else t.ppf(0.975, n - 1)
    margin = critical * values.std(ddof=1) / np.sqrt(n)
    return mean - margin, mean + margin


def grouped_confidence_intervals(df, group_columns, value_column, method):
    """Compute intervals per group from its participant-level values."""
    results = []
    for keys, group in df.groupby(group_columns, observed=True, dropna=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        lower, upper = confidence_interval(group[value_column], method)
        results.append((*keys, lower, upper))
    return pd.DataFrame(results, columns=[*group_columns, "lower_ci", "upper_ci"])


def participant_average_bootstrap(group):
    """Bootstrap participant rows, recomputing the equally item-weighted mean."""
    values = group.pivot(index="InformantID", columns="Item", values="NumericValue").to_numpy(dtype=float)
    values = values[np.isfinite(values).any(axis=1)]
    if len(values) < 2:
        return np.nan, np.nan
    valid = np.isfinite(values)
    sums = np.where(valid, values, 0)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    estimates = np.empty(BOOTSTRAP_RESAMPLES)
    for start in range(0, BOOTSTRAP_RESAMPLES, 100):
        size = min(100, BOOTSTRAP_RESAMPLES - start)
        indices = rng.integers(0, len(values), size=(size, len(values)))
        counts = np.zeros((size, len(values)), dtype=int)
        np.add.at(counts, (np.arange(size)[:, None], indices), 1)
        denominators = counts @ valid.astype(int)
        numerators = counts @ sums
        item_means = np.divide(numerators, denominators, out=np.full_like(numerators, np.nan), where=denominators > 0)
        estimates[start:start + size] = np.nansum(item_means, axis=1) / np.isfinite(item_means).sum(axis=1)
    finite = estimates[np.isfinite(estimates)]
    if len(finite) != BOOTSTRAP_RESAMPLES:
        return np.nan, np.nan
    return tuple(np.percentile(finite, [2.5, 97.5]))
