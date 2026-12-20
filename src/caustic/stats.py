"""Statistical uncertainty quantification: cluster bootstrap, Student-t, Wilson CIs, and Holm-Bonferroni."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

# Exact two-sided 95% Student-t critical values for small df (df=1..10)
_T95_TABLE = {
    1: 12.706204736432095,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    6: 2.4469118487916806,
    7: 2.3646242510102993,
    8: 2.3060041350333704,
    9: 2.2621571627409915,
    10: 2.2281388519649385,
}
_Z95 = 1.959963984540054


def student_t_interval_95(values: list[float] | np.ndarray) -> dict[str, float | int | None]:
    """Compute sample mean, SD (ddof=1), and two-sided 95% Student-t CI across seeds."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        raise ValueError("values must be non-empty")
    mean = float(np.mean(arr))
    if n == 1:
        return {"n": 1, "mean": mean, "sd": None, "ci95_low": None, "ci95_high": None}
    sd = float(np.std(arr, ddof=1))
    df = n - 1
    if df not in _T95_TABLE:
        raise ValueError(f"Unsupported df={df}; add t critical value to _T95_TABLE")
    half = _T95_TABLE[df] * sd / math.sqrt(n)
    return {
        "n": int(n),
        "mean": mean,
        "sd": sd,
        "ci95_low": float(mean - half),
        "ci95_high": float(mean + half),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def wilson_interval_95(k: int, n: int) -> dict[str, float | int]:
    """Exact Wilson score 95% confidence interval for a binomial proportion k / n."""
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts k={k}, n={n}")
    p = k / n
    z2 = _Z95 * _Z95
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (_Z95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = 0.0 if k == 0 else float(max(0.0, center - half))
    hi = 1.0 if k == n else float(min(1.0, center + half))
    return {
        "k": int(k),
        "n": int(n),
        "prop": float(p),
        "ci95_low": lo,
        "ci95_high": hi,
        "half_width": float(half),
    }


def bootstrap_two_sided_pvalue(draws: np.ndarray, null_value: float = 0.0) -> float:
    """Two-sided bootstrap sign-proportion p-value with +1 continuity correction."""
    arr = np.asarray(draws, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    b = len(arr)
    if b == 0:
        return float("nan")
    p_le = (int(np.sum(arr <= null_value)) + 1) / float(b + 1)
    p_ge = (int(np.sum(arr >= null_value)) + 1) / float(b + 1)
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, p) in enumerate(items):
        if math.isnan(p):
            adjusted[key] = float("nan")
            continue
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adjusted[key] = float(running_max)
    return {k: adjusted[k] for k in p_values}


def paired_group_bootstrap(
    groups: np.ndarray,
    statistic_fn: Callable[[np.ndarray], float],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    null_value: float | None = None,
) -> dict[str, float]:
    """Cluster-bootstrap percentile 95% CI resampling entire simulated source groups."""
    grp = np.asarray(groups, dtype=np.int64)
    unique_g = np.unique(grp)
    g_to_idx = [np.flatnonzero(grp == g) for g in unique_g]
    n_g = len(g_to_idx)
    if n_g == 0:
        raise ValueError("groups must be non-empty")

    point = float(statistic_fn(np.arange(len(grp))))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_to_idx[c] for c in chosen])
        draws[b] = float(statistic_fn(idx))

    valid = draws[np.isfinite(draws)]
    lo, hi = np.percentile(valid, [2.5, 97.5])
    out: dict[str, float] = {
        "point": point,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "boot_sd": float(np.std(valid, ddof=1)),
        "n_groups": int(n_g),
        "n_boot": int(n_boot),
        "n_valid_boot": int(len(valid)),
    }
    if null_value is not None:
        out["null_value"] = float(null_value)
        out["p_raw_two_sided"] = bootstrap_two_sided_pvalue(valid, null_value=null_value)
    return out
