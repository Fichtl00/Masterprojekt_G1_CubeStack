from __future__ import annotations

import math
from statistics import NormalDist
from collections.abc import Iterable

import numpy as np


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson interval for a binomial success rate without SciPy."""
    if trials <= 0:
        return (float("nan"), float("nan"))
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between zero and trials")
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * trials)) / trials) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_mean_ci(
    values: Iterable[float],
    confidence: float = 0.95,
    samples: int = 5000,
    seed: int = 0,
) -> tuple[float, float]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"))
    if arr.size == 1:
        return (float(arr[0]), float(arr[0]))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, arr.size, size=(samples, arr.size))
    means = arr[indices].mean(axis=1)
    alpha = 1.0 - confidence
    return tuple(np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0]).tolist())


def paired_bootstrap_difference(
    baseline: Iterable[float],
    candidate: Iterable[float],
    confidence: float = 0.95,
    samples: int = 5000,
    seed: int = 0,
) -> dict[str, float]:
    a = np.asarray(list(baseline), dtype=float)
    b = np.asarray(list(candidate), dtype=float)
    if a.size != b.size or a.size == 0:
        raise ValueError("Paired comparisons require equally sized, non-empty arrays.")
    diff = b - a
    low, high = bootstrap_mean_ci(diff, confidence=confidence, samples=samples, seed=seed)
    return {"mean_difference": float(diff.mean()), "ci_low": low, "ci_high": high}
