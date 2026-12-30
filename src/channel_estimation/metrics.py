"""Metrics used by channel-estimation experiments."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def normalized_mean_squared_error(
    reference: ArrayLike,
    estimate: ArrayLike,
    *,
    epsilon: float = 1e-12,
) -> float:
    """Return mean squared error normalized by reference signal power."""
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a positive finite value.")
    reference_array = np.asarray(reference)
    estimate_array = np.asarray(estimate)
    if reference_array.shape != estimate_array.shape:
        raise ValueError("reference and estimate must have equal shapes.")
    if reference_array.size == 0:
        raise ValueError("Metric inputs must not be empty.")

    denominator = float(np.mean(np.abs(reference_array) ** 2))
    if denominator <= epsilon:
        raise ValueError("Reference power is too small to compute NMSE.")
    numerator = float(np.mean(np.abs(reference_array - estimate_array) ** 2))
    return numerator / denominator
