"""Metrics used by channel-estimation experiments."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def bit_error_rate(reference_bits: ArrayLike, estimated_bits: ArrayLike) -> float:
    """Return the fraction of unequal binary values."""
    reference = np.asarray(reference_bits)
    estimated = np.asarray(estimated_bits)
    if reference.shape != estimated.shape:
        raise ValueError("reference_bits and estimated_bits must have equal shapes.")
    if reference.size == 0:
        raise ValueError("Bit arrays must not be empty.")
    if not np.all(np.isin(reference, (0, 1))) or not np.all(np.isin(estimated, (0, 1))):
        raise ValueError("BER inputs must contain only 0 and 1.")
    return float(np.mean(reference != estimated))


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
