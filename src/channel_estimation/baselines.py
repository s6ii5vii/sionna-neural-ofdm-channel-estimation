"""classical channel-estimation baselines.

this module provides:

* ``grid_ls_estimate`` -- least-squares estimation with interpolation over a full
  sionna ofdm resource grid.
* ``grid_lmmse_estimate`` -- lmmse interpolation with covariances taken from the
  true or an assumed channel model.
* ``learned_grid_lmmse_estimate`` -- full-grid lmmse whose covariance is
  estimated from training channels instead of taken from the channel model.
* ``robust_tdl_covariances`` -- frequency covariance averaged over a delay-spread
  range, used by the robust lmmse baseline.
* ``fit_learned_covariance`` -- covariance of the true channels in a training
  set, including mixed or impaired training grids.

sionna is imported lazily, so the numpy parts are testable without the ml stack.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def fit_learned_covariance(channels: ArrayLike) -> NDArray[np.complex128]:
    """Estimate a flattened-grid covariance from training channel grids.

    ``channels`` may be shaped ``(samples, positions)`` or
    ``(samples, symbols, subcarriers)``. mixed-delay or otherwise impaired
    training grids are accepted; the covariance is simply the sample average of
    those realizations.
    """
    array = np.asarray(channels)
    if array.ndim == 3:
        array = array.reshape(array.shape[0], -1)
    return estimate_channel_covariance(array)


def estimate_channel_covariance(channels: ArrayLike) -> NDArray[np.complex128]:
    """Estimate the channel covariance matrix from realizations.

    ``channels`` must be shaped ``(num_samples, num_positions)``. returns the
    hermitian covariance ``R[a, b] = mean(h_a * conj(h_b))`` used by the learned
    lmmse baseline.
    """
    array = np.asarray(channels)
    if not np.iscomplexobj(array):
        raise ValueError("channels must be a complex-valued array.")
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("channels must have shape (num_samples, num_positions).")
    num_samples = array.shape[0]
    return np.asarray(array.T @ array.conj()) / num_samples


def learned_grid_lmmse_estimate(
    ls_grid: ArrayLike,
    channel_covariance: ArrayLike,
    pilot_mask: ArrayLike,
    noise_power: float,
) -> NDArray[np.complexfloating]:
    """Estimate a full grid from its pilots with a data-estimated covariance.

    ``ls_grid`` is an interpolated least-squares estimate shaped ``(batch,
    symbols, subcarriers)``; only its values at ``pilot_mask`` are used, where
    interpolation leaves the raw estimate ``h + n`` unchanged (unit-power
    pilots). ``channel_covariance`` covers the flattened grid, for example
    ``estimate_channel_covariance`` applied to the CNN's training targets, so
    this baseline sees the same data as the CNN and no channel-model knowledge.
    the estimate is ``h_hat = R_gp (R_pp + sigma^2 I)^-1 h_p``.
    """
    ls = np.asarray(ls_grid)
    mask = np.asarray(pilot_mask, dtype=bool)
    covariance = np.asarray(channel_covariance)
    if not np.isfinite(noise_power) or noise_power <= 0:
        raise ValueError("noise_power must be a positive finite value.")
    if ls.ndim != 3 or ls.shape[1:] != mask.shape:
        raise ValueError("ls_grid must have shape (batch, *pilot_mask.shape).")
    if covariance.shape != (mask.size, mask.size):
        raise ValueError("channel_covariance must cover the flattened grid.")
    pilots = mask.ravel()
    if not pilots.any():
        raise ValueError("pilot_mask must contain at least one pilot.")
    grid_pilot = covariance[:, pilots]
    regularized = grid_pilot[pilots] + noise_power * np.eye(int(pilots.sum()))
    # regularized is hermitian, so solving its transpose gives the weights.
    weight = np.linalg.solve(regularized.T, grid_pilot.T).T
    return np.asarray(ls[:, mask] @ weight.T).reshape(ls.shape)


def grid_ls_estimate(
    received_grid: Any,
    noise_power: float,
    resource_grid: Any,
    *,
    interpolation_type: str = "lin",
) -> NDArray[np.complexfloating]:
    """Least-squares estimation with interpolation over a sionna resource grid.

    wraps sionna's ``LSChannelEstimator`` to estimate the channel at every
    resource element from the pilot observations. ``received_grid`` must be the
    sionna-shaped received grid and ``resource_grid`` the matching
    ``ResourceGrid``. ``interpolation_type`` is ``"nn"`` (nearest) or ``"lin"``
    (linear). returns a numpy array.
    """
    if interpolation_type not in ("nn", "lin"):
        raise ValueError("interpolation_type must be 'nn' or 'lin'.")
    try:
        from sionna.phy.ofdm import LSChannelEstimator
    except ImportError as exc:  # pragma: no cover - requires ml stack
        raise ImportError(
            "sionna is required for grid least-squares estimation. install the "
            "'ml' extra."
        ) from exc

    from .sionna_ofdm import to_numpy

    estimator = LSChannelEstimator(
        resource_grid, interpolation_type=interpolation_type
    )
    h_hat, _err_var = estimator(received_grid, noise_power)
    return to_numpy(h_hat)


def _covariance_to_numpy(covariance: Any) -> NDArray[np.complex128]:
    """Convert a sionna covariance tensor or array to a numpy matrix."""
    if hasattr(covariance, "detach"):
        covariance = covariance.detach().cpu().numpy()
    return np.asarray(covariance)


def robust_delay_spread_grid(
    low_ns: float = 100.0,
    high_ns: float = 1500.0,
    step_ns: float = 100.0,
) -> NDArray[np.float64]:
    """Return the delay-spread grid averaged by the robust lmmse baseline."""
    if not (np.isfinite(low_ns) and np.isfinite(high_ns) and np.isfinite(step_ns)):
        raise ValueError("robust delay-spread bounds must be finite.")
    if low_ns <= 0 or high_ns < low_ns or step_ns <= 0:
        raise ValueError("robust delay-spread bounds must satisfy 0 < low <= high.")
    values = np.arange(low_ns, high_ns + 0.5 * step_ns, step_ns, dtype=np.float64)
    if values[-1] < high_ns:
        values = np.append(values, high_ns)
    return values


def robust_tdl_covariances(
    spec: Any,
    *,
    delay_spreads_ns: ArrayLike | None = None,
    channel_kind: str | None = None,
) -> tuple[Any, Any]:
    """Return time and frequency covariances for the robust lmmse baseline.

    the frequency covariance is the average of the tdl covariances over
    ``delay_spreads_ns`` (default 100 to 1500 ns in 100 ns steps). the time
    covariance uses the training doppler and the chosen profile, defaulting to
    tdl-a. the test delay spread is not used.
    """
    try:
        import torch
        import sionna.phy.ofdm as sionna_ofdm
    except ImportError as exc:  # pragma: no cover - requires ml stack
        raise ImportError("Sionna is required for robust LMMSE covariances.") from exc

    from .sionna_ofdm import _doppler_to_speed

    kind = str(channel_kind or "tdl-a")
    if not kind.startswith("tdl-"):
        raise ValueError("robust LMMSE interpolation currently requires a TDL channel.")
    model = kind.split("-")[-1].upper()
    delays = (
        robust_delay_spread_grid()
        if delay_spreads_ns is None
        else np.asarray(delay_spreads_ns, dtype=np.float64)
    )
    if delays.size == 0 or np.any(delays <= 0):
        raise ValueError("delay_spreads_ns must contain positive values.")

    frequency_terms = [
        _covariance_to_numpy(
            sionna_ofdm.tdl_freq_cov_mat(
                model,
                spec.subcarrier_spacing_hz,
                spec.num_subcarriers,
                float(delay_ns) * 1e-9,
                precision="single",
            )
        )
        for delay_ns in delays
    ]
    covariance_frequency = np.mean(np.stack(frequency_terms, axis=0), axis=0)
    speed = _doppler_to_speed(spec.max_doppler_hz, spec.carrier_frequency_hz)
    ofdm_symbol_duration = (
        spec.num_subcarriers + spec.cyclic_prefix_length
    ) / (spec.num_subcarriers * spec.subcarrier_spacing_hz)
    covariance_time = sionna_ofdm.tdl_time_cov_mat(
        model,
        speed,
        spec.carrier_frequency_hz,
        ofdm_symbol_duration,
        spec.num_ofdm_symbols,
        precision="single",
    )
    frequency_tensor = torch.as_tensor(covariance_frequency, dtype=covariance_time.dtype)
    return covariance_time, frequency_tensor


def grid_lmmse_estimate(
    received_grid: Any,
    noise_power: float,
    resource_grid: Any,
    spec: Any,
    *,
    order: str = "f-t",
    assumed_spec: Any | None = None,
    covariances: tuple[Any, Any] | None = None,
) -> NDArray[np.complexfloating]:
    """Estimate a TDL grid with covariance-informed LMMSE interpolation.

    The covariance matrices use the configured TDL model, delay spread,
    mobility, carrier frequency, and OFDM symbol duration. This is a
    model-informed benchmark and should be reported as such.

    ``assumed_spec`` (same grid, different channel statistics) builds the
    covariances from assumed rather than true channel statistics. That gives a
    mismatched LMMSE, which is closer to what a deployed receiver can actually
    know about its channel.

    ``covariances`` may supply a precomputed ``(time, frequency)`` pair, which
    is how the robust and oracle estimators reuse this interpolator.
    """
    if assumed_spec is not None:
        spec = assumed_spec
    if covariances is None and not str(spec.channel_kind).startswith("tdl-"):
        raise ValueError("Grid LMMSE interpolation currently requires a TDL channel.")
    try:
        sionna_ofdm = importlib.import_module("sionna.phy.ofdm")
    except ImportError as exc:  # pragma: no cover - requires ml stack
        raise ImportError("Sionna is required for grid LMMSE estimation.") from exc

    from .sionna_ofdm import _doppler_to_speed, to_numpy

    if covariances is None:
        model = str(spec.channel_kind).split("-")[-1].upper()
        speed = _doppler_to_speed(spec.max_doppler_hz, spec.carrier_frequency_hz)
        ofdm_symbol_duration = (
            spec.num_subcarriers + spec.cyclic_prefix_length
        ) / (spec.num_subcarriers * spec.subcarrier_spacing_hz)
        covariance_frequency = sionna_ofdm.tdl_freq_cov_mat(
            model,
            spec.subcarrier_spacing_hz,
            spec.num_subcarriers,
            spec.delay_spread_ns * 1e-9,
            precision="single",
        )
        covariance_time = sionna_ofdm.tdl_time_cov_mat(
            model,
            speed,
            spec.carrier_frequency_hz,
            ofdm_symbol_duration,
            spec.num_ofdm_symbols,
            precision="single",
        )
    else:
        covariance_time, covariance_frequency = covariances
    if hasattr(sionna_ofdm, "LMMSEChannelEstimator"):
        # sionna >= 2.1 replaced LMMSEInterpolator with a full estimator.
        estimator = sionna_ofdm.LMMSEChannelEstimator(
            resource_grid, covariance_time, covariance_frequency, order=order
        )
    else:
        interpolator = sionna_ofdm.LMMSEInterpolator(
            resource_grid.pilot_pattern,
            covariance_time,
            covariance_frequency,
            order=order,
        )
        estimator = sionna_ofdm.LSChannelEstimator(
            resource_grid, interpolator=interpolator
        )
    h_hat, _err_var = estimator(received_grid, noise_power)
    return to_numpy(h_hat)
