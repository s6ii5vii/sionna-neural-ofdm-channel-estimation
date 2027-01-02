"""sionna-based ofdm resource-grid simulation for channel estimation.

this module builds a realistic ofdm link using nvidia sionna's phy layer: an
ofdm resource grid with embedded pilot symbols, a 3gpp tdl (or rayleigh block
fading) channel, and awgn. it produces supervised ``(received-grid,
true-channel)`` pairs used to train and evaluate channel estimators over a full
resource grid rather than at isolated pilot locations.

design notes
------------
* sionna (which uses PyTorch in 2.x) is imported lazily inside each function so
  the numpy-only baseline, metrics, dataset-split, and config code remain
  importable and testable without the heavy ml stack installed.
* the symbol names used here target the ``sionna.phy`` layout of sionna 2.x.
* all public helpers return plain numpy arrays with the single-antenna
  transmit/receive dimensions squeezed out, so downstream code sees channel and
  observation grids shaped ``(batch, num-ofdm-symbols, num-subcarriers)``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

_VALID_CHANNEL_KINDS = ("tdl-a", "tdl-b", "tdl-c", "tdl-d", "tdl-e", "rayleigh")
_VALID_CHANNEL_PATHS = ("frequency", "time")
# tdl-a/b/c longest normalized tap is below 10; 12 leaves a margin for the
# discrete-time sinc tails used by the time-domain channel.
_TIME_PATH_DELAY_FACTOR = 12.0


@dataclass(frozen=True)
class GridSpec:
    """Immutable description of the ofdm resource grid and channel.

    the fields mirror the ``experiment`` block of an experiment config so a
    single spec can be built from yaml and threaded through simulation,
    estimation, and evaluation without re-reading the config each time.
    """

    num_subcarriers: int
    num_ofdm_symbols: int
    pilot_ofdm_symbol_indices: tuple[int, ...]
    channel_kind: str = "tdl-a"
    delay_spread_ns: float = 100.0
    max_doppler_hz: float = 0.0
    carrier_frequency_hz: float = 3.5e9
    subcarrier_spacing_hz: float = 30e3
    cyclic_prefix_length: int = 6
    num_bits_per_symbol: int = 2
    pilot_subcarrier_spacing: int = 1
    channel_path: str = "frequency"
    cfo_normalized: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.num_subcarriers, int) or self.num_subcarriers <= 0:
            raise ValueError("num_subcarriers must be a positive integer.")
        if not isinstance(self.num_ofdm_symbols, int) or self.num_ofdm_symbols <= 0:
            raise ValueError("num_ofdm_symbols must be a positive integer.")
        if not self.pilot_ofdm_symbol_indices:
            raise ValueError("pilot_ofdm_symbol_indices must not be empty.")
        if any(
            not isinstance(index, int) or not 0 <= index < self.num_ofdm_symbols
            for index in self.pilot_ofdm_symbol_indices
        ):
            raise ValueError(
                "every pilot symbol index must be an integer within the grid."
            )
        if self.channel_kind not in _VALID_CHANNEL_KINDS:
            raise ValueError(f"channel_kind must be one of {_VALID_CHANNEL_KINDS}.")
        if not np.isfinite(self.delay_spread_ns) or self.delay_spread_ns <= 0:
            raise ValueError("delay_spread_ns must be a positive finite value.")
        if not np.isfinite(self.max_doppler_hz) or self.max_doppler_hz < 0:
            raise ValueError("max_doppler_hz must be a non-negative finite value.")
        if (
            not isinstance(self.pilot_subcarrier_spacing, int)
            or isinstance(self.pilot_subcarrier_spacing, bool)
            or not 1 <= self.pilot_subcarrier_spacing <= self.num_subcarriers
        ):
            raise ValueError(
                "pilot_subcarrier_spacing must be an integer between 1 and "
                "num_subcarriers."
            )
        if (
            not isinstance(self.cyclic_prefix_length, int)
            or isinstance(self.cyclic_prefix_length, bool)
            or self.cyclic_prefix_length < 0
            or self.cyclic_prefix_length > self.num_subcarriers
        ):
            raise ValueError(
                "cyclic_prefix_length must be an integer between 0 and "
                "num_subcarriers."
            )
        if self.channel_path not in _VALID_CHANNEL_PATHS:
            raise ValueError(f"channel_path must be one of {_VALID_CHANNEL_PATHS}.")
        if not np.isfinite(self.cfo_normalized):
            raise ValueError("cfo_normalized must be a finite value.")
        if self.channel_path == "frequency" and self.cfo_normalized != 0.0:
            raise ValueError(
                "a non-zero carrier-frequency offset needs the time-domain "
                "channel path."
            )

    @classmethod
    def from_experiment(cls, experiment: Mapping[str, Any]) -> "GridSpec":
        """Build a spec from a validated grid ``experiment`` config mapping."""
        return cls(
            num_subcarriers=int(experiment["num-subcarriers"]),
            num_ofdm_symbols=int(experiment["num-ofdm-symbols"]),
            pilot_ofdm_symbol_indices=tuple(experiment["pilot-ofdm-symbol-indices"]),
            channel_kind=str(experiment.get("channel-model", "tdl-a")),
            delay_spread_ns=float(experiment.get("delay-spread-ns", 100.0)),
            max_doppler_hz=float(experiment.get("max-doppler-hz", 0.0)),
            pilot_subcarrier_spacing=int(experiment.get("pilot-subcarrier-spacing", 1)),
            cyclic_prefix_length=int(experiment.get("cyclic-prefix-length", 6)),
            channel_path=str(experiment.get("channel-path", "frequency")),
            cfo_normalized=float(experiment.get("cfo-normalized", 0.0)),
        )


def assumed_channel_spec(spec: GridSpec, assumed: Mapping[str, Any]) -> GridSpec:
    """Return ``spec`` with the channel statistics replaced by ``assumed``.

    the grid geometry (subcarriers, symbols, pilots) is kept, only the channel
    model, delay spread, and doppler change. this is used to build an lmmse
    estimator whose covariance assumptions deliberately differ from the channel
    that generated the data, which is the realistic deployment situation.
    """
    return replace(
        spec,
        channel_kind=str(assumed.get("channel-model", spec.channel_kind)),
        delay_spread_ns=float(assumed.get("delay-spread-ns", spec.delay_spread_ns)),
        max_doppler_hz=float(assumed.get("max-doppler-hz", spec.max_doppler_hz)),
    )


def sparse_pilot_mask(
    num_ofdm_symbols: int,
    num_subcarriers: int,
    pilot_ofdm_symbol_indices: tuple[int, ...],
    subcarrier_spacing: int,
) -> NDArray[np.bool_]:
    """Return a ``(num_ofdm_symbols, num_subcarriers)`` pilot mask.

    pilots sit on every ``subcarrier_spacing``-th subcarrier (starting at
    subcarrier 0) of each pilot ofdm symbol. the last subcarrier is always a
    pilot as well so that linear interpolation never has to extrapolate at the
    band edge. all other resource elements carry data.
    """
    if subcarrier_spacing < 1:
        raise ValueError("subcarrier_spacing must be at least 1.")
    mask = np.zeros((num_ofdm_symbols, num_subcarriers), dtype=bool)
    columns = np.arange(0, num_subcarriers, subcarrier_spacing)
    columns = np.union1d(columns, [num_subcarriers - 1])
    for symbol in pilot_ofdm_symbol_indices:
        mask[symbol, columns] = True
    return mask


def qpsk_pilot_values(num_pilots: int, seed: int = 0) -> NDArray[np.complex64]:
    """Return deterministic unit-power qpsk pilot symbols."""
    if num_pilots <= 0:
        raise ValueError("num_pilots must be positive.")
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=(num_pilots, 2))
    symbols = ((1 - 2 * bits[:, 0]) + 1j * (1 - 2 * bits[:, 1])) / np.sqrt(2.0)
    return symbols.astype(np.complex64)


def build_resource_grid(spec: GridSpec) -> Any:
    """Build a sionna ``ResourceGrid`` for the configured pilot layout.

    with ``pilot_subcarrier_spacing == 1`` this is sionna's kronecker pattern
    (every subcarrier of each pilot symbol), which keeps the v1 experiments
    unchanged. a larger spacing uses a custom pattern with pilots on every
    n-th subcarrier only, so the estimator must interpolate across frequency.
    """
    try:
        from sionna.phy.ofdm import PilotPattern, ResourceGrid
    except ImportError as exc:  # pragma: no cover - requires ml stack
        raise ImportError(
            "sionna is required for resource-grid simulation. install the project "
            "with the 'ml' extra."
        ) from exc

    common = dict(
        num_ofdm_symbols=spec.num_ofdm_symbols,
        fft_size=spec.num_subcarriers,
        subcarrier_spacing=spec.subcarrier_spacing_hz,
        num_tx=1,
        num_streams_per_tx=1,
        cyclic_prefix_length=spec.cyclic_prefix_length,
    )
    if spec.pilot_subcarrier_spacing == 1:
        return ResourceGrid(
            **common,
            pilot_pattern="kronecker",
            pilot_ofdm_symbol_indices=list(spec.pilot_ofdm_symbol_indices),
        )

    mask = sparse_pilot_mask(
        spec.num_ofdm_symbols,
        spec.num_subcarriers,
        spec.pilot_ofdm_symbol_indices,
        spec.pilot_subcarrier_spacing,
    )
    pilots = qpsk_pilot_values(int(mask.sum()))
    # sionna expects [num_tx, num_streams_per_tx, ...] leading dimensions.
    pattern = PilotPattern(mask[np.newaxis, np.newaxis], pilots[np.newaxis, np.newaxis])
    return ResourceGrid(**common, pilot_pattern=pattern)


def build_channel_model(spec: GridSpec) -> Any:
    """Build a 3gpp tdl or rayleigh block-fading channel model."""
    if spec.channel_kind == "rayleigh":
        try:
            from sionna.phy.channel import RayleighBlockFading
        except ImportError as exc:  # pragma: no cover - requires ml stack
            raise ImportError("sionna is required for channel modelling.") from exc
        return RayleighBlockFading(num_rx=1, num_rx_ant=1, num_tx=1, num_tx_ant=1)

    try:
        from sionna.phy.channel.tr38901 import TDL
    except ImportError as exc:  # pragma: no cover - requires ml stack
        raise ImportError("sionna is required for channel modelling.") from exc

    model_letter = spec.channel_kind.split("-")[-1].upper()
    # a fixed speed (min == max) keeps the simulated doppler consistent with the
    # time covariance used by the lmmse baseline, which assumes that speed.
    speed = _doppler_to_speed(spec.max_doppler_hz, spec.carrier_frequency_hz)
    return TDL(
        model=model_letter,
        delay_spread=spec.delay_spread_ns * 1e-9,
        carrier_frequency=spec.carrier_frequency_hz,
        min_speed=speed,
        max_speed=speed,
        num_rx_ant=1,
        num_tx_ant=1,
    )


def _doppler_to_speed(max_doppler_hz: float, carrier_frequency_hz: float) -> float:
    """Convert a maximum doppler shift in hz to a user speed in m/s."""
    speed_of_light = 299_792_458.0
    if max_doppler_hz <= 0:
        return 0.0
    return float(max_doppler_hz * speed_of_light / carrier_frequency_hz)


def _maximum_delay_spread_s(spec: GridSpec) -> float:
    """Return a conservative maximum delay used by the time-domain channel."""
    return _TIME_PATH_DELAY_FACTOR * float(spec.delay_spread_ns) * 1e-9


def apply_cfo_time(
    waveform: Any,
    cfo_normalized: float,
    num_subcarriers: int,
) -> Any:
    """Apply a carrier-frequency offset to a time-domain ofdm waveform.

    ``cfo_normalized`` is the offset as a fraction of subcarrier spacing. the
    phase of sample ``n`` is rotated by ``2 pi cfo n / n_fft``. a zero offset
    returns the input unchanged.
    """
    if not np.isfinite(cfo_normalized):
        raise ValueError("cfo_normalized must be a finite value.")
    if cfo_normalized == 0.0:
        return waveform
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - requires ml stack
        raise ImportError("pytorch is required to apply a carrier-frequency offset.") from exc

    n = torch.arange(waveform.shape[-1], device=waveform.device, dtype=waveform.real.dtype)
    phase = torch.exp(1j * 2.0 * np.pi * float(cfo_normalized) * n / float(num_subcarriers))
    return waveform * phase.to(dtype=waveform.dtype)


def _simulate_frequency_path(
    spec: GridSpec,
    snr_db: float,
    *,
    batch_size: int,
    resource_grid: Any,
    channel_model: Any,
) -> tuple[Any, Any, float]:
    """Apply the channel in the frequency domain, matching the v1/v2 path."""
    from sionna.phy.channel import ApplyOFDMChannel, GenerateOFDMChannel
    from sionna.phy.mapping import QAMSource
    from sionna.phy.ofdm import ResourceGridMapper

    qam_source = QAMSource(spec.num_bits_per_symbol)
    rg_mapper = ResourceGridMapper(resource_grid)
    generate_channel = GenerateOFDMChannel(channel_model, resource_grid)
    apply_channel = ApplyOFDMChannel(add_awgn=True)

    data = qam_source([batch_size, 1, 1, resource_grid.num_data_symbols])
    x_rg = rg_mapper(data)
    h_freq = generate_channel(batch_size)
    no = 10.0 ** (-float(snr_db) / 10.0)
    y = apply_channel(x_rg, h_freq, no)
    return y, h_freq, float(no)


def _simulate_time_path(
    spec: GridSpec,
    snr_db: float,
    *,
    batch_size: int,
    resource_grid: Any,
    channel_model: Any,
    compensate_cfo: bool,
) -> tuple[Any, Any, float]:
    """Modulate, apply a time-domain channel, optionally add cfo, then demodulate.

    unlike the frequency-domain path, paths longer than the cyclic prefix cause
    inter-symbol interference. the returned ``h_freq`` is the discrete-time
    channel frequency response, which remains the estimation target.
    """
    from sionna.phy.channel import TimeChannel, time_lag_discrete_time_channel, time_to_ofdm_channel
    from sionna.phy.mapping import QAMSource
    from sionna.phy.ofdm import OFDMDemodulator, OFDMModulator, ResourceGridMapper

    qam_source = QAMSource(spec.num_bits_per_symbol)
    rg_mapper = ResourceGridMapper(resource_grid)
    data = qam_source([batch_size, 1, 1, resource_grid.num_data_symbols])
    x_rg = rg_mapper(data)

    max_delay = _maximum_delay_spread_s(spec)
    bandwidth = float(resource_grid.bandwidth)
    l_min, l_max = time_lag_discrete_time_channel(bandwidth, max_delay)
    channel = TimeChannel(
        channel_model,
        bandwidth,
        int(resource_grid.num_time_samples),
        maximum_delay_spread=max_delay,
        l_min=int(l_min),
        l_max=int(l_max),
        return_channel=True,
    )
    modulator = OFDMModulator(spec.cyclic_prefix_length)
    demodulator = OFDMDemodulator(
        spec.num_subcarriers, int(l_min), spec.cyclic_prefix_length
    )

    no = 10.0 ** (-float(snr_db) / 10.0)
    y_time, h_time = channel(modulator(x_rg), no)
    y_time = apply_cfo_time(y_time, spec.cfo_normalized, spec.num_subcarriers)
    if compensate_cfo and spec.cfo_normalized != 0.0:
        y_time = apply_cfo_time(y_time, -spec.cfo_normalized, spec.num_subcarriers)
    y = demodulator(y_time)
    h_freq = time_to_ofdm_channel(h_time, resource_grid, int(l_min))
    return y, h_freq, float(no)


def simulate_grid_tensors(
    spec: GridSpec,
    snr_db: float,
    *,
    batch_size: int,
    seed: int,
    compensate_cfo: bool = False,
) -> tuple[Any, Any, float, Any]:
    """Simulate one batch and return the raw sionna tensors and resource grid.

    returns ``(y, h_freq, no, resource_grid)`` where ``y`` and ``h_freq`` keep
    their native sionna shapes so they can be fed to ``LSChannelEstimator``.
    random qam data occupies the non-pilot resource elements so the observation
    is a realistic mixed data/pilot grid.

    the default ``channel_path='frequency'`` and ``cfo_normalized=0`` keep the
    v1/v2 simulation unchanged. ``compensate_cfo=True`` is used only by the
    cfo-aware oracle, which is allowed to know the offset.
    """
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    try:
        from sionna.phy import config
    except ImportError as exc:  # pragma: no cover - requires ml stack
        raise ImportError(
            "sionna is required for simulation. install the 'ml' extra."
        ) from exc

    # sionna 2.x seeds python, numpy, and torch generators from this one value.
    config.seed = seed

    resource_grid = build_resource_grid(spec)
    channel_model = build_channel_model(spec)
    if spec.channel_path == "time" or spec.cfo_normalized != 0.0:
        y, h_freq, no = _simulate_time_path(
            spec,
            snr_db,
            batch_size=batch_size,
            resource_grid=resource_grid,
            channel_model=channel_model,
            compensate_cfo=compensate_cfo,
        )
    else:
        y, h_freq, no = _simulate_frequency_path(
            spec,
            snr_db,
            batch_size=batch_size,
            resource_grid=resource_grid,
            channel_model=channel_model,
        )
    return y, h_freq, no, resource_grid


def simulate_grid(
    spec: GridSpec,
    snr_db: float,
    *,
    batch_size: int,
    seed: int,
    compensate_cfo: bool = False,
) -> tuple[NDArray[np.complexfloating], NDArray[np.complexfloating], float]:
    """Simulate one batch of received grids and matching true channels.

    returns ``(y, h_true, no)`` where ``y`` and ``h_true`` are complex arrays of
    shape ``(batch, num-ofdm-symbols, num-subcarriers)`` and ``no`` is the linear
    noise power used for the awgn.
    """
    y, h_freq, no, _resource_grid = simulate_grid_tensors(
        spec,
        snr_db,
        batch_size=batch_size,
        seed=seed,
        compensate_cfo=compensate_cfo,
    )
    return squeeze_grid(y), squeeze_grid(h_freq), no


def to_numpy(tensor: Any) -> NDArray[Any]:
    """Convert a torch tensor (or array-like) to a detached numpy array.

    sionna 2.x returns torch tensors that may carry gradients or live on a gpu,
    so they must be detached and moved to the cpu before ``numpy()``.
    """
    if hasattr(tensor, "detach"):
        return tensor.detach().cpu().numpy()
    return np.asarray(tensor)


def squeeze_grid(tensor: Any) -> NDArray[np.complexfloating]:
    """Reduce a single-antenna sionna grid tensor to ``(batch, symbols, sc)``.

    sionna returns received grids shaped
    ``(batch, num-rx, num-rx-ant, num-ofdm-symbols, fft-size)`` and channels
    shaped ``(batch, num-rx, num-rx-ant, num-tx, num-tx-ant, num-ofdm-symbols,
    fft-size)``. with a single antenna on each side every leading pair collapses
    to one, leaving the batch and the two grid axes.
    """
    array = to_numpy(tensor)
    if array.ndim < 3:
        raise ValueError("expected a sionna grid tensor with at least three axes.")
    batch = array.shape[0]
    grid = array.shape[-2:]
    return array.reshape((batch, *grid))
