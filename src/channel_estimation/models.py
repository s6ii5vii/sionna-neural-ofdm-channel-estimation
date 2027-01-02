"""Lightweight neural estimator model definition (PyTorch).

``build_grid_estimator`` builds a deliberately small convolutional network that maps
an ofdm resource grid ``(num_ofdm_symbols, num_subcarriers, 2)`` to a full-grid
channel estimate of the same shape. the trailing real/imaginary axis matches the
numpy ``.npz`` datasets; the channels-first permutation that PyTorch convolutions
expect happens inside the module. torch is imported lazily so the metrics, dataset,
and config code stay usable without the ml stack.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any


def _validate_common(dropout_rate: float) -> None:
    if (
        not isinstance(dropout_rate, Real)
        or isinstance(dropout_rate, bool)
        or not math.isfinite(dropout_rate)
        or not 0 <= dropout_rate < 1
    ):
        raise ValueError("dropout_rate must be in [0, 1).")


def _import_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for the neural estimator. Install the project "
            "with the 'ml' extra."
        ) from exc
    return torch


def build_grid_estimator(
    num_ofdm_symbols: int,
    num_subcarriers: int,
    *,
    filters: int = 16,
    num_layers: int = 3,
    dropout_rate: float = 0.0,
    dilations: tuple[int, ...] | list[int] | None = None,
    residual: bool = False,
    snr_input: bool = False,
) -> Any:
    """Build a deliberately small convolutional estimator over a resource grid.

    returns a ``torch.nn.Module`` mapping a received grid
    ``(batch, num_ofdm_symbols, num_subcarriers, 2)`` to a full-grid channel
    estimate of the same shape. a stack of ``same``-padded convolutions with no
    downsampling preserves the time-frequency resolution while letting the model
    interpolate the channel across non-pilot resource elements. ``filters`` is
    the per-layer width and the primary knob for a parameter-count budget.

    optional extensions (all off by default, which reproduces the v1 model):

    * ``dilations`` -- one dilation rate per hidden layer. dilated 3x3
      convolutions widen the receptive field (e.g. ``(1, 2, 4, 8)`` sees 33x33
      resource elements instead of 9x9) without adding parameters.
    * ``residual`` -- predict a correction that is added to the input grid. this
      only makes sense when the input is already a channel estimate (``ls-*``
      input sources); the model then starts from the LS estimate.
    * ``snr_input`` -- append a constant plane holding ``snr_db / 10`` as an
      extra input channel. ``forward`` then requires an ``snr_db`` tensor of
      shape ``(batch,)``.

    this is an experimental baseline, not a claim of novelty or state-of-the-art
    performance.
    """
    if (
        not isinstance(num_ofdm_symbols, int)
        or isinstance(num_ofdm_symbols, bool)
        or num_ofdm_symbols <= 0
        or not isinstance(num_subcarriers, int)
        or isinstance(num_subcarriers, bool)
        or num_subcarriers <= 0
        or not isinstance(filters, int)
        or isinstance(filters, bool)
        or filters <= 0
        or not isinstance(num_layers, int)
        or isinstance(num_layers, bool)
        or num_layers <= 0
    ):
        raise ValueError(
            "num_ofdm_symbols, num_subcarriers, filters, and num_layers must be "
            "positive integers."
        )
    _validate_common(dropout_rate)
    layer_dilations = _validate_dilations(dilations, num_layers)

    torch = _import_torch()
    nn = torch.nn

    class GridEstimator(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.residual = bool(residual)
            self.snr_input = bool(snr_input)
            layers: list[Any] = []
            in_channels = 3 if self.snr_input else 2
            for dilation in layer_dilations:
                layers.append(
                    nn.Conv2d(
                        in_channels,
                        filters,
                        kernel_size=3,
                        padding=dilation,
                        dilation=dilation,
                    )
                )
                layers.append(nn.ReLU())
                if dropout_rate:
                    layers.append(nn.Dropout(dropout_rate))
                in_channels = filters
            layers.append(nn.Conv2d(in_channels, 2, kernel_size=3, padding=1))
            self.net = nn.Sequential(*layers)

        def forward(self, x: Any, snr_db: Any | None = None) -> Any:
            # x: (batch, symbols, subcarriers, 2)
            features = x.permute(0, 3, 1, 2)  # -> (batch, 2, symbols, subcarriers)
            if self.snr_input:
                if snr_db is None:
                    raise ValueError("This model was built with snr_input=True.")
                plane = (snr_db.to(features.dtype) / 10.0).reshape(-1, 1, 1, 1)
                plane = plane.expand(-1, 1, *features.shape[2:])
                features = torch.cat((features, plane), dim=1)
            y = self.net(features).permute(0, 2, 3, 1)
            return x + y if self.residual else y

    return GridEstimator()


def _validate_dilations(
    dilations: tuple[int, ...] | list[int] | None, num_layers: int
) -> tuple[int, ...]:
    if dilations is None:
        return (1,) * num_layers
    values = tuple(dilations)
    if len(values) != num_layers:
        raise ValueError("dilations must provide one value per hidden layer.")
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value <= 0
        for value in values
    ):
        raise ValueError("dilations must be positive integers.")
    return values


def count_parameters(model: Any) -> int:
    """Return the number of trainable parameters in a torch module."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def build_hybrid_estimator(
    num_ofdm_symbols: int,
    num_subcarriers: int,
    *,
    filters: int = 32,
    num_layers: int = 4,
    dropout_rate: float = 0.0,
    dilations: tuple[int, ...] | list[int] | None = None,
    snr_input: bool = True,
    zero_init_output: bool = True,
) -> Any:
    """Build a residual CNN that corrects a robust lmmse estimate.

    the network sees the robust estimate, the ls-lin estimate, and optionally
    an snr plane. it predicts a correction that is added to the robust estimate.
    with ``zero_init_output`` the last convolution starts at zero, so the
    untrained model equals robust lmmse.
    """
    if (
        not isinstance(num_ofdm_symbols, int)
        or isinstance(num_ofdm_symbols, bool)
        or num_ofdm_symbols <= 0
        or not isinstance(num_subcarriers, int)
        or isinstance(num_subcarriers, bool)
        or num_subcarriers <= 0
        or not isinstance(filters, int)
        or isinstance(filters, bool)
        or filters <= 0
        or not isinstance(num_layers, int)
        or isinstance(num_layers, bool)
        or num_layers <= 0
    ):
        raise ValueError(
            "num_ofdm_symbols, num_subcarriers, filters, and num_layers must be "
            "positive integers."
        )
    _validate_common(dropout_rate)
    layer_dilations = _validate_dilations(dilations, num_layers)
    torch = _import_torch()
    nn = torch.nn

    class HybridEstimator(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.snr_input = bool(snr_input)
            self.zero_init_output = bool(zero_init_output)
            layers: list[Any] = []
            in_channels = 5 if self.snr_input else 4
            for dilation in layer_dilations:
                layers.append(
                    nn.Conv2d(
                        in_channels,
                        filters,
                        kernel_size=3,
                        padding=dilation,
                        dilation=dilation,
                    )
                )
                layers.append(nn.ReLU())
                if dropout_rate:
                    layers.append(nn.Dropout(dropout_rate))
                in_channels = filters
            layers.append(nn.Conv2d(in_channels, 2, kernel_size=3, padding=1))
            self.net = nn.Sequential(*layers)
            if self.zero_init_output:
                nn.init.zeros_(self.net[-1].weight)
                nn.init.zeros_(self.net[-1].bias)

        def forward(
            self,
            robust: Any,
            ls_grid: Any,
            snr_db: Any | None = None,
        ) -> Any:
            features = torch.cat(
                (robust.permute(0, 3, 1, 2), ls_grid.permute(0, 3, 1, 2)),
                dim=1,
            )
            if self.snr_input:
                if snr_db is None:
                    raise ValueError("This model was built with snr_input=True.")
                plane = (snr_db.to(features.dtype) / 10.0).reshape(-1, 1, 1, 1)
                plane = plane.expand(-1, 1, *features.shape[2:])
                features = torch.cat((features, plane), dim=1)
            correction = self.net(features).permute(0, 2, 3, 1)
            return robust + correction

    return HybridEstimator()
