"""Plotting helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path
import math
from typing import Mapping, Sequence, Tuple


def save_nmse_comparison(
    series: Mapping[str, Tuple[Sequence[float], Sequence[float]]],
    output_path: str | Path,
    *,
    title: str = "Channel Estimation NMSE vs SNR",
) -> Path:
    """Save one NMSE-versus-SNR curve per estimator on shared axes.

    ``series`` maps an estimator label to a ``(snr_values, nmse_values)`` pair.
    """
    import matplotlib.pyplot as plt

    if not series:
        raise ValueError("series must contain at least one estimator.")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 4))
    for label, (snr_values, nmse_values) in series.items():
        axis.semilogy(list(snr_values), list(nmse_values), marker="o", label=label)
    axis.set_xlabel("SNR (dB)")
    axis.set_ylabel("NMSE")
    axis.set_title(title)
    axis.grid(True, which="both", alpha=0.35)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def save_nmse_sweep_comparison(
    summary_rows: Sequence[Mapping[str, object]],
    output_path: str | Path,
    *,
    title: str = "Channel Estimation Sweep NMSE vs SNR",
    group_key: str = "channel-model",
) -> Path:
    """Save mean NMSE curves with one-standard-deviation bands.

    ``summary_rows`` is the output of the grid sweep summarizer, with one row
    per ``group_key`` value (one panel each), SNR, and estimator.
    """
    import matplotlib.pyplot as plt

    if not summary_rows:
        raise ValueError("summary_rows must contain at least one row.")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, dict[str, dict[float, Mapping[str, object]]]] = {}
    for row in summary_rows:
        channel_model = str(row[group_key])
        estimator = str(row["estimator"])
        snr_db = float(row["snr-db"])
        grouped.setdefault(channel_model, {}).setdefault(estimator, {})[snr_db] = row

    channel_models = sorted(grouped)
    columns = min(3, len(channel_models))
    rows = math.ceil(len(channel_models) / columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(6 * columns, 4 * rows), squeeze=False, sharey=True
    )
    for axis, channel_model in zip(axes.flat, channel_models, strict=False):
        for estimator, by_snr in sorted(grouped[channel_model].items()):
            snr_values = sorted(by_snr)
            values = [float(by_snr[snr]["nmse-mean"]) for snr in snr_values]
            spreads = [float(by_snr[snr]["nmse-std"]) for snr in snr_values]
            lower = [max(value - spread, 1e-12) for value, spread in zip(values, spreads)]
            upper = [value + spread for value, spread in zip(values, spreads)]
            axis.semilogy(snr_values, values, marker="o", label=estimator)
            axis.fill_between(snr_values, lower, upper, alpha=0.12)
        axis.set_xlabel("SNR (dB)")
        axis.set_ylabel("NMSE")
        axis.set_title(channel_model.upper())
        axis.grid(True, which="both", alpha=0.35)
    for axis in list(axes.flat)[len(channel_models):]:
        axis.set_visible(False)
    figure.suptitle(title)
    # one shared legend below the panels, so it never covers a curve.
    handles: dict[str, object] = {}
    for axis in axes.flat:
        for handle, label in zip(*axis.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    legend_columns = min(3 * columns, len(handles))
    legend_rows = math.ceil(len(handles) / legend_columns)
    legend_height = 0.2 + 0.2 * legend_rows  # inches
    figure.tight_layout(rect=(0, legend_height / (4 * rows), 1, 1))
    figure.legend(
        list(handles.values()),
        list(handles),
        loc="lower center",
        ncols=legend_columns,
    )
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path
