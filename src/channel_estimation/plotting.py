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


def save_nmse_ablation(
    summary_rows: Sequence[Mapping[str, object]],
    output_path: str | Path,
    *,
    title: str = "NMSE vs training-set and model size",
) -> Path:
    """Save mean NMSE against training-set size and CNN size, one row per axis.

    ``summary_rows`` is the output of ``ablation.summarize_ablation_rows``.
    each panel column is one SNR.
    """
    import matplotlib.pyplot as plt

    if not summary_rows:
        raise ValueError("summary_rows must contain at least one row.")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    axes_info = (
        ("train-samples", "num-train", "Training grids"),
        ("filters", "parameter-count", "CNN parameters"),
    )
    snrs = sorted({float(row["snr-db"]) for row in summary_rows})
    estimators = sorted({str(row["estimator"]) for row in summary_rows})
    figure, axes = plt.subplots(
        2, len(snrs), figsize=(3.6 * len(snrs), 7), squeeze=False, sharey="col"
    )
    for row_axes, (ablation, x_key, x_label) in zip(axes, axes_info):
        for axis, snr in zip(row_axes, snrs):
            for estimator in estimators:
                points = sorted(
                    (float(r[x_key]), float(r["nmse-mean"]), float(r["nmse-std"]))
                    for r in summary_rows
                    if r["ablation"] == ablation
                    and r["estimator"] == estimator
                    and float(r["snr-db"]) == snr
                )
                x, y, spread = zip(*points)
                axis.errorbar(x, y, yerr=spread, marker="o", capsize=3, label=estimator)
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_xlabel(x_label)
            axis.set_title(f"{snr:g} dB")
            axis.grid(True, which="both", alpha=0.35)
        row_axes[0].set_ylabel("NMSE")
    figure.suptitle(title)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.legend(handles, labels, loc="lower center", ncols=len(labels))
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


_HEADLINE_ESTIMATORS = (
    ("neural-cnn", "CNN"),
    ("lmmse-learned", "learned LMMSE"),
    ("lmmse-robust", "robust LMMSE"),
    ("ls-lin", "LS-lin"),
    ("lmmse-oracle", "oracle"),
)


def _headline_points(
    summary_rows: Sequence[Mapping[str, object]],
    *,
    regime: str,
    estimator: str,
    snr_db: float,
    cyclic_prefix_length: int,
) -> list[tuple[float, float]]:
    points = []
    for row in summary_rows:
        condition = str(row["condition"])
        if (
            str(row.get("axis", "delay")) == "delay"
            and str(row["training-regime"]) == regime
            and str(row["estimator"]) == estimator
            and float(row["snr-db"]) == snr_db
            and condition.startswith("tdl-a-")
            and condition.endswith(f"-cp{cyclic_prefix_length}")
        ):
            delay = float(condition.split("-")[2].removesuffix("ns"))
            points.append((delay, float(row["nmse-mean"])))
    return sorted(points)


_MISMATCH_STYLES = {
    "neural-cnn": dict(color="black", linestyle="-", marker="o", linewidth=1.8),
    "lmmse-learned": dict(color="0.3", linestyle="--", marker="s", linewidth=1.3),
    "lmmse-robust": dict(color="0.1", linestyle="-.", marker="^", linewidth=1.3),
    "ls-lin": dict(color="0.5", linestyle=":", marker="D", linewidth=1.6),
    "lmmse-oracle": dict(color="0.45", linestyle=(0, (5, 2, 1, 2)), marker="x", linewidth=1.3),
}


def save_mismatch_headline(
    summary_rows: Sequence[Mapping[str, object]],
    output_path: str | Path,
    *,
    headline_snr_db: float = 5.0,
    cyclic_prefix_length: int | None = None,
    title: str = "NMSE versus test delay spread",
) -> Path:
    """Save the v3 headline figure: delay-spread panels plus a CFO panel.

    the first panel is clean training at 300 ns; the second is mixed training.
    each panel plots CNN, learned LMMSE, robust LMMSE, LS-lin, and the oracle at
    ``headline_snr_db``. with several seeds, shaded bands show one standard
    deviation across seeds.
    """
    import matplotlib.pyplot as plt

    if not summary_rows:
        raise ValueError("summary_rows must contain at least one row.")

    runs = max(int(row.get("num-runs", 1)) for row in summary_rows)

    def draw(axis, xs, values, spreads, estimator, label):
        style = dict(_MISMATCH_STYLES[estimator])
        axis.semilogy(xs, values, label=label, markersize=4, **style)
        if runs > 1:
            axis.fill_between(
                xs,
                [max(value - spread, value * 1e-3) for value, spread in zip(values, spreads)],
                [value + spread for value, spread in zip(values, spreads)],
                color=style["color"],
                alpha=0.13,
                linewidth=0,
            )

    prefixes = sorted(
        {
            int(str(row["condition"]).rsplit("-cp", 1)[-1])
            for row in summary_rows
            if str(row.get("axis", "")) == "delay" and "-cp" in str(row["condition"])
        }
    )
    if cyclic_prefix_length is None:
        if not prefixes:
            raise ValueError("headline figure needs delay-spread rows.")
        cyclic_prefix_length = 6 if 6 in prefixes else prefixes[0]

    regimes = [
        regime
        for regime in ("clean", "mixed")
        if any(
            str(row["training-regime"]) == regime and str(row.get("axis", "")) == "delay"
            for row in summary_rows
        )
    ]
    if not regimes:
        raise ValueError("headline figure needs delay-spread rows.")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfo_rows = [
        row
        for row in summary_rows
        if str(row.get("axis", "")) == "cfo"
        and str(row["training-regime"]) == "clean"
        and float(row["snr-db"]) == headline_snr_db
        and str(row["condition"]).endswith(f"-cp{cyclic_prefix_length}")
    ]
    panel_count = len(regimes) + (1 if cfo_rows else 0)
    figure, axes = plt.subplots(
        1, panel_count, figsize=(4.6 * panel_count, 4.6), squeeze=False, sharey=True
    )
    for axis, regime in zip(axes[0], regimes):
        for estimator, label in _HEADLINE_ESTIMATORS:
            points = _headline_points(
                summary_rows,
                regime=regime,
                estimator=estimator,
                snr_db=headline_snr_db,
                cyclic_prefix_length=cyclic_prefix_length,
            )
            if not points:
                continue
            delays, values = zip(*points)
            spread_by_delay = {
                float(str(row["condition"]).split("-")[2].removesuffix("ns")):
                    float(row.get("nmse-std", 0.0))
                for row in summary_rows
                if str(row.get("axis", "delay")) == "delay"
                and str(row["training-regime"]) == regime
                and str(row["estimator"]) == estimator
                and float(row["snr-db"]) == headline_snr_db
                and str(row["condition"]).startswith("tdl-a-")
                and str(row["condition"]).endswith(f"-cp{cyclic_prefix_length}")
            }
            draw(
                axis, delays, values,
                [spread_by_delay[delay] for delay in delays],
                estimator, label,
            )
        axis.set_xlabel("test delay spread (ns)")
        axis.set_title(
            "trained at 300 ns only" if regime == "clean" else "mixed 100-1000 ns training"
        )
        axis.grid(True, which="both", alpha=0.35)
    axes[0][0].set_ylabel("NMSE")

    if cfo_rows:
        cfo_axis = axes[0][-1]
        for estimator, label in _HEADLINE_ESTIMATORS:
            cfo_points = sorted(
                (
                    float(str(row["condition"]).split("-")[1].replace("p", ".")),
                    float(row["nmse-mean"]),
                    float(row.get("nmse-std", 0.0)),
                )
                for row in cfo_rows
                if str(row["estimator"]) == estimator
            )
            if cfo_points:
                xs, ys, spreads = zip(*cfo_points)
                draw(cfo_axis, xs, ys, spreads, estimator, label)
        cfo_axis.set_title("frequency offset, trained at 300 ns")
        cfo_axis.set_xlabel("CFO / subcarrier spacing")
        cfo_axis.set_yscale("log")
        cfo_axis.grid(True, which="both", alpha=0.35)

    heading = f"{title} at {headline_snr_db:g} dB, CP {cyclic_prefix_length}"
    if runs > 1:
        heading += f"\nmean over {runs} seeds; shaded bands: ±1 standard deviation"
    figure.suptitle(heading)
    handles: dict[str, object] = {}
    for axis in axes[0]:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        for handle, label in zip(*axis.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    figure.tight_layout(rect=(0, 0.09, 1, 1))
    figure.legend(
        list(handles.values()),
        list(handles),
        loc="lower center",
        ncols=len(handles),
        frameon=False,
    )
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def save_hybrid_headline(
    summary_rows: Sequence[Mapping[str, object]],
    output_path: str | Path,
    *,
    headline_snr_db: float = 5.0,
    cyclic_prefix_length: int | None = None,
    title: str = "hybrid NMSE versus test delay spread",
) -> Path:
    """Save the v4 headline figure for the hybrid estimator.

    the two panels are clean and mixed training. lines are the hybrid, the
    released v3 CNN when present, learned lmmse, robust lmmse, ls-lin, and the
    oracle.
    """
    import matplotlib.pyplot as plt

    if not summary_rows:
        raise ValueError("summary_rows must contain at least one row.")
    prefixes = sorted(
        {
            int(str(row["condition"]).rsplit("-cp", 1)[-1])
            for row in summary_rows
            if str(row.get("axis", "")) == "delay" and "-cp" in str(row["condition"])
        }
    )
    if cyclic_prefix_length is None:
        if not prefixes:
            raise ValueError("headline figure needs delay-spread rows.")
        cyclic_prefix_length = 6 if 6 in prefixes else prefixes[0]

    regimes = [
        regime
        for regime in ("clean", "mixed")
        if any(
            str(row["training-regime"]) == regime and str(row.get("axis", "")) == "delay"
            for row in summary_rows
        )
    ]
    if not regimes:
        raise ValueError("headline figure needs delay-spread rows.")

    estimators = (
        ("neural-hybrid", "hybrid"),
        ("neural-cnn-v3", "v3 CNN"),
        ("lmmse-learned", "learned LMMSE"),
        ("lmmse-robust", "robust LMMSE"),
        ("ls-lin", "LS-lin"),
        ("lmmse-oracle", "oracle"),
    )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        1, len(regimes), figsize=(6.2 * len(regimes), 4.4), squeeze=False, sharey=True
    )
    for axis, regime in zip(axes[0], regimes):
        for estimator, label in estimators:
            points = []
            for row in summary_rows:
                condition = str(row["condition"])
                if (
                    str(row.get("axis", "")) == "delay"
                    and str(row["training-regime"]) == regime
                    and str(row["estimator"]) == estimator
                    and float(row["snr-db"]) == headline_snr_db
                    and condition.startswith("tdl-a-")
                    and condition.endswith(f"-cp{cyclic_prefix_length}")
                ):
                    delay = float(condition.split("-")[2].removesuffix("ns"))
                    points.append((delay, float(row["nmse-mean"])))
            if not points:
                continue
            delays, values = zip(*sorted(points))
            axis.semilogy(delays, values, marker="o", label=label)
        axis.set_xlabel("test delay spread (ns)")
        axis.set_title(
            "trained at 300 ns only" if regime == "clean" else "mixed 100-1000 ns training"
        )
        axis.grid(True, which="both", alpha=0.35)
        axis.legend(fontsize=8)
    axes[0][0].set_ylabel("NMSE")
    figure.suptitle(f"{title} at {headline_snr_db:g} dB, CP {cyclic_prefix_length}")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path

