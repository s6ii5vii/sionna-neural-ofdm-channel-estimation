"""Configuration-driven evaluation of the classical and neural estimators."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .baselines import (
    fit_learned_covariance,
    grid_lmmse_estimate,
    grid_ls_estimate,
    learned_grid_lmmse_estimate,
    robust_delay_spread_grid,
    robust_tdl_covariances,
)
from .config import load_config, resolve_path
from .dataset import complex_to_features, features_to_complex, load_npz_dataset
from .metrics import normalized_mean_squared_error
from .plotting import save_nmse_comparison


def _evaluation_chunks(num_samples: int, seed: int, batch_size: int) -> list[tuple[int, int]]:
    """Split an evaluation into batches of ``(size, seed)``.

    a single batch keeps the v1/v2 seed and sample count unchanged. smaller
    batches use ``seed + chunk_index`` so a long time-domain run stays inside
    memory without repeating the same channels.
    """
    if batch_size <= 0:
        raise ValueError("evaluation batch size must be positive.")
    chunks = []
    remaining = num_samples
    index = 0
    while remaining:
        this = min(batch_size, remaining)
        chunks.append((this, seed + index))
        remaining -= this
        index += 1
    return chunks


def _accumulate_nmse(
    totals: dict[str, list[float]],
    name: str,
    reference: np.ndarray,
    estimate: np.ndarray,
) -> None:
    """Add one chunk's error and reference power to an NMSE accumulator."""
    error = float(np.sum(np.abs(reference - estimate) ** 2))
    power = float(np.sum(np.abs(reference) ** 2))
    bucket = totals.setdefault(name, [0.0, 0.0])
    bucket[0] += error
    bucket[1] += power


def _nmse_from_totals(totals: dict[str, list[float]], name: str) -> float:
    error, power = totals[name]
    if power <= 1e-12:
        raise ValueError("Reference power is too small to compute NMSE.")
    return error / power


def _load_neural_estimator(config: dict[str, Any]) -> Any:
    """Load the trained convolutional grid estimator from the checkpoint.

    the ``neural`` block declares the architecture (``filters``, ``num-layers``)
    so the checkpoint state-dict can be loaded into a matching module. torch is
    imported lazily.
    """
    from .models import build_grid_estimator
    from .train import grid_architecture_options

    neural = config["neural"]
    experiment = config["experiment"]
    checkpoint = resolve_path(config, neural["checkpoint-path"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Neural checkpoint not found: {checkpoint}")

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - requires ml stack
        raise ImportError(
            "PyTorch is required to evaluate the neural estimator."
        ) from exc

    model = build_grid_estimator(
        int(experiment["num-ofdm-symbols"]),
        int(experiment["num-subcarriers"]),
        filters=int(neural["filters"]),
        num_layers=int(neural["num-layers"]),
        **grid_architecture_options(neural),
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return model, device, torch


def _neural_predict(
    torch: Any,
    model: Any,
    device: Any,
    received_grid_complex: np.ndarray,
    snr_db: float | None = None,
) -> np.ndarray:
    """Run the CNN on a batch of squeezed complex observations, return complex.

    ``snr_db`` is passed to the model only when it was built with an SNR input.
    """
    features = complex_to_features(received_grid_complex).astype(np.float32)
    inputs = torch.as_tensor(features).to(device)
    with torch.no_grad():
        if getattr(model, "snr_input", False):
            if snr_db is None:
                raise ValueError("The neural estimator needs the evaluation SNR.")
            snr = torch.full((inputs.shape[0],), float(snr_db), device=device)
            predictions = model(inputs, snr)
        else:
            predictions = model(inputs)
    return features_to_complex(predictions.cpu().numpy())


def _training_channel_covariance(config: dict[str, Any]) -> np.ndarray:
    """Estimate the flattened-grid covariance from the CNN's training targets."""
    path = resolve_path(config, config["training"]["dataset-path"])
    channels = features_to_complex(load_npz_dataset(path)["y_train"])
    return fit_learned_covariance(channels)


def _neural_input_grid(
    input_source: str,
    y: Any,
    no: float,
    resource_grid: Any,
) -> np.ndarray:
    """Build the complex grid representation consumed by the neural estimator."""
    from .sionna_ofdm import squeeze_grid

    if input_source == "received":
        return squeeze_grid(y)
    if input_source in ("ls-nn", "ls-lin"):
        interpolation = input_source.removeprefix("ls-")
        h_hat = grid_ls_estimate(y, no, resource_grid, interpolation_type=interpolation)
        return squeeze_grid(h_hat)
    raise ValueError("neural.input-source must be 'received', 'ls-nn', or 'ls-lin'.")


def evaluate_grid_baselines(
    config: dict[str, Any], *, sionna_lmmse: bool = True
) -> list[dict[str, float | int | str]]:
    """Evaluate grid channel estimators across SNR on a full resource grid.

    for each configured SNR this simulates a batch on the ofdm resource grid and
    estimates the full-grid channel with least squares plus nearest and linear
    interpolation, reporting NMSE against the true frequency-domain channel. if
    the config includes a ``neural`` block referencing a trained checkpoint, the
    convolutional grid estimator is scored at the same SNRs so all three curves
    land on one plot. ``sionna_lmmse=False`` skips the slow sionna LMMSE rows
    (``lmmse`` and ``lmmse-mismatched``), which do not depend on training data.

    requires the ml stack (Sionna 2.x, which uses PyTorch); ``sionna_ofdm`` is
    imported lazily.
    """
    from .sionna_ofdm import (
        GridSpec,
        assumed_channel_spec,
        simulate_grid_tensors,
        sparse_pilot_mask,
        squeeze_grid,
        to_numpy,
    )

    experiment = config["experiment"]
    spec = GridSpec.from_experiment(experiment)
    assumed = experiment.get("lmmse-assumed")
    mismatched_spec = (
        assumed_channel_spec(spec, assumed) if assumed and sionna_lmmse else None
    )
    num_samples = experiment["num-samples"]
    seed = experiment["random-seed"]

    neural_bundle = _load_neural_estimator(config) if "neural" in config else None
    learned_covariance = (
        _training_channel_covariance(config)
        if experiment.get("lmmse-learned")
        else None
    )
    robust_covariances = None
    if experiment.get("lmmse-robust") and sionna_lmmse:
        mismatch = config.get("mismatch") or {}
        low, high = mismatch.get("robust-delay-spread-ns", [100, 1500])
        step = mismatch.get("robust-delay-step-ns", 100)
        robust_covariances = robust_tdl_covariances(
            spec,
            delay_spreads_ns=robust_delay_spread_grid(low, high, step),
            channel_kind="tdl-a",
        )
    score_oracle = bool(experiment.get("lmmse-oracle")) and sionna_lmmse
    pilot_mask = sparse_pilot_mask(
        spec.num_ofdm_symbols,
        spec.num_subcarriers,
        spec.pilot_ofdm_symbol_indices,
        spec.pilot_subcarrier_spacing,
    )

    eval_batch = int(experiment.get("evaluation-batch-size", num_samples))
    rows: list[dict[str, float | int | str]] = []
    for snr_db in experiment["snr-db"]:
        totals: dict[str, list[float]] = {}
        for chunk_size, chunk_seed in _evaluation_chunks(num_samples, seed, eval_batch):
            y, h_freq, no, resource_grid = simulate_grid_tensors(
                spec, float(snr_db), batch_size=chunk_size, seed=chunk_seed
            )
            h_freq_np = to_numpy(h_freq)
            h_hat = None
            for interpolation in ("nn", "lin"):
                h_hat = grid_ls_estimate(
                    y, no, resource_grid, interpolation_type=interpolation
                )
                _accumulate_nmse(totals, f"ls-{interpolation}", h_freq_np, h_hat)
            if sionna_lmmse and spec.channel_kind.startswith("tdl-"):
                h_hat_lmmse = grid_lmmse_estimate(y, no, resource_grid, spec)
                _accumulate_nmse(totals, "lmmse", h_freq_np, h_hat_lmmse)
            if score_oracle and spec.channel_kind.startswith("tdl-"):
                # the oracle knows the test delay spread, profile, and, on the cfo
                # axis, the offset itself. compensation happens before demodulation.
                if spec.cfo_normalized != 0.0:
                    y_oracle, h_oracle, no_oracle, grid_oracle = simulate_grid_tensors(
                        spec,
                        float(snr_db),
                        batch_size=chunk_size,
                        seed=chunk_seed,
                        compensate_cfo=True,
                    )
                    h_hat_oracle = grid_lmmse_estimate(
                        y_oracle, no_oracle, grid_oracle, spec
                    )
                    _accumulate_nmse(
                        totals, "lmmse-oracle", to_numpy(h_oracle), h_hat_oracle
                    )
                else:
                    h_hat_oracle = grid_lmmse_estimate(y, no, resource_grid, spec)
                    _accumulate_nmse(totals, "lmmse-oracle", h_freq_np, h_hat_oracle)
            if robust_covariances is not None:
                h_hat_robust = grid_lmmse_estimate(
                    y, no, resource_grid, spec, covariances=robust_covariances
                )
                _accumulate_nmse(totals, "lmmse-robust", h_freq_np, h_hat_robust)
            if mismatched_spec is not None:
                # same estimator, but its covariances come from assumed rather than
                # true channel statistics.
                h_hat_mismatched = grid_lmmse_estimate(
                    y, no, resource_grid, spec, assumed_spec=mismatched_spec
                )
                _accumulate_nmse(totals, "lmmse-mismatched", h_freq_np, h_hat_mismatched)
            if learned_covariance is not None:
                # h_hat still holds the ls-lin estimate from the loop above.
                h_hat_learned = learned_grid_lmmse_estimate(
                    squeeze_grid(h_hat), learned_covariance, pilot_mask, no
                )
                _accumulate_nmse(
                    totals,
                    "lmmse-learned",
                    squeeze_grid(h_freq_np),
                    h_hat_learned,
                )
            if neural_bundle is not None:
                model, device, torch_module = neural_bundle
                input_source = str(config["neural"].get("input-source", "received"))
                neural_input = _neural_input_grid(input_source, y, no, resource_grid)
                h_hat_neural = _neural_predict(
                    torch_module, model, device, neural_input, float(snr_db)
                )
                _accumulate_nmse(
                    totals,
                    "neural-cnn",
                    squeeze_grid(h_freq_np),
                    h_hat_neural,
                )
            del y, h_freq, h_freq_np
        for estimator, _pair in totals.items():
            rows.append(
                {
                    "estimator": estimator,
                    "snr-db": float(snr_db),
                    "nmse": _nmse_from_totals(totals, estimator),
                    "num-samples": int(num_samples),
                }
            )
    return rows


def write_metrics_table(
    rows: Sequence[dict[str, float | int | str]], path: Path
) -> Path:
    """Write experiment metrics as CSV."""
    if not rows:
        raise ValueError("No metrics were produced.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def run_evaluation(config_path: str | Path) -> dict[str, Path]:
    """Run the configured experiment and persist its table and figure.

    writes one NMSE row, and plots one curve, per estimator and SNR.
    """
    config = load_config(config_path)
    output = config["output"]
    name = str(config["experiment"]["name"])
    table_path = resolve_path(config, output["tables-dir"]) / f"{name}.csv"
    figure_path = resolve_path(config, output["figures-dir"]) / f"{name}-nmse.png"

    rows = evaluate_grid_baselines(config)
    write_metrics_table(rows, table_path)
    series: dict[str, tuple[list[float], list[float]]] = {}
    for row in rows:
        snr_list, nmse_list = series.setdefault(str(row["estimator"]), ([], []))
        snr_list.append(float(row["snr-db"]))
        nmse_list.append(float(row["nmse"]))
    save_nmse_comparison(series, figure_path)
    return {"table": table_path, "figure": figure_path}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Path to an experiment YAML file.")
    args = parser.parse_args(argv)
    outputs = run_evaluation(args.config)
    for kind, path in outputs.items():
        print(f"{kind}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
