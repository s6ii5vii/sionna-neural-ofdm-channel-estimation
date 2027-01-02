"""v4 hybrid residual estimator: correct robust lmmse instead of ls-lin.

the hybrid CNN sees the robust lmmse grid, the ls-lin grid, and the snr. its
last layer starts at zero, so an untrained model equals robust lmmse. training
reuses the v3 mixed or clean delay-spread pipeline. a win still requires beating
ls-lin, learned lmmse, and robust lmmse. cfo points are scored and reported, but
they are not counted as wins.
"""

from __future__ import annotations

import argparse
import copy
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Sequence

import numpy as np

from .baselines import (
    fit_learned_covariance,
    grid_lmmse_estimate,
    grid_ls_estimate,
    learned_grid_lmmse_estimate,
    robust_delay_spread_grid,
    robust_tdl_covariances,
)
from .config import load_config, resolve_path, validate_config
from .dataset import (
    complex_to_features,
    features_to_complex,
    load_npz_dataset,
    save_npz_dataset,
)
from .evaluate import _evaluation_chunks, write_metrics_table
from .mismatch import (
    apply_smoke_overrides,
    cfo_conditions,
    delay_conditions,
    load_mismatch_rows,
    mixed_extra_conditions,
)
from .models import build_hybrid_estimator, count_parameters
from .ood import apply_training_regime
from .plotting import save_hybrid_headline
from .sweep import DEFAULT_SEEDS, EVALUATION_SEED_OFFSET, MODEL_SEED_OFFSET
from .train import _set_training_seed, grid_architecture_options

CLASSICAL_WIN_BASELINES = ("lmmse-learned", "lmmse-robust", "ls-lin")
REPORT_BASELINES = ("ls-lin", "lmmse-learned", "lmmse-robust", "lmmse-oracle", "neural-cnn-v3")
Row = dict[str, float | int | str]


def hybrid_beats_classical(nmse_by_estimator: dict[str, float]) -> bool:
    """Return true only if the hybrid beats learned lmmse, robust lmmse, and ls-lin."""
    missing = [
        name
        for name in (*CLASSICAL_WIN_BASELINES, "neural-hybrid")
        if name not in nmse_by_estimator
    ]
    if missing:
        raise ValueError(f"Missing estimators {missing} when scoring a hybrid win.")
    hybrid = float(nmse_by_estimator["neural-hybrid"])
    best_classical = min(float(nmse_by_estimator[name]) for name in CLASSICAL_WIN_BASELINES)
    return hybrid < best_classical


def build_hybrid_config(
    base_config: dict[str, Any],
    *,
    regime: str,
    seed: int,
    cyclic_prefix_length: int,
    run_name: str,
) -> dict[str, Any]:
    """Return an isolated hybrid training config for one regime, seed, and prefix."""
    config = apply_training_regime(base_config, regime)
    config["experiment"]["name"] = run_name
    config["experiment"]["cyclic-prefix-length"] = int(cyclic_prefix_length)
    config["experiment"]["channel-path"] = "time"
    config["experiment"]["cfo-normalized"] = 0.0
    config["experiment"]["random-seed"] = seed + EVALUATION_SEED_OFFSET
    config["experiment"]["lmmse-learned"] = True
    config["experiment"]["lmmse-robust"] = True
    config["experiment"]["lmmse-oracle"] = True

    training = config["training"]
    training["dataset-path"] = f"data/{run_name}-dataset.npz"
    training["checkpoint-path"] = f"results/checkpoints/{run_name}.pt"
    training["hybrid-dataset-path"] = f"data/{run_name}-hybrid-dataset.npz"
    training["model-seed"] = seed + MODEL_SEED_OFFSET
    generation = training.get("dataset-generation")
    if isinstance(generation, dict):
        generation["random-seed"] = seed

    neural = config.get("neural")
    if isinstance(neural, dict):
        neural["checkpoint-path"] = training["checkpoint-path"]

    validate_config(config)
    return config


def _robust_covariances(config: dict[str, Any], spec: Any) -> tuple[Any, Any]:
    mismatch = config.get("mismatch") or {}
    low, high = mismatch.get("robust-delay-spread-ns", [100, 1500])
    step = mismatch.get("robust-delay-step-ns", 100)
    return robust_tdl_covariances(
        spec,
        delay_spreads_ns=robust_delay_spread_grid(low, high, step),
        channel_kind="tdl-a",
    )


def ensure_hybrid_dataset(config: dict[str, Any]) -> Path:
    """Build robust-lmmse inputs for the hybrid trainer from the v3 dataset path.

    the underlying ls-lin dataset is generated with the same seeds and delay
    schedule as v3. each training grid is then passed through robust lmmse so
    the hybrid can start from that estimate.
    """
    hybrid_path = resolve_path(config, config["training"]["hybrid-dataset-path"])
    if hybrid_path.is_file():
        return hybrid_path

    arrays = _simulate_hybrid_splits(config)
    save_npz_dataset(hybrid_path, arrays)
    print(f"generated hybrid dataset at {hybrid_path}")
    return hybrid_path


def _simulate_hybrid_splits(config: dict[str, Any]) -> dict[str, np.ndarray]:
    """Replay training simulation and store ls-lin, robust lmmse, and targets."""
    from dataclasses import replace

    from .dataset import batch_scalar_schedule, batch_snr_schedule, split_dataset, split_snr_values
    from .sionna_ofdm import GridSpec, simulate_grid_tensors, squeeze_grid, to_numpy

    spec = GridSpec.from_experiment(config["experiment"])
    generation = config["training"]["dataset-generation"]
    num_samples = int(generation["num-samples"])
    batch_size = int(generation.get("batch-size", 256))
    random_seed = int(generation.get("random-seed", 42))
    snr_db = generation["snr-db"]
    delay_spread = generation.get("delay-spread-ns", spec.delay_spread_ns)
    num_batches = -(-num_samples // batch_size)
    snr_schedule = batch_snr_schedule(
        [float(v) for v in snr_db] if isinstance(snr_db, list) else float(snr_db),
        num_batches,
        random_seed,
    )
    delay_schedule = batch_scalar_schedule(
        delay_spread if not isinstance(delay_spread, list) else [float(v) for v in delay_spread],
        num_batches,
        random_seed + 1_000_003,
        name="delay_spread_ns",
        require_positive=True,
    )
    covariances = _robust_covariances(config, spec)

    ls_batches = []
    robust_batches = []
    channel_batches = []
    snr_batches = []
    collected = 0
    batch_index = 0
    while collected < num_samples:
        this_batch = min(batch_size, num_samples - collected)
        batch_snr = float(snr_schedule[batch_index])
        batch_spec = replace(spec, delay_spread_ns=float(delay_schedule[batch_index]))
        y, h_freq, no, resource_grid = simulate_grid_tensors(
            batch_spec,
            batch_snr,
            batch_size=this_batch,
            seed=random_seed + batch_index,
        )
        ls_grid = squeeze_grid(
            grid_ls_estimate(y, no, resource_grid, interpolation_type="lin")
        )
        robust = squeeze_grid(
            grid_lmmse_estimate(y, no, resource_grid, batch_spec, covariances=covariances)
        )
        channels = squeeze_grid(to_numpy(h_freq))
        ls_batches.append(ls_grid)
        robust_batches.append(robust)
        channel_batches.append(channels)
        snr_batches.append(np.full(this_batch, batch_snr, dtype=np.float32))
        collected += this_batch
        batch_index += 1

    ls_all = np.concatenate(ls_batches, axis=0)
    robust_all = np.concatenate(robust_batches, axis=0)
    channel_all = np.concatenate(channel_batches, axis=0)
    snr_all = np.concatenate(snr_batches, axis=0)
    # keep the same split boundaries as the ls dataset.
    ls_split = split_dataset(complex_to_features(ls_all), complex_to_features(channel_all))
    robust_features = complex_to_features(robust_all).astype(np.float32)
    train_end = len(ls_split["x_train"])
    val_end = train_end + len(ls_split["x_val"])
    arrays = {
        "x_ls_train": ls_split["x_train"],
        "x_ls_val": ls_split["x_val"],
        "x_ls_test": ls_split["x_test"],
        "x_robust_train": robust_features[:train_end],
        "x_robust_val": robust_features[train_end:val_end],
        "x_robust_test": robust_features[val_end:],
        "y_train": ls_split["y_train"],
        "y_val": ls_split["y_val"],
        "y_test": ls_split["y_test"],
    }
    arrays.update(split_snr_values(snr_all))
    return arrays


def train_hybrid(config: dict[str, Any]) -> Path:
    """Train the hybrid residual CNN and write its checkpoint."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required to train the hybrid estimator.") from exc

    dataset_path = ensure_hybrid_dataset(config)
    data = load_npz_dataset(
        dataset_path,
        required_keys=(
            "x_ls_train",
            "x_robust_train",
            "y_train",
            "x_ls_val",
            "x_robust_val",
            "y_val",
            "x_ls_test",
            "x_robust_test",
            "y_test",
        ),
    )
    training = config["training"]
    model_seed = int(training.get("model-seed", 42))
    _set_training_seed(torch, model_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, symbols, subcarriers, _ = data["x_robust_train"].shape
    architecture = grid_architecture_options(training)
    model = build_hybrid_estimator(
        int(symbols),
        int(subcarriers),
        filters=int(training["hidden-units"]),
        num_layers=int(training.get("num-layers", 4)),
        dropout_rate=float(training.get("dropout-rate", 0.0)),
        dilations=architecture["dilations"],
        snr_input=bool(training.get("snr-input", True)),
        zero_init_output=True,
    ).to(device)
    if count_parameters(model) > int(config["experiment"].get("model-parameter-target", 50_000)):
        raise ValueError("hybrid model exceeds the parameter target.")

    optimizer = torch.optim.Adam(model.parameters(), lr=float(training.get("learning-rate", 1e-3)))
    loss_fn = torch.nn.MSELoss()
    batch_size = int(training["batch-size"])

    def _loader(split: str, shuffle: bool):
        tensors = [
            torch.as_tensor(np.asarray(data[f"x_robust_{split}"]), dtype=torch.float32),
            torch.as_tensor(np.asarray(data[f"x_ls_{split}"]), dtype=torch.float32),
            torch.as_tensor(np.asarray(data[f"y_{split}"]), dtype=torch.float32),
            torch.as_tensor(np.asarray(data[f"snr_db_{split}"]), dtype=torch.float32),
        ]
        dataset = torch.utils.data.TensorDataset(*tensors)
        generator = torch.Generator().manual_seed(model_seed) if shuffle else None
        return torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle, generator=generator
        )

    train_loader = _loader("train", True)
    val_loader = _loader("val", False)
    best_val = float("inf")
    best_state = None
    for epoch in range(int(training["epochs"])):
        model.train()
        for robust, ls_grid, target, snr in train_loader:
            robust, ls_grid, target, snr = (
                robust.to(device),
                ls_grid.to(device),
                target.to(device),
                snr.to(device),
            )
            optimizer.zero_grad()
            loss = loss_fn(model(robust, ls_grid, snr), target)
            loss.backward()
            optimizer.step()
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for robust, ls_grid, target, snr in val_loader:
                robust, ls_grid, target, snr = (
                    robust.to(device),
                    ls_grid.to(device),
                    target.to(device),
                    snr.to(device),
                )
                val_loss += loss_fn(model(robust, ls_grid, snr), target).item() * robust.shape[0]
        val_loss /= max(len(val_loader.dataset), 1)
        print(f"epoch {epoch + 1}: val_loss={val_loss:.6f}", flush=True)
        if val_loss < best_val:
            best_val = float(val_loss)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("hybrid training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    checkpoint = resolve_path(config, training["checkpoint-path"])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)
    return checkpoint


def load_v3_cnn_lookup(config: dict[str, Any]) -> dict[tuple[Any, ...], float]:
    """Load released v3 CNN NMSE values keyed by seed, regime, condition, and SNR."""
    tables = resolve_path(config, config["output"]["tables-dir"])
    candidates = [
        tables / "grid-neural-comparison-v3-3seed.csv",
        tables / "grid-neural-comparison-v3-seed-42-cp6.csv",
        tables / "grid-neural-comparison-v3-seed-42-cp48.csv",
        tables / "grid-neural-comparison-v3-seed-1042.csv",
        tables / "grid-neural-comparison-v3-seed-2042.csv",
        tables / "grid-neural-comparison-v3.csv",
    ]
    lookup: dict[tuple[Any, ...], float] = {}
    for path in candidates:
        if not path.is_file():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("estimator") != "neural-cnn":
                    continue
                key = (
                    int(row["random-seed"]),
                    str(row["training-regime"]),
                    str(row["condition"]),
                    float(row["snr-db"]),
                )
                lookup.setdefault(key, float(row["nmse"]))
    return lookup


def _hybrid_predict(model: Any, device: Any, torch: Any, robust: np.ndarray, ls_grid: np.ndarray, snr_db: float) -> np.ndarray:
    robust_t = torch.as_tensor(complex_to_features(robust).astype(np.float32), device=device)
    ls_t = torch.as_tensor(complex_to_features(ls_grid).astype(np.float32), device=device)
    snr = torch.full((robust_t.shape[0],), float(snr_db), device=device)
    with torch.no_grad():
        prediction = model(robust_t, ls_t, snr)
    return features_to_complex(prediction.cpu().numpy())


def score_hybrid_condition(
    trained: dict[str, Any],
    name: str,
    overrides: dict[str, Any],
    *,
    axis: str,
    regime: str,
    seed: int,
    model_bundle: tuple[Any, Any, Any],
    learned_covariance: np.ndarray,
    v3_lookup: dict[tuple[Any, ...], float],
) -> list[Row]:
    """Score one v4 test condition and attach the released v3 CNN NMSE."""
    from .sionna_ofdm import GridSpec, simulate_grid_tensors, sparse_pilot_mask, squeeze_grid, to_numpy

    shifted = copy.deepcopy(trained)
    shifted["experiment"].update(overrides)
    spec = GridSpec.from_experiment(shifted["experiment"])
    num_samples = int(shifted["experiment"]["num-samples"])
    eval_seed = int(shifted["experiment"]["random-seed"])
    eval_batch = int(shifted["experiment"].get("evaluation-batch-size", num_samples))
    robust_covariances = _robust_covariances(shifted, spec)
    pilot_mask = sparse_pilot_mask(
        spec.num_ofdm_symbols,
        spec.num_subcarriers,
        spec.pilot_ofdm_symbol_indices,
        spec.pilot_subcarrier_spacing,
    )
    model, device, torch = model_bundle
    print(f"evaluating {regime} seed {seed}: {name}", flush=True)

    rows: list[Row] = []
    for snr_db in shifted["experiment"]["snr-db"]:
        totals: dict[str, list[float]] = {}
        for chunk_size, chunk_seed in _evaluation_chunks(num_samples, eval_seed, eval_batch):
            y, h_freq, no, resource_grid = simulate_grid_tensors(
                spec, float(snr_db), batch_size=chunk_size, seed=chunk_seed
            )
            h_true = to_numpy(h_freq)
            h_ls = grid_ls_estimate(y, no, resource_grid, interpolation_type="lin")
            h_learned = learned_grid_lmmse_estimate(
                squeeze_grid(h_ls), learned_covariance, pilot_mask, no
            )
            h_robust = grid_lmmse_estimate(
                y, no, resource_grid, spec, covariances=robust_covariances
            )
            if spec.cfo_normalized != 0.0:
                y_oracle, h_oracle, no_oracle, grid_oracle = simulate_grid_tensors(
                    spec,
                    float(snr_db),
                    batch_size=chunk_size,
                    seed=chunk_seed,
                    compensate_cfo=True,
                )
                h_hat_oracle = grid_lmmse_estimate(y_oracle, no_oracle, grid_oracle, spec)
                oracle_true = to_numpy(h_oracle)
            else:
                h_hat_oracle = grid_lmmse_estimate(y, no, resource_grid, spec)
                oracle_true = h_true
            h_hybrid = _hybrid_predict(
                model,
                device,
                torch,
                squeeze_grid(h_robust),
                squeeze_grid(h_ls),
                float(snr_db),
            )
            pairs = {
                "ls-lin": (h_true, h_ls),
                "lmmse-learned": (squeeze_grid(h_true), h_learned),
                "lmmse-robust": (h_true, h_robust),
                "lmmse-oracle": (oracle_true, h_hat_oracle),
                "neural-hybrid": (squeeze_grid(h_true), h_hybrid),
            }
            for estimator, (reference, estimate) in pairs.items():
                error = float(np.sum(np.abs(reference - estimate) ** 2))
                power = float(np.sum(np.abs(reference) ** 2))
                bucket = totals.setdefault(estimator, [0.0, 0.0])
                bucket[0] += error
                bucket[1] += power
        for estimator, (error, power) in totals.items():
            rows.append(
                {
                    "axis": axis,
                    "training-regime": regime,
                    "condition": name,
                    "random-seed": seed,
                    "cyclic-prefix-length": int(spec.cyclic_prefix_length),
                    "channel-model": str(spec.channel_kind),
                    "delay-spread-ns": float(spec.delay_spread_ns),
                    "cfo-normalized": float(spec.cfo_normalized),
                    "estimator": estimator,
                    "snr-db": float(snr_db),
                    "nmse": error / power,
                    "num-samples": num_samples,
                    "source": "v4-run",
                }
            )
        v3_key = (seed, regime, name, float(snr_db))
        if v3_key in v3_lookup:
            rows.append(
                {
                    "axis": axis,
                    "training-regime": regime,
                    "condition": name,
                    "random-seed": seed,
                    "cyclic-prefix-length": int(spec.cyclic_prefix_length),
                    "channel-model": str(spec.channel_kind),
                    "delay-spread-ns": float(spec.delay_spread_ns),
                    "cfo-normalized": float(spec.cfo_normalized),
                    "estimator": "neural-cnn-v3",
                    "snr-db": float(snr_db),
                    "nmse": float(v3_lookup[v3_key]),
                    "num-samples": num_samples,
                    "source": "v3-release",
                }
            )
    return rows


def _condition_done(rows: Sequence[Row], seed: int, regime: str, condition: str) -> bool:
    return any(
        int(row["random-seed"]) == seed
        and str(row["training-regime"]) == regime
        and str(row["condition"]) == condition
        for row in rows
    )


def run_hybrid_seed(
    base_config: dict[str, Any],
    seed: int,
    *,
    regimes: Iterable[str] | None = None,
    axes: Iterable[str] | None = None,
    prefixes: Iterable[int] | None = None,
    existing_rows: Sequence[Row] | None = None,
    on_progress: Any | None = None,
) -> list[Row]:
    """Train each hybrid regime for ``seed`` and score the v3 test grid."""
    import torch

    mismatch = base_config["mismatch"]
    regimes = list(regimes or mismatch.get("training-regimes", ["clean", "mixed"]))
    axes = list(axes or ("delay", "cfo"))
    prefixes = [int(value) for value in (prefixes or mismatch["cyclic-prefix-lengths"])]
    rows: list[Row] = list(existing_rows or [])
    v3_lookup = load_v3_cnn_lookup(base_config)

    for regime in regimes:
        for prefix in prefixes:
            run_name = f"{base_config['experiment']['name']}-{regime}-cp{prefix}-seed-{seed}"
            trained = build_hybrid_config(
                base_config,
                regime=regime,
                seed=seed,
                cyclic_prefix_length=prefix,
                run_name=run_name,
            )
            checkpoint = resolve_path(trained, trained["training"]["checkpoint-path"])
            if checkpoint.is_file():
                print(f"reusing checkpoint {checkpoint}", flush=True)
            else:
                print(f"training {run_name}", flush=True)
                train_hybrid(trained)

            hybrid_data = load_npz_dataset(
                resolve_path(trained, trained["training"]["hybrid-dataset-path"]),
                required_keys=("y_train",),
            )
            learned_covariance = fit_learned_covariance(features_to_complex(hybrid_data["y_train"]))
            architecture = grid_architecture_options(trained["training"])
            model = build_hybrid_estimator(
                int(trained["experiment"]["num-ofdm-symbols"]),
                int(trained["experiment"]["num-subcarriers"]),
                filters=int(trained["training"]["hidden-units"]),
                num_layers=int(trained["training"].get("num-layers", 4)),
                dilations=architecture["dilations"],
                snr_input=True,
                zero_init_output=False,
            )
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
            model.eval()
            bundle = (model, device, torch)

            pending: list[tuple[str, dict[str, Any], str]] = []
            if "delay" in axes:
                pending.extend((name, overrides, "delay") for name, overrides in delay_conditions(mismatch, prefix))
                if regime == "mixed":
                    pending.extend(
                        (name, overrides, "mixed-extra")
                        for name, overrides in mixed_extra_conditions(mismatch, prefix)
                    )
            if "cfo" in axes and regime == "clean":
                pending.extend((name, overrides, "cfo") for name, overrides in cfo_conditions(mismatch, prefix))
            for name, overrides, axis in pending:
                if _condition_done(rows, seed, regime, name):
                    print(f"skipping {regime} seed {seed}: {name}", flush=True)
                    continue
                rows.extend(
                    score_hybrid_condition(
                        trained,
                        name,
                        overrides,
                        axis=axis,
                        regime=regime,
                        seed=seed,
                        model_bundle=bundle,
                        learned_covariance=learned_covariance,
                        v3_lookup=v3_lookup,
                    )
                )
                if on_progress is not None:
                    on_progress(rows)
    return rows


def summarize_hybrid_rows(rows: Sequence[Row]) -> list[Row]:
    grouped: dict[tuple[str, str, str, float, str], list[float]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["axis"]),
                str(row["training-regime"]),
                str(row["condition"]),
                float(row["snr-db"]),
                str(row["estimator"]),
            )
        ].append(float(row["nmse"]))
    summary = []
    for (axis, regime, condition, snr_db, estimator), values in sorted(grouped.items()):
        summary.append(
            {
                "axis": axis,
                "training-regime": regime,
                "condition": condition,
                "snr-db": snr_db,
                "estimator": estimator,
                "nmse-mean": mean(values),
                "nmse-std": stdev(values) if len(values) > 1 else 0.0,
                "num-runs": len(values),
            }
        )
    return summary


def summarize_hybrid_margins(rows: Sequence[Row]) -> list[Row]:
    grouped: dict[tuple[str, str, str, int, float], dict[str, float]] = defaultdict(dict)
    meta: dict[tuple[str, str, str, float], dict[str, float | int | str]] = {}
    for row in rows:
        key = (
            str(row["axis"]),
            str(row["training-regime"]),
            str(row["condition"]),
            int(row["random-seed"]),
            float(row["snr-db"]),
        )
        grouped[key][str(row["estimator"])] = float(row["nmse"])
        meta[(key[0], key[1], key[2], key[4])] = {
            "cyclic-prefix-length": int(row["cyclic-prefix-length"]),
            "channel-model": str(row["channel-model"]),
            "delay-spread-ns": float(row["delay-spread-ns"]),
            "cfo-normalized": float(row["cfo-normalized"]),
        }

    buckets: dict[tuple[str, str, str, float], list[dict[str, float]]] = defaultdict(list)
    for (axis, regime, condition, _seed, snr_db), estimators in grouped.items():
        if "neural-hybrid" not in estimators:
            continue
        record = {"neural-hybrid": estimators["neural-hybrid"]}
        for name in REPORT_BASELINES:
            if name in estimators:
                record[name] = estimators[name]
        # cfo points are reported, but they are not counted as wins.
        record["hybrid-win"] = (
            0.0 if axis == "cfo" else (1.0 if hybrid_beats_classical(estimators) else 0.0)
        )
        buckets[(axis, regime, condition, snr_db)].append(record)

    summary = []
    for (axis, regime, condition, snr_db), records in sorted(buckets.items()):
        hybrid_values = [item["neural-hybrid"] for item in records]
        row: Row = {
            "axis": axis,
            "training-regime": regime,
            "condition": condition,
            "snr-db": snr_db,
            **meta[(axis, regime, condition, snr_db)],
            "hybrid-nmse-mean": mean(hybrid_values),
            "hybrid-win-count": int(sum(item["hybrid-win"] for item in records)),
            "num-seeds": len(records),
            "counted-as-win": 0 if axis == "cfo" else 1,
        }
        for baseline in REPORT_BASELINES:
            present = [item for item in records if baseline in item]
            gains = [
                100.0 * (item[baseline] - item["neural-hybrid"]) / item[baseline]
                for item in present
                if item[baseline] > 0
            ]
            row[f"gain-vs-{baseline}-percent-mean"] = mean(gains) if gains else ""
            if baseline == "lmmse-oracle":
                row["gap-to-oracle-mean"] = (
                    mean(item["neural-hybrid"] - item[baseline] for item in present)
                    if present
                    else ""
                )
        summary.append(row)
    return summary


def write_hybrid_outputs(
    base_config: dict[str, Any],
    rows: Sequence[Row],
    *,
    suffix: str = "",
) -> dict[str, Path]:
    name = str(base_config["experiment"]["name"])
    tag = f"{name}{suffix}"
    tables = resolve_path(base_config, base_config["output"]["tables-dir"])
    figures = resolve_path(base_config, base_config["output"]["figures-dir"])
    summary = summarize_hybrid_rows(rows)
    margins = summarize_hybrid_margins(rows)
    outputs = {
        "raw-table": write_metrics_table(rows, tables / f"{tag}.csv"),
        "summary-table": write_metrics_table(summary, tables / f"{tag}-summary.csv"),
        "margins-table": write_metrics_table(margins, tables / f"{tag}-margins.csv"),
    }
    try:
        outputs["figure"] = save_hybrid_headline(
            summary,
            figures / f"{tag}-headline.png",
            headline_snr_db=float(base_config["mismatch"].get("headline-snr-db", 5)),
        )
    except ValueError:
        pass
    return outputs


def run_hybrid_evaluation(
    config_path: str | Path,
    *,
    seeds: Iterable[int] = DEFAULT_SEEDS,
    regimes: Iterable[str] | None = None,
    axes: Iterable[str] | None = None,
    prefixes: Iterable[int] | None = None,
    smoke: bool = False,
    suffix: str = "",
) -> dict[str, Path]:
    base_config = load_config(config_path)
    if "mismatch" not in base_config:
        raise ValueError("The config needs a 'mismatch' block.")
    if smoke:
        base_config = apply_smoke_overrides(base_config)
        seeds = list(seeds)[:1] or [42]
        suffix = "-smoke"
    name = str(base_config["experiment"]["name"])
    raw_path = resolve_path(base_config, base_config["output"]["tables-dir"]) / f"{name}{suffix}.csv"
    rows = load_mismatch_rows(raw_path)
    # hybrid tables carry a source column; reload keeps it through **row.
    outputs: dict[str, Path] = {}

    def _progress(current: list[Row]) -> None:
        # write the raw table during a long run; summary and margins wait until
        # the seed finishes so every margin row has the same columns.
        tables = resolve_path(base_config, base_config["output"]["tables-dir"])
        write_metrics_table(current, tables / f"{name}{suffix}.csv")

    for seed in seeds:
        rows = run_hybrid_seed(
            base_config,
            int(seed),
            regimes=regimes,
            axes=axes,
            prefixes=prefixes,
            existing_rows=rows,
            on_progress=_progress,
        )
        outputs = write_hybrid_outputs(base_config, rows, suffix=suffix)
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Path to a config with a 'mismatch' block.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--regimes", nargs="+", choices=("clean", "mixed"))
    parser.add_argument("--axes", nargs="+", choices=("delay", "cfo"))
    parser.add_argument("--prefixes", type=int, nargs="+")
    parser.add_argument("--suffix", default="", help="Optional filename suffix, for example -seed-42.")
    parser.add_argument("--smoke", action="store_true", help="Run one seed on a reduced grid.")
    args = parser.parse_args(argv)
    outputs = run_hybrid_evaluation(
        args.config,
        seeds=args.seeds,
        regimes=args.regimes,
        axes=args.axes,
        prefixes=args.prefixes,
        smoke=args.smoke,
        suffix=args.suffix,
    )
    for kind, path in outputs.items():
        print(f"{kind}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
