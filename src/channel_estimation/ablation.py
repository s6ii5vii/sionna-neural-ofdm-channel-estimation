"""Training-set-size and model-size ablation against the learned LMMSE.

for each seed one full dataset is generated. the CNN and the ``lmmse-learned``
baseline are then refitted on nested random subsets of it, and the CNN is also
retrained at several widths on the full set. every CNN gets about the same number
of gradient steps, so a small training set is not confused with short training.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Sequence

import numpy as np

from .config import load_config, resolve_path
from .dataset import load_npz_dataset, save_npz_dataset
from .evaluate import evaluate_grid_baselines, write_metrics_table
from .plotting import save_nmse_ablation
from .sweep import build_sweep_config
from .train import ensure_dataset, train_model

# grid generation seeds batch ``i`` with ``random-seed + i``, so seeds must differ
# by more than the number of batches for their training channels to be independent.
DEFAULT_ABLATION_SEEDS = (42, 1042, 2042)

Row = dict[str, Any]


def subset_dataset(data: dict[str, Any], num_train: int, seed: int) -> dict[str, Any]:
    """Keep ``num_train`` training grids and the same fraction of validation grids.

    for one seed the subsets are nested, and the full size returns the data
    unchanged. the test split is always kept whole.
    """
    total = len(data["x_train"])
    if not 0 < num_train <= total:
        raise ValueError(f"num_train must be between 1 and {total}.")
    num_val = max(1, round(len(data["x_val"]) * num_train / total))
    subset = {key: value for key, value in data.items() if key != "metadata_json"}
    rng = np.random.default_rng(seed)
    for split, count in (("train", num_train), ("val", num_val)):
        keep = np.sort(rng.permutation(len(data[f"x_{split}"]))[:count])
        for prefix in ("x", "y", "snr_db"):
            key = f"{prefix}_{split}"
            if key in data:
                subset[key] = np.asarray(data[key])[keep]
    return subset


def build_ablation_points(config: dict[str, Any]) -> list[tuple[int, int]]:
    """Return the distinct ``(train samples, filters)`` pairs to train."""
    sizes, widths = config["ablation"]["train-samples"], config["ablation"]["filters"]
    base_width = int(config["training"]["hidden-units"])
    points = [(int(size), base_width) for size in sizes]
    points += [(max(sizes), int(width)) for width in widths]
    return list(dict.fromkeys(points))


def seed_config(base_config: dict[str, Any], seed: int) -> dict[str, Any]:
    """Return the full-size config for one seed."""
    return build_sweep_config(
        base_config,
        channel_model=str(base_config["experiment"].get("channel-model", "tdl-a")),
        seed=seed,
        run_name=f"{base_config['experiment']['name']}-ablation-seed-{seed}",
    )


def run_ablation_point(
    config: dict[str, Any], *, seed: int, num_train: int, filters: int
) -> list[Row]:
    """Fit both learned estimators at one size and score them at every SNR.

    ``config`` comes from ``seed_config`` and its full dataset must exist.
    """
    data = load_npz_dataset(resolve_path(config, config["training"]["dataset-path"]))
    full_size = len(data["x_train"])
    name = f"{config['experiment']['name']}-n{num_train}-f{filters}"
    point = copy.deepcopy(config)
    point["experiment"]["name"] = name
    # the size budget is what this ablation varies.
    point["experiment"].pop("model-parameter-target", None)
    training = point["training"]
    # the subset is written here, so train_model must not regenerate it.
    del training["dataset-generation"]
    training["dataset-path"] = f"data/{name}-dataset.npz"
    training["checkpoint-path"] = f"results/checkpoints/{name}.pt"
    training["hidden-units"] = point["neural"]["filters"] = filters
    point["neural"]["checkpoint-path"] = training["checkpoint-path"]
    batch = int(training["batch-size"])
    steps = int(training["epochs"]) * -(-full_size // batch)
    training["epochs"] = max(1, round(steps / -(-num_train // batch)))

    subset_path = save_npz_dataset(
        resolve_path(point, training["dataset-path"]),
        subset_dataset(data, num_train, seed),
    )
    print(f"training {name} for {training['epochs']} epochs", flush=True)
    try:
        checkpoint = train_model(point)
        scores = evaluate_grid_baselines(point, sionna_lmmse=False)
    finally:
        subset_path.unlink()
    report = json.loads(checkpoint.with_suffix(".report.json").read_text())
    return [
        {
            "random-seed": seed,
            "num-train": num_train,
            "filters": filters,
            "parameter-count": report["parameter-count"],
            **row,
        }
        for row in scores
    ]


def summarize_ablation_rows(config: dict[str, Any], rows: Sequence[Row]) -> list[Row]:
    """Average over seeds, listing each run under the axis or axes it belongs to."""
    largest = max(config["ablation"]["train-samples"])
    axes = {
        "train-samples": lambda r: r["filters"] == config["training"]["hidden-units"]
        and r["num-train"] in config["ablation"]["train-samples"],
        "filters": lambda r: r["num-train"] == largest
        and r["filters"] in config["ablation"]["filters"],
    }
    summary: list[Row] = []
    keys = ("num-train", "filters", "parameter-count", "snr-db", "estimator")
    for ablation, belongs in axes.items():
        grouped: dict[tuple[Any, ...], list[float]] = defaultdict(list)
        for row in rows:
            if belongs(row):
                grouped[tuple(row[key] for key in keys)].append(float(row["nmse"]))
        for group, values in sorted(grouped.items()):
            summary.append(
                {
                    "ablation": ablation,
                    **dict(zip(keys, group)),
                    "nmse-mean": mean(values),
                    "nmse-std": stdev(values) if len(values) > 1 else 0.0,
                    "num-runs": len(values),
                }
            )
    return summary


def write_ablation_outputs(
    base_config: dict[str, Any], rows: Sequence[Row]
) -> dict[str, Path]:
    """Write the raw and summary tables and the figure."""
    name = f"{base_config['experiment']['name']}-ablation"
    tables = resolve_path(base_config, base_config["output"]["tables-dir"])
    figures = resolve_path(base_config, base_config["output"]["figures-dir"])
    summary = summarize_ablation_rows(base_config, rows)
    return {
        "raw-table": write_metrics_table(rows, tables / f"{name}.csv"),
        "summary-table": write_metrics_table(summary, tables / f"{name}-summary.csv"),
        "figure": save_nmse_ablation(summary, figures / f"{name}-nmse.png"),
    }


def run_ablation(
    config_path: str | Path, *, seeds: Iterable[int] = DEFAULT_ABLATION_SEEDS
) -> dict[str, Path]:
    """Run every ablation point for every seed."""
    base_config = load_config(config_path)
    if "ablation" not in base_config:
        raise ValueError("The config needs an 'ablation' block.")
    rows: list[Row] = []
    for seed in seeds:
        config = seed_config(base_config, int(seed))
        ensure_dataset(config)
        for num_train, filters in build_ablation_points(base_config):
            rows.extend(
                run_ablation_point(
                    config, seed=int(seed), num_train=num_train, filters=filters
                )
            )
    return write_ablation_outputs(base_config, rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Config with an 'ablation' block.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_ABLATION_SEEDS),
        help="Random seeds; space them by more than the number of dataset batches.",
    )
    args = parser.parse_args(argv)
    for kind, path in run_ablation(args.config, seeds=args.seeds).items():
        print(f"{kind}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
