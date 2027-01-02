"""Out-of-distribution evaluation: train once, then test on shifted channels.

unlike the validation sweep, which retrains the CNN for every channel model, this
trains one CNN per seed on the configured channel and scores that same
checkpoint under every condition in the config's ``ood`` block. the
``lmmse-learned`` baseline is likewise fitted once, on the same training data.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any, Iterable, Sequence

from .config import load_config, resolve_path
from .evaluate import evaluate_grid_baselines, write_metrics_table
from .plotting import save_nmse_sweep_comparison
from .sweep import (
    DEFAULT_SEEDS,
    build_sweep_config,
    summarize_all_margins,
    summarize_estimator_rows,
)
from .train import train_model


def apply_training_regime(config: dict[str, Any], regime: str) -> dict[str, Any]:
    """Return a copy whose dataset generation matches ``clean`` or ``mixed``.

    clean training keeps the configured delay spread. mixed training draws one
    delay spread per batch from the mismatch block, defaulting to 100-1000 ns.
    """
    if regime not in ("clean", "mixed"):
        raise ValueError("training regime must be 'clean' or 'mixed'.")
    updated = copy.deepcopy(config)
    generation = updated.get("training", {}).get("dataset-generation")
    if not isinstance(generation, dict):
        return updated
    if regime == "clean":
        generation.pop("delay-spread-ns", None)
        generation.pop("cfo-normalized", None)
        return updated
    mismatch = updated.get("mismatch") or {}
    mixed = mismatch.get("mixed-delay-spread-ns", [100, 1000])
    generation["delay-spread-ns"] = [float(mixed[0]), float(mixed[1])]
    return updated


def build_ood_configs(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return one evaluation config per condition, sharing data and checkpoint."""
    if "ood" not in config:
        raise ValueError("The config needs an 'ood' block.")
    regime = str(config["ood"].get("training-regime", "clean"))
    trained = apply_training_regime(config, regime)
    configs = {}
    for name, overrides in trained["ood"]["conditions"].items():
        shifted = copy.deepcopy(trained)
        shifted["experiment"].update(overrides)
        configs[name] = shifted
    return configs


def run_ood_seed(
    base_config: dict[str, Any], seed: int
) -> list[dict[str, float | int | str]]:
    """Train once for ``seed`` and score every condition without retraining."""
    channel_model = str(base_config["experiment"].get("channel-model", "tdl-a"))
    regime = str(base_config.get("ood", {}).get("training-regime", "clean"))
    config = build_sweep_config(
        apply_training_regime(base_config, regime),
        channel_model=channel_model,
        seed=seed,
        run_name=f"{base_config['experiment']['name']}-ood-seed-{seed}",
    )
    print(f"training seed {seed}", flush=True)
    train_model(config)
    rows: list[dict[str, float | int | str]] = []
    for name, shifted in build_ood_configs(config).items():
        print(f"evaluating seed {seed}: {name}", flush=True)
        for row in evaluate_grid_baselines(shifted):
            rows.append({"condition": name, "random-seed": seed, **row})
    return rows


def write_ood_outputs(
    base_config: dict[str, Any], rows: Sequence[dict[str, float | int | str]]
) -> dict[str, Path]:
    """Write raw, summary, and margin tables plus one figure panel per condition."""
    name = f"{base_config['experiment']['name']}-ood"
    tables = resolve_path(base_config, base_config["output"]["tables-dir"])
    figures = resolve_path(base_config, base_config["output"]["figures-dir"])
    summary = summarize_estimator_rows(rows, group_key="condition")
    margins = summarize_all_margins(rows, group_key="condition")
    return {
        "raw-table": write_metrics_table(rows, tables / f"{name}.csv"),
        "summary-table": write_metrics_table(summary, tables / f"{name}-summary.csv"),
        "margins-table": write_metrics_table(margins, tables / f"{name}-margins.csv"),
        "figure": save_nmse_sweep_comparison(
            summary,
            figures / f"{name}-nmse.png",
            title="NMSE under channel shift, without retraining",
            group_key="condition",
        ),
    }


def run_ood_evaluation(
    config_path: str | Path, *, seeds: Iterable[int] = DEFAULT_SEEDS
) -> dict[str, Path]:
    """Run the out-of-distribution evaluation for every seed."""
    base_config = load_config(config_path)
    if "ood" not in base_config:
        raise ValueError("The config needs an 'ood' block.")
    rows: list[dict[str, float | int | str]] = []
    for seed in seeds:
        rows.extend(run_ood_seed(base_config, int(seed)))
    return write_ood_outputs(base_config, rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Path to a config with an 'ood' block.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Random seeds; one CNN is trained per seed.",
    )
    args = parser.parse_args(argv)
    for kind, path in run_ood_evaluation(args.config, seeds=args.seeds).items():
        print(f"{kind}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
