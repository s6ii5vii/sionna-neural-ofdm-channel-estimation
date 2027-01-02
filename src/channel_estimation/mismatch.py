"""v3 mismatch sweeps: delay spread, cyclic prefix, mixed training, and cfo.

one CNN and one learned lmmse are trained per seed and training regime, then
scored without retraining. the CNN wins a point only when its NMSE is strictly
below the best of learned lmmse, robust lmmse, and ls-lin.
"""

from __future__ import annotations

import argparse
import copy
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Sequence

from .config import load_config, resolve_path, validate_config
from .evaluate import evaluate_grid_baselines, write_metrics_table
from .ood import apply_training_regime
from .plotting import save_mismatch_headline
from .sweep import DEFAULT_SEEDS, EVALUATION_SEED_OFFSET, MODEL_SEED_OFFSET
from .train import train_model

CLASSICAL_WIN_BASELINES = ("lmmse-learned", "lmmse-robust", "ls-lin")
REPORT_BASELINES = ("ls-lin", "lmmse-learned", "lmmse-robust", "lmmse-oracle")
Row = dict[str, float | int | str]


def _safe_token(value: object) -> str:
    return str(value).replace(".", "p").replace("_", "-")


def cnn_beats_classical(nmse_by_estimator: dict[str, float]) -> bool:
    """Return true only if the CNN beats learned lmmse, robust lmmse, and ls-lin."""
    missing = [name for name in (*CLASSICAL_WIN_BASELINES, "neural-cnn") if name not in nmse_by_estimator]
    if missing:
        raise ValueError(f"Missing estimators {missing} when scoring a CNN win.")
    cnn = float(nmse_by_estimator["neural-cnn"])
    best_classical = min(float(nmse_by_estimator[name]) for name in CLASSICAL_WIN_BASELINES)
    return cnn < best_classical


def build_regime_config(
    base_config: dict[str, Any],
    *,
    regime: str,
    seed: int,
    cyclic_prefix_length: int,
    run_name: str,
) -> dict[str, Any]:
    """Return an isolated training config for one regime, seed, and prefix length."""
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
    training["model-seed"] = seed + MODEL_SEED_OFFSET
    generation = training.get("dataset-generation")
    if isinstance(generation, dict):
        generation["random-seed"] = seed

    neural = config.get("neural")
    if isinstance(neural, dict):
        neural["checkpoint-path"] = training["checkpoint-path"]

    validate_config(config)
    return config


def delay_conditions(mismatch: dict[str, Any], cyclic_prefix_length: int) -> list[tuple[str, dict[str, Any]]]:
    """Return delay-spread test conditions for one cyclic-prefix length."""
    conditions: list[tuple[str, dict[str, Any]]] = []
    for delay in mismatch["delay-spread-ns"]:
        name = f"tdl-a-{int(delay)}ns-cp{cyclic_prefix_length}"
        conditions.append(
            (
                name,
                {
                    "channel-model": "tdl-a",
                    "delay-spread-ns": float(delay),
                    "cyclic-prefix-length": int(cyclic_prefix_length),
                    "channel-path": "time",
                    "cfo-normalized": 0.0,
                },
            )
        )
    for delay in mismatch.get("extra-tdl-c-delay-spread-ns", []):
        name = f"tdl-c-{int(delay)}ns-cp{cyclic_prefix_length}"
        conditions.append(
            (
                name,
                {
                    "channel-model": "tdl-c",
                    "delay-spread-ns": float(delay),
                    "cyclic-prefix-length": int(cyclic_prefix_length),
                    "channel-path": "time",
                    "cfo-normalized": 0.0,
                },
            )
        )
    return conditions


def mixed_extra_conditions(mismatch: dict[str, Any], cyclic_prefix_length: int) -> list[tuple[str, dict[str, Any]]]:
    """Return the extra tdl-b/tdl-c tests used after mixed training."""
    delay = float(mismatch.get("mixed-extra-delay-spread-ns", 300))
    conditions = []
    for profile in mismatch.get("mixed-extra-profiles", []):
        name = f"{profile}-{int(delay)}ns-cp{cyclic_prefix_length}"
        conditions.append(
            (
                name,
                {
                    "channel-model": str(profile),
                    "delay-spread-ns": delay,
                    "cyclic-prefix-length": int(cyclic_prefix_length),
                    "channel-path": "time",
                    "cfo-normalized": 0.0,
                },
            )
        )
    return conditions


def cfo_conditions(mismatch: dict[str, Any], cyclic_prefix_length: int) -> list[tuple[str, dict[str, Any]]]:
    """Return cfo test conditions on the clean training channel."""
    conditions = []
    for cfo in mismatch["cfo-normalized"]:
        name = f"cfo-{_safe_token(cfo)}-cp{cyclic_prefix_length}"
        conditions.append(
            (
                name,
                {
                    "channel-model": "tdl-a",
                    "delay-spread-ns": 300.0,
                    "cyclic-prefix-length": int(cyclic_prefix_length),
                    "channel-path": "time",
                    "cfo-normalized": float(cfo),
                },
            )
        )
    return conditions


def _score_condition(
    trained: dict[str, Any],
    name: str,
    overrides: dict[str, Any],
    *,
    axis: str,
    regime: str,
    seed: int,
) -> list[Row]:
    shifted = copy.deepcopy(trained)
    shifted["experiment"].update(overrides)
    print(f"evaluating {regime} seed {seed}: {name}", flush=True)
    rows: list[Row] = []
    for row in evaluate_grid_baselines(shifted):
        rows.append(
            {
                "axis": axis,
                "training-regime": regime,
                "condition": name,
                "random-seed": seed,
                "cyclic-prefix-length": int(shifted["experiment"]["cyclic-prefix-length"]),
                "channel-model": str(shifted["experiment"]["channel-model"]),
                "delay-spread-ns": float(shifted["experiment"]["delay-spread-ns"]),
                "cfo-normalized": float(shifted["experiment"].get("cfo-normalized", 0.0)),
                **row,
            }
        )
    return rows


def _condition_done(rows: Sequence[Row], seed: int, regime: str, condition: str) -> bool:
    """Return true when this seed, regime, and condition already have scores."""
    return any(
        int(row["random-seed"]) == seed
        and str(row["training-regime"]) == regime
        and str(row["condition"]) == condition
        for row in rows
    )


def load_mismatch_rows(path: Path) -> list[Row]:
    """Load a previously written raw mismatch table, or an empty list."""
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    parsed: list[Row] = []
    for row in rows:
        parsed.append(
            {
                **row,
                "random-seed": int(row["random-seed"]),
                "cyclic-prefix-length": int(float(row["cyclic-prefix-length"])),
                "delay-spread-ns": float(row["delay-spread-ns"]),
                "cfo-normalized": float(row["cfo-normalized"]),
                "snr-db": float(row["snr-db"]),
                "nmse": float(row["nmse"]),
                "num-samples": int(float(row["num-samples"])),
            }
        )
    return parsed


def run_mismatch_seed(
    base_config: dict[str, Any],
    seed: int,
    *,
    regimes: Iterable[str] | None = None,
    axes: Iterable[str] | None = None,
    prefixes: Iterable[int] | None = None,
    existing_rows: Sequence[Row] | None = None,
    on_progress: Any | None = None,
) -> list[Row]:
    """Train each requested regime for ``seed`` and score the selected axes."""
    mismatch = base_config["mismatch"]
    regimes = list(regimes or mismatch.get("training-regimes", ["clean", "mixed"]))
    axes = list(axes or ("delay", "cfo"))
    prefixes = [int(value) for value in (prefixes or mismatch["cyclic-prefix-lengths"])]
    rows: list[Row] = list(existing_rows or [])

    for regime in regimes:
        for prefix in prefixes:
            run_name = (
                f"{base_config['experiment']['name']}-{regime}-cp{prefix}-seed-{seed}"
            )
            trained = build_regime_config(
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
                train_model(trained)

            pending: list[tuple[str, dict[str, Any], str]] = []
            if "delay" in axes:
                pending.extend(
                    (name, overrides, "delay")
                    for name, overrides in delay_conditions(mismatch, prefix)
                )
                if regime == "mixed":
                    pending.extend(
                        (name, overrides, "mixed-extra")
                        for name, overrides in mixed_extra_conditions(mismatch, prefix)
                    )
            if "cfo" in axes and regime == "clean":
                pending.extend(
                    (name, overrides, "cfo")
                    for name, overrides in cfo_conditions(mismatch, prefix)
                )
            for name, overrides, axis in pending:
                if _condition_done(rows, seed, regime, name):
                    print(f"skipping {regime} seed {seed}: {name}", flush=True)
                    continue
                rows.extend(
                    _score_condition(
                        trained,
                        name,
                        overrides,
                        axis=axis,
                        regime=regime,
                        seed=seed,
                    )
                )
                if on_progress is not None:
                    on_progress(rows)
    return rows


def summarize_mismatch_rows(rows: Sequence[Row]) -> list[Row]:
    """Average NMSE by axis, regime, condition, SNR, and estimator."""
    grouped: dict[tuple[str, str, str, float, str], list[float]] = defaultdict(list)
    for row in rows:
        key = (
            str(row["axis"]),
            str(row["training-regime"]),
            str(row["condition"]),
            float(row["snr-db"]),
            str(row["estimator"]),
        )
        grouped[key].append(float(row["nmse"]))

    summary: list[Row] = []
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


def summarize_mismatch_margins(rows: Sequence[Row]) -> list[Row]:
    """Report CNN gain against each baseline, gap to oracle, and win counts."""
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
        if "neural-cnn" not in estimators:
            continue
        record = {"neural-cnn": estimators["neural-cnn"]}
        for name in REPORT_BASELINES:
            if name in estimators:
                record[name] = estimators[name]
        record["cnn-win"] = 1.0 if cnn_beats_classical(estimators) else 0.0
        buckets[(axis, regime, condition, snr_db)].append(record)

    summary: list[Row] = []
    for (axis, regime, condition, snr_db), records in sorted(buckets.items()):
        info = meta[(axis, regime, condition, snr_db)]
        cnn_values = [item["neural-cnn"] for item in records]
        row: Row = {
            "axis": axis,
            "training-regime": regime,
            "condition": condition,
            "snr-db": snr_db,
            **info,
            "cnn-nmse-mean": mean(cnn_values),
            "cnn-win-count": int(sum(item["cnn-win"] for item in records)),
            "num-seeds": len(records),
        }
        for baseline in REPORT_BASELINES:
            present = [item for item in records if baseline in item]
            if not present:
                continue
            gains = [
                100.0 * (item[baseline] - item["neural-cnn"]) / item[baseline]
                for item in present
                if item[baseline] > 0
            ]
            row[f"gain-vs-{baseline}-percent-mean"] = mean(gains) if gains else 0.0
            if baseline == "lmmse-oracle":
                gaps = [item["neural-cnn"] - item[baseline] for item in present]
                row["gap-to-oracle-mean"] = mean(gaps)
        summary.append(row)
    return summary


def write_mismatch_outputs(
    base_config: dict[str, Any],
    rows: Sequence[Row],
    *,
    suffix: str = "",
) -> dict[str, Path]:
    """Write raw, summary, and margin tables plus the headline figure."""
    name = str(base_config["experiment"]["name"])
    tag = f"{name}{suffix}"
    tables = resolve_path(base_config, base_config["output"]["tables-dir"])
    figures = resolve_path(base_config, base_config["output"]["figures-dir"])
    summary = summarize_mismatch_rows(rows)
    margins = summarize_mismatch_margins(rows)
    outputs = {
        "raw-table": write_metrics_table(rows, tables / f"{tag}.csv"),
        "summary-table": write_metrics_table(summary, tables / f"{tag}-summary.csv"),
        "margins-table": write_metrics_table(margins, tables / f"{tag}-margins.csv"),
    }
    figure_path = figures / f"{tag}-headline.png"
    try:
        outputs["figure"] = save_mismatch_headline(
            summary,
            figure_path,
            headline_snr_db=float(base_config["mismatch"].get("headline-snr-db", 5)),
        )
    except ValueError:
        # a smoke run may not contain both training regimes or the headline snr.
        pass
    return outputs


def apply_smoke_overrides(config: dict[str, Any]) -> dict[str, Any]:
    """Shrink the v3 sweep so a short pipeline check can finish on cpu."""
    smoke = copy.deepcopy(config)
    smoke["experiment"]["num-samples"] = 16
    smoke["experiment"]["evaluation-batch-size"] = 16
    smoke["training"]["epochs"] = 2
    smoke["training"]["dataset-generation"]["num-samples"] = 64
    smoke["training"]["dataset-generation"]["batch-size"] = 16
    smoke["mismatch"]["delay-spread-ns"] = [300, 1000]
    smoke["mismatch"]["extra-tdl-c-delay-spread-ns"] = [1000]
    smoke["mismatch"]["cyclic-prefix-lengths"] = [6]
    smoke["mismatch"]["cfo-normalized"] = [0.0, 0.1]
    smoke["mismatch"]["mixed-extra-profiles"] = ["tdl-c"]
    smoke["experiment"]["snr-db"] = [5]
    validate_config(smoke)
    return smoke


def run_mismatch_evaluation(
    config_path: str | Path,
    *,
    seeds: Iterable[int] = DEFAULT_SEEDS,
    regimes: Iterable[str] | None = None,
    axes: Iterable[str] | None = None,
    prefixes: Iterable[int] | None = None,
    smoke: bool = False,
    suffix: str = "",
) -> dict[str, Path]:
    """Run the v3 mismatch sweeps and write tables and the headline figure."""
    base_config = load_config(config_path)
    if "mismatch" not in base_config:
        raise ValueError("The config needs a 'mismatch' block.")
    if smoke:
        base_config = apply_smoke_overrides(base_config)
        seeds = list(seeds)[:1] or [42]
    if smoke:
        suffix = "-smoke"
    name = str(base_config["experiment"]["name"])
    raw_path = (
        resolve_path(base_config, base_config["output"]["tables-dir"]) / f"{name}{suffix}.csv"
    )
    rows = load_mismatch_rows(raw_path)
    outputs: dict[str, Path] = {}

    def _progress(current: list[Row]) -> None:
        write_mismatch_outputs(base_config, current, suffix=suffix)

    for seed in seeds:
        rows = run_mismatch_seed(
            base_config,
            int(seed),
            regimes=regimes,
            axes=axes,
            prefixes=prefixes,
            existing_rows=rows,
            on_progress=_progress,
        )
        # write after every seed so a long run keeps the rows already scored.
        outputs = write_mismatch_outputs(base_config, rows, suffix=suffix)
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Path to a config with a 'mismatch' block.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--regimes", nargs="+", choices=("clean", "mixed"))
    parser.add_argument("--axes", nargs="+", choices=("delay", "cfo"))
    parser.add_argument("--prefixes", type=int, nargs="+")
    parser.add_argument(
        "--suffix",
        default="",
        help="Optional filename suffix, for example -seed-42-cp48.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one seed on a reduced grid to check the pipeline.",
    )
    args = parser.parse_args(argv)
    outputs = run_mismatch_evaluation(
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
