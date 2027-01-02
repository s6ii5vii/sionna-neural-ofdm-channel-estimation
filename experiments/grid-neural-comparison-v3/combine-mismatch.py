"""Combine the v3 mismatch results for seeds 42, 1042, and 2042.

this script only reads saved tables; it does not train or run simulations.
"""

from pathlib import Path

from channel_estimation.config import load_config, resolve_path
from channel_estimation.mismatch import load_mismatch_rows, write_mismatch_outputs


def main() -> int:
    config_path = Path(__file__).with_name("config.yaml")
    config = load_config(config_path)
    tables = resolve_path(config, config["output"]["tables-dir"])
    name = str(config["experiment"]["name"])
    sources = [tables / f"{name}{suffix}.csv" for suffix in ("", "-seed-42-cp48", "-seed-1042", "-seed-2042")]

    rows = []
    seen = set()
    for source in sources:
        loaded = load_mismatch_rows(source)
        if not loaded:
            raise FileNotFoundError(f"Missing or empty mismatch table: {source}")
        for row in loaded:
            key = (
                row["axis"],
                row["training-regime"],
                row["condition"],
                row["random-seed"],
                row["snr-db"],
                row["estimator"],
            )
            if key in seen:
                raise ValueError(f"Duplicate mismatch row in {source}: {key}")
            seen.add(key)
            rows.append(row)

    expected = {int(seed) for seed in config["mismatch"]["seeds"]}
    actual = {int(row["random-seed"]) for row in rows}
    if actual != expected:
        raise ValueError(f"Expected seeds {sorted(expected)}, found {sorted(actual)}.")

    outputs = write_mismatch_outputs(config, rows, suffix="-3seed")
    if "figure" not in outputs:
        raise RuntimeError("The combined headline figure was not written.")
    for kind, path in outputs.items():
        print(f"{kind}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
