"""Time the CNN and the learned LMMSE on one CPU thread, at each CNN width.

both timings start from ready-made least-squares pilot estimates. the CNN also
needs the LS-lin grid as input, and that interpolation is not timed. the learned
LMMSE uses precomputed weights, whose setup time is reported separately. timing
does not depend on the values, so random weights and channels are used.
"""

from pathlib import Path
import time

import numpy as np
import torch

from channel_estimation.config import load_config, resolve_path
from channel_estimation.evaluate import write_metrics_table
from channel_estimation.models import build_grid_estimator, count_parameters
from channel_estimation.sionna_ofdm import sparse_pilot_mask
from channel_estimation.train import grid_architecture_options

REPEATS = 200


def median_ms(function, repeats=REPEATS):
    for _ in range(10):
        function()
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        timings.append(time.perf_counter() - start)
    return 1000.0 * float(np.median(timings))


def main():
    torch.set_num_threads(1)
    config = load_config(Path(__file__).with_name("config.yaml"))
    experiment, training = config["experiment"], config["training"]
    symbols, subcarriers = experiment["num-ofdm-symbols"], experiment["num-subcarriers"]
    pilots = sparse_pilot_mask(
        symbols,
        subcarriers,
        tuple(experiment["pilot-ofdm-symbol-indices"]),
        experiment["pilot-subcarrier-spacing"],
    ).ravel()
    size, num_pilots = pilots.size, int(pilots.sum())
    generator = torch.Generator().manual_seed(0)

    # setup: solve for the weights at one SNR from a given covariance.
    samples = torch.randn(size, 2 * size, dtype=torch.complex64, generator=generator)
    covariance = samples @ samples.mH / (2 * size)
    grid_pilot = covariance[:, pilots]
    regularized = grid_pilot[pilots] + 0.1 * torch.eye(num_pilots)

    def solve():
        return torch.linalg.solve(regularized, grid_pilot, left=False)

    setup_ms = median_ms(solve, 20)
    weight = solve()

    rows = []
    with torch.inference_mode():
        for batch in (1, 32):
            pilot_values = torch.randn(
                batch, num_pilots, dtype=torch.complex64, generator=generator
            )
            rows.append(
                {
                    "estimator": "lmmse-learned",
                    "filters": "",
                    "stored-real-values": 2 * size * num_pilots,
                    "real-multiplies-per-grid": 4 * size * num_pilots,
                    "batch-size": batch,
                    "latency-ms-per-grid": median_ms(lambda: pilot_values @ weight.mT)
                    / batch,
                    "setup-ms-per-snr": setup_ms,
                }
            )
            grid = torch.randn(batch, symbols, subcarriers, 2, generator=generator)
            snr = torch.zeros(batch)
            for filters in config["ablation"]["filters"]:
                model = build_grid_estimator(
                    symbols,
                    subcarriers,
                    filters=filters,
                    num_layers=training["num-layers"],
                    **grid_architecture_options(training),
                ).eval()
                kernels = sum(p.numel() for p in model.parameters() if p.ndim == 4)
                rows.append(
                    {
                        "estimator": "neural-cnn",
                        "filters": filters,
                        "stored-real-values": count_parameters(model),
                        "real-multiplies-per-grid": kernels * size,
                        "batch-size": batch,
                        "latency-ms-per-grid": median_ms(lambda: model(grid, snr))
                        / batch,
                        "setup-ms-per-snr": "",
                    }
                )
    tables = resolve_path(config, config["output"]["tables-dir"])
    path = tables / f"{config['experiment']['name']}-latency.csv"
    print(f"latency-table: {write_metrics_table(rows, path)}")


if __name__ == "__main__":
    main()
