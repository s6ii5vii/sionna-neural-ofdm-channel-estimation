# Lightweight Neural OFDM Channel Estimation

Can a small neural network beat classical estimators at OFDM (orthogonal
frequency-division multiplexing) channel estimation when pilots, training data, and
compute are limited? This repository compares a small CNN (convolutional neural network)
with LS (least-squares) and LMMSE (linear minimum mean squared error) estimators on
standard 3GPP TDL (tapped delay line) channels, simulated with NVIDIA Sionna.

**Short answer:** not when test and training channels match. An LMMSE whose covariance is
learned from the CNN's own training data wins at every SNR (signal-to-noise ratio),
training-set size, and model size tested, and needs far less compute. The CNN is more
robust when the channel's delay spread is much longer than in training, and it always
beats plain LS interpolation when the channels match.

The full write-up is in [`docs/report.md`](docs/report.md). Complete tables and
provenance are in [`docs/results.md`](docs/results.md).

## Repository structure

```text
src/channel_estimation/   Python package: simulation, estimators, training, evaluation
experiments/              experiment configurations and runners
notebooks/                Colab notebook that runs everything on a GPU
results/                  committed figures and tables
docs/                     report and full results
tests/                    unit tests
```

## Quickstart

Python 3.11, 3.12, or 3.13 is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[ml,test]"
python -m pytest
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

The `ml` extra installs PyTorch and Sionna 2.x, which the experiments need. Without it,
only the NumPy parts and most tests run, which is what CI (continuous integration) does.
A GPU helps but is not required. To run on Colab instead, open
[`notebooks/colab-grid-comparison.ipynb`](notebooks/colab-grid-comparison.ipynb).

## Estimators

| Name in tables | What it knows |
| --- | --- |
| `ls-nn`, `ls-lin` | pilots only; nearest-neighbour or linear interpolation |
| `lmmse` | the true channel statistics |
| `lmmse-mismatched` | wrong channel statistics (TDL-A, 100 ns, no mobility) |
| `lmmse-learned` | a covariance estimated from the CNN's training channels |
| `neural-cnn` | the same training channels; refines the `ls-lin` estimate |

The score is NMSE (normalized mean squared error) over the full grid; lower is better.

## Main experiment (v2)

The channel has 144 subcarriers, 300 ns delay spread, and 200 Hz maximum Doppler, with
pilots on 3.7% of the grid. The CNN has 29,218 parameters and trains across -5 to 15 dB.

```bash
python -m channel_estimation.train experiments/grid-neural-comparison-v2/config.yaml
python experiments/grid-neural-comparison-v2/run-experiment.py
python experiments/grid-neural-comparison-v2/run-sweep.py
```

The first two commands train and score one model; the third runs all profiles and seeds.
Training one CNN takes a few minutes on a CPU. Scoring is slower because of Sionna's
LMMSE and needs about 8 GB of memory, so do not score several seeds at once on a small
machine. Runs write to `results/`.

### Sweep: trained and tested on the same profile

Mean NMSE at 5 dB over three seeds:

| Trained and tested on | LS-lin | LMMSE, true statistics | LMMSE, mismatched | LMMSE, learned | CNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| TDL-A, 5 dB | 0.2017 | 0.0416 | 0.1530 | 0.0372 | 0.0507 |
| TDL-B, 5 dB | 0.2013 | 0.0414 | 0.1238 | 0.0379 | 0.0509 |
| TDL-C, 5 dB | 0.2004 | 0.0422 | 0.0871 | 0.0383 | 0.0503 |

The learned LMMSE beats the CNN on every profile, SNR, and seed. The CNN beats
LS-lin everywhere.

### Test on unseen channels without retraining

```bash
python experiments/grid-neural-comparison-v2/run-ood.py --seeds 42 1042 2042
```

This trains one CNN per seed on TDL-A (300 ns, 200 Hz), then scores it under the
conditions in the config's `ood` block. Mean NMSE at 5 dB over three seeds:

| Test condition (no retraining) | LS-lin | LMMSE, true statistics | LMMSE, mismatched | LMMSE, learned | CNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| in-distribution, 5 dB | 0.2017 | 0.0416 | 0.1530 | 0.0372 | 0.0507 |
| profile-tdl-b, 5 dB | 0.2013 | 0.0414 | 0.1238 | 0.0535 | 0.0512 |
| profile-tdl-c, 5 dB | 0.2004 | 0.0422 | 0.0871 | 0.0571 | 0.0536 |
| delay-100ns, 5 dB | 0.2022 | 0.0227 | 0.0324 | 0.0473 | 0.0473 |
| delay-1000ns, 5 dB | 0.2361 | 0.0631 | 0.3462 | 0.2384 | 0.1790 |
| doppler-0hz, 5 dB | 0.2003 | 0.0330 | 0.1386 | 0.0339 | 0.0453 |
| doppler-400hz, 5 dB | 0.2037 | 0.0477 | 0.1936 | 0.0470 | 0.0660 |
| delay-1000ns-doppler-400hz, 5 dB | 0.2379 | 0.0724 | 0.3795 | 0.2650 | 0.1935 |

With the same training data, the learned LMMSE beats the CNN at every SNR when the
test channel matches training. The CNN is more robust when the delay spread is
much longer than in training, but at 10 and 15 dB plain LS-lin beats both there.
The CNN also loses to the learned LMMSE at SNRs outside its training range.

![NMSE under channel shift](results/figures/grid-neural-comparison-v2-ood-nmse.png)

### Training-set and model size

```bash
python experiments/grid-neural-comparison-v2/run-ablation.py
python experiments/grid-neural-comparison-v2/run-latency.py
```

Trained and tested on TDL-A, three seeds, mean NMSE at 5 dB:

| Training grids | 50 | 150 | 500 | 1,500 | 5,600 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LMMSE, learned | 0.0390 | 0.0377 | 0.0373 | 0.0372 | 0.0372 |
| CNN, 32 filters | 0.0654 | 0.0584 | 0.0536 | 0.0513 | 0.0507 |

| Estimator | NMSE at 5 dB | Stored real values | Real multiplies per grid | ms per grid, one at a time | ms per grid, batch of 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LMMSE, learned | 0.0372 | 298,368 | 0.6 M | 0.07 | 0.01 |
| CNN, 8 filters | 0.0578 | 2,122 | 4.2 M | 0.7 | 0.2 |
| CNN, 16 filters | 0.0531 | 7,698 | 15.4 M | 0.6 | 0.4 |
| CNN, 32 filters | 0.0507 | 29,218 | 58.6 M | 1.1 | 0.9 |
| CNN, 64 filters | 0.0499 | 113,730 | 228.8 M | 3.2 | 5.0 |

The learned LMMSE beats the CNN at every training-set size, model size, SNR, and
seed. With 50 training grids it still beats the 64-filter CNN trained on 5,600. The
CNN stores fewer numbers but needs far more compute. Timings are rough, from one
server CPU thread.

![NMSE against training-set and model size](results/figures/grid-neural-comparison-v2-ablation-nmse.png)

All SNRs, provenance, and limits are in
[`docs/results.md`](docs/results.md).

## Mismatch experiment (v3, draft)

v3 asks under which mismatch conditions the CNN beats a properly trained
classical estimator, and by how much. The CNN wins a point only when it beats
learned LMMSE, robust LMMSE, and LS-lin. The v2 defaults are unchanged: unless a
config says otherwise, the channel is still applied in the frequency domain, the
cyclic prefix is still 6 samples, and the carrier-frequency offset is still zero.

```bash
python experiments/grid-neural-comparison-v3/run-mismatch.py --smoke --seeds 42
python experiments/grid-neural-comparison-v3/run-mismatch.py --seeds 42 1042 2042
```

The smoke command only checks that the pipeline runs. Seed 42 at CP 6 has been
scored. CP 48 and seeds 1042 and 2042 have not. Until those runs finish, every
v3 number in this repository is a draft. See [`docs/results.md`](docs/results.md)
for the seed-42 tables.

## Earlier experiment (v1)

v1 is an easier setup: 72 subcarriers, 100 ns delay spread, no mobility, and pilots on
every subcarrier of two symbols. There the CNN beats LS-lin for every channel, SNR, and
seed, by 80% to 87% on average, while the true-statistics LMMSE stays best.

```bash
python -m channel_estimation.train experiments/grid-neural-comparison-v1/config.yaml
python experiments/grid-neural-comparison-v1/run-experiment.py
python experiments/grid-neural-comparison-v1/run-sweep.py
```

## Limitations

- Results are simulated, for one antenna at each end, with three seeds per setting.
- Pilot density was not varied on its own, and nothing was timed on a constrained device.
- The channel is applied in the frequency domain, so interference from paths longer than
  the cyclic prefix is not modelled. This matters most for the 1000 ns test.
- BER (bit error rate) is not measured, because there is no end-to-end receiver.

## Citation

There is no formal publication. Please cite the repository and the release version, using
the details in [`CITATION.cff`](CITATION.cff).

## License

See [`LICENSE`](LICENSE).
