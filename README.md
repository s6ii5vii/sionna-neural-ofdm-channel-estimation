# Lightweight Neural OFDM (orthogonal frequency-division multiplexing) Channel Estimation for Low-Resource 6G-Like Environments

An early-stage reproducible research software project for evaluating classical
and lightweight neural channel estimators under constrained wireless
conditions.

## Research question

Can a lightweight neural estimator improve pilot-based OFDM (orthogonal
frequency-division multiplexing) channel estimation under low SNR
(signal-to-noise ratio), sparse pilots, limited training data, and limited inference
compute while remaining practical for constrained deployment scenarios?

The repository establishes the simulation, dataset, classical baselines,
lightweight neural estimator, metrics, and repeated-seed experiment structure
needed to investigate that question. It does not yet make a reviewed neural
performance claim.

## Why this project matters

Reliable channel-state estimates are required for coherent OFDM (orthogonal
frequency-division multiplexing) reception.
Neural estimators can be useful when analytical assumptions are incomplete, but
their value must be tested against simple baselines and under explicit resource
constraints. This project emphasizes:

- reproducible configurations and seeded simulations;
- honest comparison with classical estimators;
- metrics such as NMSE (normalized mean squared error), BER (bit error rate)
  where symbol decisions are available, model size, and runtime;
- small, inspectable implementations rather than an oversized model;
- documented assumptions, limitations, and generated artifacts.

## Current status

Implemented:

- NumPy Rayleigh/AWGN (additive white Gaussian noise) pilot-observation
  simulation matching the original notebook experiments;
- LS (least-squares) channel estimation;
- NMSE (normalized mean squared error) and BER (bit error rate) utilities;
- split NPZ (NumPy compressed archive) dataset loading, inspection, and
  regeneration;
- configuration-driven LS (least-squares) sweeps across SNR (signal-to-noise
  ratio) values;
- LMMSE (linear minimum mean squared error) estimation with an explicit,
  estimated channel covariance (NumPy, unit-tested);
- a Sionna OFDM (orthogonal frequency-division multiplexing) resource-grid
  simulation module (TDL (tapped delay line)/Rayleigh fading, pilot grid, AWGN
  (additive white Gaussian noise)) and a Sionna LS (least-squares)-with-interpolation
  baseline wrapper;
- a Sionna-backed grid dataset generator producing full resource-grid
  observation/channel pairs;
- a small PyTorch MLP (multilayer perceptron) estimator and a deliberately
  small convolutional full-grid estimator;
- deterministic neural training with independent data, model, and evaluation
  seeds, best-validation checkpoint selection, and dataset provenance checks;
- repeated-seed validation sweeps across TDL (tapped delay line) channel
  models;
- tests for datasets, metrics, LS (least-squares), and LMMSE (linear minimum
  mean squared error) baselines.

A July 2026 interactive notebook run of the grid neural comparison validated the
current TDL-A/B/C (tapped delay line A/B/C) robustness sweep with three random
seeds per channel profile and 1,000 evaluation samples per SNR
(signal-to-noise ratio). In that run, the CNN (convolutional neural network)
substantially improved over LS (least-squares) interpolation across the tested
SNR range and channel profiles, while model-informed LMMSE (linear minimum mean
squared error) remained the strongest estimator because it uses the configured
TDL (tapped delay line) covariance structure. The Sionna simulation, grid
baselines, and neural comparison are not executed in CI (continuous
integration) because they require Sionna 2.x, PyTorch, and ideally a GPU
(graphics processing unit).

Planned:

- BER (bit error rate) evaluation through an end-to-end link.

## Repository structure

```text
src/channel_estimation/   Python import package (underscore required by Python)
experiments/              versioned experiment configurations and runners
notebooks/                explanation, visualization, and guided demos
data/                     committed sample data and dataset documentation
results/                  generated figures and tables
docs/                     research framing, design, alignment, and report scaffold
tests/                    focused correctness tests
archive/learning-log/     original dated development notes
```

## Quickstart

Python 3.11 or newer is required by the current Sionna 2.x stack.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
python -m pytest
```

On Windows PowerShell, activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the ML (machine learning) stack when working on Sionna or the neural
estimator:

```bash
python -m pip install -e ".[ml,test]"
```

`requirements.txt` contains the complete expected environment. Sionna 2.x (which
uses PyTorch) can be heavy and platform-sensitive, so a supported Colab or GPU
(graphics processing unit) environment may be preferable.

## Run the LS (least-squares) baseline

```bash
python experiments/baseline-ls/run-experiment.py
```

The runner reads `experiments/baseline-ls/config.yaml` and writes:

- `results/tables/baseline-ls.csv`
- `results/figures/baseline-ls-nmse.png`

Run the implemented classical portion of the first constrained profile with:

```bash
python experiments/low-resource-v1/run-experiment.py
```

The sparse-pilot profile currently evaluates only selected pilot locations. It
does not yet reconstruct unobserved subcarriers.

## Run the Sionna grid baseline

The grid experiment simulates a full OFDM (orthogonal frequency-division
multiplexing) resource grid over a 3GPP (3rd Generation Partnership Project)
TDL-A (tapped delay line A) channel and compares LS (least-squares) estimation
with nearest and linear interpolation plus covariance-informed LMMSE (linear
minimum mean squared error) interpolation across the whole grid. It requires
the ML (machine learning) stack and, realistically, a GPU (graphics processing
unit):

```bash
python -m pip install -e ".[ml]"
python experiments/grid-tdl-v1/run-experiment.py
```

It writes `results/tables/grid-tdl-v1.csv` and a per-estimator NMSE
(normalized mean squared error)-vs-SNR (signal-to-noise ratio) figure. These
Sionna paths are implemented but have not been executed in CI (continuous
integration); validate them on a suitable environment before interpreting the
outputs.

Neural training (grid CNN (convolutional neural network) or flat MLP
(multilayer perceptron), selected automatically from the dataset rank) runs
through:

```bash
python -m channel_estimation.train experiments/low-resource-v1/config.yaml
```

Training additionally writes a `*.report.json` next to the checkpoint recording
test NMSE (normalized mean squared error), parameter count, serialized model
size, and per-example latency.

## Compare the CNN (convolutional neural network) against least squares (LS)

`experiments/grid-neural-comparison-v1/` is a single-configuration
head-to-head comparison of LS (least-squares) with nearest-neighbor
interpolation (LS-nn), LS with linear interpolation (LS-lin),
covariance-informed LMMSE (linear minimum mean squared error), and a small CNN
(convolutional neural network). The config has three sections: `experiment`
(the shared resource-grid and channel), `training` (the CNN training loop and
an optional `dataset-generation` block that lets training auto-create the grid
dataset if it does not already exist), and `neural` (the checkpoint path and
architecture the evaluator loads for scoring).

```bash
# 1. Train (auto-generates the grid dataset if missing):
python -m channel_estimation.train experiments/grid-neural-comparison-v1/config.yaml

# 2. Score all three estimators at every SNR (signal-to-noise ratio) and emit one CSV (comma-separated values file) / one plot:
python experiments/grid-neural-comparison-v1/run-experiment.py
```

Requires the ML (machine learning) stack. An experimental Colab helper notebook
is available under `notebooks/`, but validate its outputs before interpreting
results.

The latest validated robustness pattern is:

- LS (least-squares) interpolation error decreases with SNR (signal-to-noise
  ratio) but remains the weakest family;
- the CNN (convolutional neural network) is consistently better than LS-nn
  (least-squares with nearest-neighbor interpolation) and LS-lin
  (least-squares with linear interpolation) in the tested TDL-A/B/C (tapped
  delay line A/B/C) sweep;
- LMMSE (linear minimum mean squared error) is best overall and should be
  framed as a model-informed upper classical benchmark, not as a
  resource-equivalent learned baseline.
- Against LS-lin, the CNN reached a 100% win rate across 15 channel/SNR
  (signal-to-noise ratio) combinations, with mean improvement ranging from
  78.75% to 87.07%.

Run the broader robustness sweep across TDL (tapped delay line) profiles and
seeds with:

```bash
python experiments/grid-neural-comparison-v1/run-sweep.py \
  experiments/grid-neural-comparison-v1/config.yaml \
  --channel-models tdl-a,tdl-b,tdl-c \
  --seeds 42,1042,2042
```

The sweep retrains each CNN (convolutional neural network) for its channel/seed
configuration, evaluates LS (least-squares), LMMSE (linear minimum mean squared
error), and CNN at every configured SNR (signal-to-noise ratio), and writes raw,
summary, margin, and figure artifacts under `results/`.

## Harder grid comparison (v2)

`experiments/grid-neural-comparison-v2/` keeps the v1 pipeline but makes the
estimation problem harder and the comparison fairer. In v1 the channel is
nearly flat across the 72-subcarrier band (100 ns delay spread), static (0 Hz
Doppler), and pilots fill every subcarrier of the two pilot symbols, so the
task is mostly denoising and the TDL (tapped delay line) profiles look almost
identical. v2 changes:

- **Channel:** 144 subcarriers, 300 ns delay spread, and 200 Hz maximum Doppler
  (about 62 km/h at 3.5 GHz), so the channel varies in frequency and time.
- **Sparse pilots:** `pilot-subcarrier-spacing: 4` places pilots on every 4th
  subcarrier (plus the last one) of each pilot symbol, so estimators must
  interpolate across frequency as well as time.
- **CNN (convolutional neural network):** dilated convolutions
  (`dilations: [1, 2, 4, 8]`, a 33x33 receptive field instead of 9x9 in v1), a
  residual output added to the LS-lin (least-squares with linear interpolation)
  input, and the SNR (signal-to-noise ratio) as an extra input channel. It has
  about 29k parameters, within the 50k budget.
- **Training across SNR:** `dataset-generation.snr-db: [-5, 15]` draws one SNR
  per generated batch instead of training at 10 dB only.
- **Mismatched LMMSE (linear minimum mean squared error):** `lmmse-assumed`
  adds an `lmmse-mismatched` estimator whose covariances come from assumed
  statistics (TDL-A, 100 ns, no mobility) rather than the true channel. The
  true-statistics `lmmse` row is still reported.
- **Learned LMMSE:** `lmmse-learned: true` adds an estimator whose covariance is
  estimated from the CNN's own training channels, so both learned methods see the
  same data.

All new options default to the v1 behavior, so v1 configs, datasets, and
checkpoints are unchanged. Run it like v1:

```bash
python -m channel_estimation.train experiments/grid-neural-comparison-v2/config.yaml
python experiments/grid-neural-comparison-v2/run-experiment.py
python experiments/grid-neural-comparison-v2/run-sweep.py
```

Training one CNN takes a few minutes on a CPU. Scoring is slower because of
Sionna's LMMSE and needs about 8 GB of memory, so do not score several seeds at
once on a small machine.

### Sweep: trained and tested on the same profile

Mean NMSE at 5 dB over three seeds:

| Trained and tested on | LS-lin | LMMSE, true statistics | LMMSE, mismatched | LMMSE, learned | CNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| TDL-A, 5 dB | 0.1979 | 0.0406 | 0.1515 | 0.0363 | 0.0497 |
| TDL-B, 5 dB | 0.1955 | 0.0400 | 0.1197 | 0.0367 | 0.0496 |
| TDL-C, 5 dB | 0.1953 | 0.0411 | 0.0851 | 0.0374 | 0.0493 |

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
| in-distribution, 5 dB | 0.1979 | 0.0406 | 0.1515 | 0.0363 | 0.0498 |
| profile-tdl-b, 5 dB | 0.1955 | 0.0400 | 0.1197 | 0.0517 | 0.0498 |
| profile-tdl-c, 5 dB | 0.1953 | 0.0411 | 0.0851 | 0.0558 | 0.0523 |
| delay-100ns, 5 dB | 0.1980 | 0.0218 | 0.0312 | 0.0458 | 0.0460 |
| delay-1000ns, 5 dB | 0.2358 | 0.0631 | 0.3519 | 0.2401 | 0.1786 |
| doppler-0hz, 5 dB | 0.1977 | 0.0323 | 0.1383 | 0.0333 | 0.0448 |
| doppler-400hz, 5 dB | 0.1994 | 0.0466 | 0.1903 | 0.0459 | 0.0645 |
| delay-1000ns-doppler-400hz, 5 dB | 0.2365 | 0.0720 | 0.3822 | 0.2653 | 0.1919 |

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
[`docs/current-status.md`](docs/current-status.md).

## Inspect or regenerate the dataset

```python
from channel_estimation.dataset import inspect_dataset, load_npz_dataset

dataset = load_npz_dataset("data/channel-estimation-dataset.npz")
print(inspect_dataset(dataset))
```

The committed sample contains 5,000 examples represented by real and imaginary
features, split into train, validation, and test arrays. See
[`data/README.md`](data/README.md) for its schema and regeneration policy.

## Low-resource framing

The first study profiles cover:

- low SNR (signal-to-noise ratio) and noisy observations;
- reduced pilot density;
- smaller training datasets;
- a target model-size budget;
- limited inference compute;
- robustness across later, explicitly defined channel conditions.

The exact definitions, assumptions, and exclusions are documented in
[`docs/low-resource-framing.md`](docs/low-resource-framing.md).

## Proposal relevance

This codebase is preparation evidence for scientific ML (machine learning),
reproducible experiment and evaluation, lightweight ML, and network-simulation
work. It
demonstrates a progression from a technical question to baselines, datasets,
tests, configurations, and a report structure. It is not presented as a GSoC
(Google Summer of Code) project, accepted research, or evidence of a 6G
breakthrough.

See [`docs/proposal-alignment.md`](docs/proposal-alignment.md) for the detailed
mapping and boundaries.

## Limitations

- The current NumPy model is a simplified independent Rayleigh/AWGN (additive
  white Gaussian noise) pilot model, not a complete standards-compliant link
  simulation.
- The committed dataset was generated at one SNR (signal-to-noise ratio) with
  unit pilots.
- The current validated TDL-A/B/C (tapped delay line A/B/C) notebook sweep
  supports a bounded performance statement: the CNN (convolutional neural
  network) robustly beats LS (least-squares) interpolation across the tested
  profiles, while covariance-informed LMMSE (linear minimum mean squared error)
  remains stronger.
- LMMSE now uses a covariance matrix estimated from channel realizations; it is
  only as good as that covariance assumption and the data it is estimated from.
- The grid simulation applies the channel in the frequency domain, so it does not
  model inter-symbol interference from paths longer than the cyclic prefix. This
  matters most for the 1000 ns delay-spread test.
- The v1 sweep, v2 sweep, and unseen-channel results use seeds 42, 43, and 44, whose
  training channels almost completely overlap. The averages are valid, but the
  seed-to-seed spread is understated. The size tests use independent seeds.
- BER (bit error rate) is implemented as a metric utility but is not yet
  connected to an end-to-end coded OFDM (orthogonal frequency-division
  multiplexing) receiver.
- Generated results require validation before scientific interpretation.

## Report and citation

[`docs/report.md`](docs/report.md) is a mini-paper-style living report. There is
no formal publication or archival citation for this project yet. Until a
versioned release exists, cite the repository URL and commit hash when referring
to a specific experiment.

## License

This project is available under the terms in [`LICENSE`](LICENSE).
