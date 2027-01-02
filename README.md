# Lightweight Neural OFDM Channel Estimation

Can a small neural network beat classical estimators at OFDM (orthogonal
frequency-division multiplexing) channel estimation when pilots, training data, and
compute are limited? This repository compares a small CNN (convolutional neural network)
with LS (least-squares) and LMMSE (linear minimum mean squared error) estimators on
standard 3GPP TDL (tapped delay line) channels, simulated with NVIDIA Sionna.

**Short answer:** not when test and training channels match. An LMMSE whose covariance is
learned from the CNN's own training data wins at every SNR (signal-to-noise ratio),
training-set size, and model size tested, and needs far less compute. The CNN is more
robust than that learned LMMSE when the channel's delay spread is much longer than in
training, but robust LMMSE beats both at long delay spreads (see
[v3](#v3-channel-mismatch-3-seeds)). The CNN always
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
| `lmmse-robust` | a covariance averaged over TDL-A delay spreads from 100 to 1500 ns (v3) |
| `lmmse-oracle` | the true test statistics, with frequency-offset correction (v3) |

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
test channel matches training. The CNN is more robust than the learned LMMSE when the delay spread is
much longer than in training, but at 10 and 15 dB plain LS-lin beats both there.
The 25–38% gain over learned LMMSE at 1000 ns holds only against this mismatched
learned LMMSE; [v3](#v3-channel-mismatch-3-seeds) shows that robust LMMSE closes it.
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

## v3: channel mismatch (3 seeds)

v3 tests whether the convolutional neural network (CNN) holds its advantage when
the orthogonal frequency-division multiplexing (OFDM) channel differs from
training. Its advantage is narrow: the CNN beats every classical baseline just
past its training range, and robust linear minimum mean squared error (LMMSE)
estimation wins once the delay spread reaches 500 ns.

- **Training:** clean training uses tapped delay line A (TDL-A) at 300 ns and
  200 Hz. Mixed training draws the TDL-A delay spread per batch from 100 to
  1000 ns. The CNN and the learned LMMSE use the same training channels. Robust
  LMMSE averages the TDL-A covariance over 100 to 1500 ns. Oracle LMMSE knows the
  true test statistics and compensates any known frequency offset.
- **Delay spread:** TDL-A from 100 to 1500 ns, plus TDL-C at 600, 1000, and
  1500 ns. Mixed training adds TDL-B and TDL-C at 300 ns.
- **Frequency offset:** carrier frequency offset (CFO) of 0, 0.02, 0.05, 0.1,
  and 0.2 times the subcarrier spacing, on clean-trained models at TDL-A 300 ns.
- **Cyclic prefix:** cyclic prefixes (CPs) of 6 and 48 samples, with separate
  models trained for each. All v3 tests apply the channel in the time domain, so
  paths longer than the CP cause interference.
- **Repeats:** seeds 42, 1042, and 2042, at -5, 0, 5, 10, and 15 dB, with 1,000
  samples per test point. That is 330 points per seed. Models are not retrained
  at test time.

The score is normalized mean squared error (NMSE); lower is better. The CNN wins
a point only when its NMSE is below learned LMMSE, robust LMMSE, and linearly
interpolated least-squares (LS-lin). Oracle LMMSE is a reference only.

NMSE at 5 dB with CP 6, mean ± sample standard deviation over the three seeds:

| Training and test channel | CNN | learned LMMSE | robust LMMSE | LS-lin | oracle LMMSE | CNN wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean, TDL-A 300 ns | 0.0562 ± 0.0010 | 0.0389 ± 0.0012 | 0.0717 ± 0.0007 | 0.2135 ± 0.0042 | 0.0556 ± 0.0007 | 0/3 |
| clean, TDL-A 400 ns | 0.0675 ± 0.0010 | 0.0710 ± 0.0014 | 0.0727 ± 0.0013 | 0.2149 ± 0.0045 | 0.0581 ± 0.0009 | 3/3 |
| clean, TDL-A 1000 ns | 0.1881 ± 0.0060 | 0.2437 ± 0.0058 | 0.1220 ± 0.0033 | 0.2774 ± 0.0087 | 0.0845 ± 0.0015 | 0/3 |
| clean, TDL-A 1500 ns | 0.2511 ± 0.0052 | 0.2429 ± 0.0071 | 0.1633 ± 0.0043 | 0.3575 ± 0.0099 | 0.0973 ± 0.0017 | 0/3 |
| mixed, TDL-A 300 ns | 0.0656 ± 0.0019 | 0.0563 ± 0.0020 | 0.0717 ± 0.0007 | 0.2135 ± 0.0042 | 0.0556 ± 0.0007 | 0/3 |
| mixed, TDL-A 400 ns | 0.0677 ± 0.0022 | 0.0599 ± 0.0020 | 0.0727 ± 0.0013 | 0.2149 ± 0.0045 | 0.0581 ± 0.0009 | 0/3 |
| mixed, TDL-A 1000 ns | 0.1258 ± 0.0029 | 0.1147 ± 0.0033 | 0.1220 ± 0.0033 | 0.2774 ± 0.0087 | 0.0845 ± 0.0015 | 0/3 |
| mixed, TDL-A 1500 ns | 0.1908 ± 0.0025 | 0.1844 ± 0.0044 | 0.1633 ± 0.0043 | 0.3575 ± 0.0099 | 0.0973 ± 0.0017 | 0/3 |
| clean, CFO 0.05 | 1.3000 ± 0.0125 | 1.5284 ± 0.0116 | 1.2406 ± 0.0113 | 2.1219 ± 0.0136 | 0.0556 ± 0.0007 | 0/3 |

![Three-seed NMSE under channel mismatch](results/figures/grid-neural-comparison-v3-3seed-headline.png)

**The CNN wins just past its training range.** With clean training, the CNN
beats every classical baseline on TDL-A at 400 ns, at 5, 10, and 15 dB, in all
three seeds and with both CPs. At 5 dB and CP 6, its NMSE is 0.0675 against
0.0710 for learned LMMSE, a 5% reduction.

**Robust LMMSE wins from 500 ns upward.** After clean training, robust LMMSE
beats the CNN and the other classical baselines on every TDL-A test from 500 to
1500 ns, across all SNRs, seeds, and both CPs. At 1000 ns (5 dB, CP 6), its NMSE
is 0.1220 against 0.1881 for the CNN.

**Mixed training helps the CNN, but helps learned LMMSE more.** At 1000 ns
(5 dB, CP 6), mixed training cuts CNN NMSE by 33%, from 0.1881 to 0.1258, and
cuts learned-LMMSE NMSE by 53%, from 0.2437 to 0.1147. It also costs accuracy on
the original 300 ns channel: CNN NMSE rises from 0.0562 to 0.0656. The mixed CNN
wins only a few TDL-C tests at 1500 ns. Two of them, at 0 dB with each CP, repeat
in all three seeds.

**CFO "wins" are meaningless.** Fourteen of each seed's wins are CFO points.
Without correction, every uncompensated estimator fails. At a normalized CFO of
0.05 (5 dB, CP 6), the CNN scores 1.300 and robust LMMSE 1.241, while the
compensated oracle scores 0.0556. Correct the frequency offset before estimating
the channel.

Overall, the CNN wins 23, 23, and 25 of 330 points for seeds 42, 1042, and 2042.
Excluding CFO, that is 9, 9, and 11 wins out of 280. Sixteen points are wins in
all three seeds, and half of those are CFO points.

**What this means for v2:** v2's 25–38% gain over learned LMMSE at 1000 ns holds
only against a learned LMMSE whose covariance still assumes the 300 ns training
channel. Robust LMMSE closes that gap and beats the CNN.

The v2 defaults are unchanged: unless a config says otherwise, the channel is
applied in the frequency domain, the CP is 6 samples, and the CFO is zero.

```bash
python experiments/grid-neural-comparison-v3/run-mismatch.py --smoke --seeds 42
python experiments/grid-neural-comparison-v3/run-mismatch.py --seeds 1042 --suffix=-seed-1042
python experiments/grid-neural-comparison-v3/combine-mismatch.py
```

The first command only checks that the pipeline runs; the second runs one seed.
The third rebuilds the combined tables and figure from the saved results, without
retraining. Full tables, including CP 48, are listed in
[results/README.md](results/README.md) and described in
[`docs/results.md`](docs/results.md#grid-comparison-v3-3-seeds).

## Hybrid experiment (v4, results pending)

v4 trains a residual CNN that starts from robust LMMSE and learns a correction.
The design and the pending status are in [`docs/v4-hybrid.md`](docs/v4-hybrid.md).
The owner runs the three seeds; this repository currently contains the code and
a smoke check only.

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
- In v1, v2, and the default configuration, the channel is applied in the frequency
  domain, so interference from paths longer than the cyclic prefix is not modelled.
  This matters most for the 1000 ns test. v3 applies the channel in the time domain.
- BER (bit error rate) is not measured, because there is no end-to-end receiver.

## Citation

There is no formal publication. Please cite the repository and the release version, using
the details in [`CITATION.cff`](CITATION.cff).

## License

See [`LICENSE`](LICENSE).
