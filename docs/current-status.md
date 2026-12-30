# Current Project Status

Last updated: 2026-12-29

## Summary

This project now has a working, reproducible pipeline for comparing classical
and lightweight neural OFDM channel estimators on a Sionna resource-grid
experiment. The latest validated notebook run shows a useful and honest result:
the small CNN (convolutional neural network) improves substantially over LS
(least-squares) interpolation, while covariance-informed LMMSE (linear minimum
mean squared error) remains the strongest estimator because it uses the
configured TDL (tapped delay line) channel covariance structure.

The current result should be framed as a validated robustness result across the
tested TDL (tapped delay line) profiles, not yet as a universal wireless-channel
claim. On the harder v2 setup, an LMMSE with a covariance learned from the CNN's
own training data beats the CNN on TDL-A, TDL-B, and TDL-C when training and test
channels match. Without retraining, the CNN copes better with a much longer delay
spread. In matched conditions the learned LMMSE also wins at every
training-set and model size tested. See "Grid Comparison v2" below.

## What Works Now

- NumPy Rayleigh/AWGN (additive white Gaussian noise) pilot-observation
  simulation.
- LS (least-squares) channel estimation for the simple pilot model.
- NMSE (normalized mean squared error) and BER (bit error rate) metric
  utilities.
- NPZ (NumPy compressed archive) dataset loading, inspection, splitting, and
  regeneration.
- Configuration-driven experiment runners.
- Sionna OFDM (orthogonal frequency-division multiplexing) resource-grid
  simulation for TDL (tapped delay line) and Rayleigh channels.
- Sionna LS (least-squares) channel estimation with nearest-neighbor and linear
  interpolation.
- Covariance-informed Sionna LMMSE (linear minimum mean squared error)
  interpolation for TDL profiles.
- Small PyTorch neural estimators, including the convolutional full-grid model.
- Deterministic training with separate dataset, model, and evaluation seeds.
- Repeated-seed sweep infrastructure across TDL (tapped delay line) channel
  models.
- Focused tests for configuration, datasets, metrics, OFDM (orthogonal
  frequency-division multiplexing) helpers, baselines, sweep summaries, and
  model construction where dependencies are available.

## Latest Validated Result

The latest notebook validation used the grid neural comparison experiment over
TDL-A (tapped delay line A), TDL-B (tapped delay line B), and TDL-C (tapped
delay line C), with three random seeds per channel profile and 1,000 evaluation
samples per SNR (signal-to-noise ratio). The run used commit
`df071f5cf948d01113b21b7f991bc59b68fbd99d` in a Colab GPU (graphics processing
unit) environment with Sionna 2.0.1 and PyTorch 2.11.0.

Mean NMSE (normalized mean squared error) pattern across three seeds:

| Channel | SNR (signal-to-noise ratio, dB) | LS-lin (least-squares with linear interpolation) | LMMSE (linear minimum mean squared error) | Neural CNN (convolutional neural network) |
| --- | ---: | ---: | ---: | ---: |
| TDL-A | -5 | 2.929670 | 0.046973 | 0.429709 |
| TDL-A | 0 | 0.926443 | 0.018089 | 0.124818 |
| TDL-A | 5 | 0.292967 | 0.006671 | 0.037888 |
| TDL-A | 10 | 0.092644 | 0.002380 | 0.013392 |
| TDL-A | 15 | 0.029297 | 0.000857 | 0.006219 |
| TDL-B | -5 | 2.898596 | 0.047160 | 0.451389 |
| TDL-B | 0 | 0.916617 | 0.017956 | 0.129753 |
| TDL-B | 5 | 0.289860 | 0.006427 | 0.038592 |
| TDL-B | 10 | 0.091662 | 0.002189 | 0.013147 |
| TDL-B | 15 | 0.028986 | 0.000754 | 0.005771 |
| TDL-C | -5 | 2.887714 | 0.047799 | 0.457173 |
| TDL-C | 0 | 0.913175 | 0.019403 | 0.129366 |
| TDL-C | 5 | 0.288771 | 0.007192 | 0.037892 |
| TDL-C | 10 | 0.091318 | 0.002584 | 0.012898 |
| TDL-C | 15 | 0.028877 | 0.000907 | 0.005757 |

Interpretation:

- LS (least-squares) interpolation improves as SNR (signal-to-noise ratio)
  increases, but it remains the weakest estimator family in this run.
- The CNN (convolutional neural network) consistently beats LS-nn
  (least-squares with nearest-neighbor interpolation) and LS-lin
  (least-squares with linear interpolation) across all tested SNR values.
- LMMSE (linear minimum mean squared error) is best overall because it is
  model-informed and uses TDL (tapped delay line) covariance assumptions.
- The CNN has a 100% win rate against LS-lin across the 15 channel/SNR
  combinations, with mean improvement ranging from 78.75% to 87.07%.
- The strongest defensible claim is now that the CNN is robustly useful versus
  LS interpolation across the tested TDL-A/B/C profiles, not that it beats the
  strongest model-informed classical benchmark.

## Recent Work Completed

- Fixed the Sionna LMMSE (linear minimum mean squared error) precision mismatch
  by using single-precision TDL (tapped delay line) covariance matrices.
- Added robustness-style unit coverage for LMMSE across multiple TDL profiles,
  delay spreads, Doppler values, and interpolation orders.
- Validated the local non-ML (machine learning) test suite after the LMMSE
  changes.
- Updated the README and living report with the current validated takeaway.
- Ran the repeated-channel robustness sweep across TDL-A, TDL-B, and TDL-C with
  seeds 42, 43, and 44.
- Fixed the grid neural sweep wrapper so it accepts the package CLI (command
  line interface) flags for channel models and seeds.
- Pushed the latest updates to `origin/main`.

Recent commits:

- `c54a60a test lmmse robustness across tdl profiles`
- `0e496a7 document validated grid comparison`
- `df071f5 fix grid sweep colab handoff`

## Verification Evidence

The latest local test run completed successfully:

```text
python -m pytest
59 passed, 3 skipped
```

The skipped tests are expected in the current local Windows environment because
`torch` and `sionna` are not installed there. The real grid neural experiment
and robustness sweep were run in the notebook ML (machine learning) environment
where those dependencies are available.

The Colab run also completed the full test suite:

```text
python -m pytest -q
62 passed in 7.91s
```

The sweep CLI (command line interface) is now available:

```text
python experiments/grid-neural-comparison-v1/run-sweep.py --help
```

It exposes:

- `--channel-models`
- `--seeds`

## What Is Not Proven Yet

- The v2 out-of-distribution and size results cover one training channel (TDL-A).
- The v1 sweep, v2 sweep, and out-of-distribution results use seeds whose training
  channels overlap (see "Seed overlap" below).
- The v1 CNN trains at one dataset-generation SNR (signal-to-noise ratio).
- BER (bit error rate) is implemented as a metric utility but is not connected
  to a documented end-to-end OFDM (orthogonal frequency-division multiplexing)
  decision path.
- Latency was measured on one server CPU thread only, not on a constrained device,
  and memory use was not measured.
- LMMSE (linear minimum mean squared error) should continue to be described as
  model-informed, not resource equivalent to the CNN.

## Grid Comparison v2

`experiments/grid-neural-comparison-v2/` addresses the main weaknesses of the v1
setup:

- v1's channel is nearly flat (100 ns delay spread over about 2.2 MHz) and
  static, and pilots fill every subcarrier of the pilot symbols, so the task is
  mostly denoising. That is also why TDL-A/B/C give almost identical NMSE
  (normalized mean squared error) in v1.
- v2 uses 144 subcarriers, 300 ns delay spread, 200 Hz Doppler, and pilots on
  every 4th subcarrier.
- The v1 CNN (convolutional neural network) sees a 9x9 patch, trains at 10 dB
  only, and is not told the SNR (signal-to-noise ratio). The v2 CNN uses dilated
  convolutions (33x33), a residual output, SNR input, and training across
  -5 to 15 dB.
- v2 adds an `lmmse-mismatched` baseline whose covariances assume TDL-A, 100 ns,
  and no mobility.
- v2 also adds an `lmmse-learned` baseline whose covariance is estimated from the
  CNN's own training channels. It is the like-for-like comparison for the CNN.

Sionna 2.1 replaced `LMMSEInterpolator` with `LMMSEChannelEstimator`. The grid
LMMSE (linear minimum mean squared error) baseline now uses the new class when
it is available and falls back to the old one on Sionna 2.0.x. On a 200-sample
CPU check, v1 and v2 baseline NMSE was identical under Sionna 2.0.1 and 2.2.0.
The supported range is `sionna>=2.0,<2.3`.

### Sweep results: trained and tested on the same profile

One CNN and one learned LMMSE per profile and seed, at 300 ns and 200 Hz. Mean
NMSE over three seeds:

| Trained and tested on | LS-lin | LMMSE, true statistics | LMMSE, mismatched | LMMSE, learned | CNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| TDL-A, -5 dB | 2.0117 | 0.1834 | 0.2977 | 0.1745 | 0.2588 |
| TDL-A, 0 dB | 0.6366 | 0.0925 | 0.2036 | 0.0859 | 0.1158 |
| TDL-A, 5 dB | 0.2017 | 0.0416 | 0.1530 | 0.0372 | 0.0507 |
| TDL-A, 10 dB | 0.0642 | 0.0171 | 0.1229 | 0.0149 | 0.0210 |
| TDL-A, 15 dB | 0.0207 | 0.0066 | 0.1016 | 0.0057 | 0.0090 |
| TDL-B, -5 dB | 2.0093 | 0.2006 | 0.2823 | 0.1925 | 0.2619 |
| TDL-B, 0 dB | 0.6357 | 0.0956 | 0.1816 | 0.0901 | 0.1169 |
| TDL-B, 5 dB | 0.2013 | 0.0414 | 0.1238 | 0.0379 | 0.0509 |
| TDL-B, 10 dB | 0.0640 | 0.0166 | 0.0938 | 0.0148 | 0.0210 |
| TDL-B, 15 dB | 0.0206 | 0.0061 | 0.0770 | 0.0055 | 0.0090 |
| TDL-C, -5 dB | 1.9964 | 0.1700 | 0.2200 | 0.1650 | 0.2345 |
| TDL-C, 0 dB | 0.6319 | 0.0871 | 0.1254 | 0.0825 | 0.1083 |
| TDL-C, 5 dB | 0.2004 | 0.0422 | 0.0871 | 0.0383 | 0.0503 |
| TDL-C, 10 dB | 0.0639 | 0.0187 | 0.0708 | 0.0161 | 0.0221 |
| TDL-C, 15 dB | 0.0208 | 0.0075 | 0.0622 | 0.0063 | 0.0096 |

- The learned LMMSE beats the CNN on every profile, SNR, and seed (45 of 45). The
  CNN's mean NMSE is 30% to 64% higher.
- The CNN beats LS-lin everywhere, by 54% to 88%. It beats the mismatched LMMSE in
  14 of 15 profile/SNR pairs, losing on TDL-C at -5 dB.
- Retraining barely helps the CNN on TDL-B: at 5 dB it scores 0.0509, against
  0.0512 for the CNN trained on TDL-A. The learned LMMSE improves from 0.0535 to
  0.0379. This suggests the CNN makes little use of profile-specific statistics.

Files: `results/tables/grid-neural-comparison-v2-sweep*-v1.csv` and
`results/figures/grid-neural-comparison-v2-sweep-v1-nmse.png` (the `-v1` suffix is the sweep output
format, not the experiment version). Provenance: seed 42 at
commit `19524e4`, seeds 1042 and 2042 at `4ae1708`, 1,000 evaluation samples per SNR,
on the same CPU software versions as below. The TDL-A runs match the in-distribution results below, apart from the
seed-42 CNN, which was trained separately and is within 0.7%.

### Out-of-distribution results

One CNN per seed was trained on TDL-A, 300 ns, 200 Hz, -5 to 15 dB, then tested
under nine conditions without retraining. `lmmse-learned` was fitted once on the
same data. Mean NMSE over three seeds:

| Test condition (no retraining) | LS-lin | LMMSE, true statistics | LMMSE, mismatched | LMMSE, learned | CNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| in-distribution, -5 dB | 2.0117 | 0.1834 | 0.2977 | 0.1745 | 0.2588 |
| in-distribution, 5 dB | 0.2017 | 0.0416 | 0.1530 | 0.0372 | 0.0507 |
| in-distribution, 15 dB | 0.0207 | 0.0066 | 0.1016 | 0.0057 | 0.0090 |
| profile-tdl-b, -5 dB | 2.0093 | 0.2006 | 0.2823 | 0.2632 | 0.2598 |
| profile-tdl-b, 5 dB | 0.2013 | 0.0414 | 0.1238 | 0.0535 | 0.0512 |
| profile-tdl-b, 15 dB | 0.0206 | 0.0061 | 0.0770 | 0.0074 | 0.0091 |
| profile-tdl-c, -5 dB | 1.9964 | 0.1700 | 0.2200 | 0.2267 | 0.2452 |
| profile-tdl-c, 5 dB | 0.2004 | 0.0422 | 0.0871 | 0.0571 | 0.0536 |
| profile-tdl-c, 15 dB | 0.0208 | 0.0075 | 0.0622 | 0.0171 | 0.0118 |
| delay-100ns, -5 dB | 2.0214 | 0.1199 | 0.1229 | 0.2246 | 0.2311 |
| delay-100ns, 5 dB | 0.2022 | 0.0227 | 0.0324 | 0.0473 | 0.0473 |
| delay-100ns, 15 dB | 0.0203 | 0.0034 | 0.0180 | 0.0065 | 0.0085 |
| delay-1000ns, -5 dB | 2.0267 | 0.2475 | 0.6584 | 0.5561 | 0.4030 |
| delay-1000ns, 5 dB | 0.2361 | 0.0631 | 0.3462 | 0.2384 | 0.1790 |
| delay-1000ns, 15 dB | 0.0571 | 0.0110 | 0.2613 | 0.1743 | 0.1080 |
| doppler-0hz, -5 dB | 1.9987 | 0.1704 | 0.2842 | 0.1640 | 0.2454 |
| doppler-0hz, 5 dB | 0.2003 | 0.0330 | 0.1386 | 0.0339 | 0.0453 |
| doppler-0hz, 15 dB | 0.0205 | 0.0042 | 0.0867 | 0.0052 | 0.0078 |
| doppler-400hz, -5 dB | 2.0212 | 0.2040 | 0.3350 | 0.2030 | 0.2945 |
| doppler-400hz, 5 dB | 0.2037 | 0.0477 | 0.1936 | 0.0470 | 0.0660 |
| doppler-400hz, 15 dB | 0.0220 | 0.0073 | 0.1438 | 0.0081 | 0.0132 |
| delay-1000ns-doppler-400hz, -5 dB | 2.0327 | 0.2718 | 0.6805 | 0.5814 | 0.4339 |
| delay-1000ns-doppler-400hz, 5 dB | 0.2379 | 0.0724 | 0.3795 | 0.2650 | 0.1935 |
| delay-1000ns-doppler-400hz, 15 dB | 0.0584 | 0.0122 | 0.2968 | 0.1829 | 0.1132 |
| snr-outside-training, -10 dB | 6.3604 | 0.3217 | 0.4678 | 0.3137 | 0.6463 |
| snr-outside-training, 20 dB | 0.0070 | 0.0024 | 0.0841 | 0.0021 | 0.0049 |
| snr-outside-training, 25 dB | 0.0026 | 0.0008 | 0.0722 | 0.0008 | 0.0036 |

- **Same channel as training:** the learned-covariance LMMSE beats the CNN at
  every SNR. The CNN's NMSE is 35% to 58% higher, although both use the same
  training data. The CNN still beats LS-lin (by 56% to 87%) and the mismatched
  LMMSE (by 13% to 91%).
- **Doppler of 0 or 400 Hz:** same ranking; the learned LMMSE stays ahead.
- **TDL-B, TDL-C, or 100 ns delay spread:** the CNN and the learned LMMSE are
  close, and which one wins depends on the SNR. The clearest CNN lead is TDL-C at
  15 dB (0.0118 against 0.0171). At 100 ns the mismatched LMMSE, whose
  assumptions are then nearly right, beats both up to 5 dB.
- **1000 ns delay spread:** the CNN beats the learned LMMSE at every SNR, by 25%
  to 38%, but both degrade badly. Plain LS-lin beats both at 10 and 15 dB.
- **SNR outside -5 to 15 dB:** the learned LMMSE wins. The CNN is twice as bad at
  -10 dB, and at 25 dB it loses even to LS-lin.
- **Overall:** the CNN beats the learned LMMSE in 18 of 43 condition/SNR pairs and
  never beats the true-statistics LMMSE.

The defensible claim is narrow: with the same training data, a linear estimator
with a learned covariance is better when test conditions match training, and the
CNN is more robust when the delay spread is much longer than in training.

Full tables (including 0 and 10 dB, LS-nn, and standard deviations) are in
`results/tables/grid-neural-comparison-v2-ood*.csv`; the figure is `results/figures/grid-neural-comparison-v2-ood-nmse.png`.

Provenance: seed 42 at commit `cae96d8`, seeds 1042 and 2042 at `4ae1708`, 1,000
evaluation samples per SNR, CPU, Python 3.12.3, Sionna 2.2.1, PyTorch 2.16.0, NumPy
2.2.6. Seeds 1042 and 2042 were trained first and scored afterwards from their saved
checkpoints, here and in the sweep. Score one seed at a time: each needs about 8 GB
of memory.

### Training-set and model size

Both learned estimators were refitted on 50 to 5,600 TDL-A training grids, and the
CNN was retrained with 8 to 64 filters on all 5,600. Every CNN got about the same
number of gradient steps. Training and test channels match. Mean NMSE over three
seeds with independent training channels:

| Estimator | Training grids | -5 dB | 0 dB | 5 dB | 10 dB | 15 dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LMMSE, learned | 50 | 0.1792 | 0.0891 | 0.0390 | 0.0157 | 0.0061 |
| LMMSE, learned | 150 | 0.1763 | 0.0870 | 0.0377 | 0.0151 | 0.0058 |
| LMMSE, learned | 500 | 0.1750 | 0.0862 | 0.0373 | 0.0149 | 0.0057 |
| LMMSE, learned | 1,500 | 0.1746 | 0.0860 | 0.0372 | 0.0149 | 0.0057 |
| LMMSE, learned | 5,600 | 0.1745 | 0.0859 | 0.0372 | 0.0149 | 0.0057 |
| CNN, 32 filters | 50 | 0.3826 | 0.1502 | 0.0654 | 0.0299 | 0.0160 |
| CNN, 32 filters | 150 | 0.3296 | 0.1358 | 0.0584 | 0.0250 | 0.0119 |
| CNN, 32 filters | 500 | 0.2849 | 0.1243 | 0.0536 | 0.0224 | 0.0098 |
| CNN, 32 filters | 1,500 | 0.2662 | 0.1174 | 0.0513 | 0.0213 | 0.0090 |
| CNN, 32 filters | 5,600 | 0.2588 | 0.1158 | 0.0507 | 0.0211 | 0.0090 |
| CNN, 8 filters | 5,600 | 0.2989 | 0.1262 | 0.0578 | 0.0260 | 0.0145 |
| CNN, 16 filters | 5,600 | 0.2702 | 0.1194 | 0.0531 | 0.0227 | 0.0109 |
| CNN, 64 filters | 5,600 | 0.2583 | 0.1152 | 0.0499 | 0.0204 | 0.0084 |
| LS-lin | none | 2.0117 | 0.6366 | 0.2017 | 0.0642 | 0.0207 |

Cost of one estimate, starting from ready-made LS pilot estimates, on one thread of a
2.3 GHz Xeon:

| Estimator | NMSE at 5 dB | Stored real values | Real multiplies per grid | ms per grid, one at a time | ms per grid, batch of 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LMMSE, learned | 0.0372 | 298,368 | 0.6 M | 0.07 | 0.01 |
| CNN, 8 filters | 0.0578 | 2,122 | 4.2 M | 0.7 | 0.2 |
| CNN, 16 filters | 0.0531 | 7,698 | 15.4 M | 0.6 | 0.4 |
| CNN, 32 filters | 0.0507 | 29,218 | 58.6 M | 1.1 | 0.9 |
| CNN, 64 filters | 0.0499 | 113,730 | 228.8 M | 3.2 | 5.0 |

- **The learned LMMSE wins at every size.** It beats the CNN in all 120 paired
  comparisons (eight size settings, five SNRs, three seeds).
- **Little data does not help the CNN.** With 50 training grids the learned LMMSE is
  only 3% to 7% worse than with 5,600, while the CNN is 29% to 77% worse. The
  learned LMMSE fitted on 50 grids also beats the largest CNN trained on 5,600.
- **A bigger CNN does not close the gap.** Going from 32 to 64 filters lowers the
  CNN's NMSE by 0.2% to 7%, and it is still 34% to 48% above the learned LMMSE.
- **The CNN still beats LS-lin** at every size, SNR, and seed, even with 50 training
  grids or 8 filters.
- **The CNN's cost advantage is storage only.** The 32-filter CNN stores about 10
  times fewer numbers but needs about 100 times more multiplies.

Timings varied by up to about 70% between three repeats, so read them as rough sizes.
They exclude the LS-lin interpolation that the CNN also needs. The learned LMMSE's
stored values are its weights for one SNR; recomputing them for a new SNR took about
1.2 ms, and that is not in the table.

Files: `results/tables/grid-neural-comparison-v2-ablation*.csv`,
`results/tables/grid-neural-comparison-v2-latency.csv`, and
`results/figures/grid-neural-comparison-v2-ablation-nmse.png`. Provenance: size tests
at commit `8c2602a`, seeds 42, 1042, and 2042, 1,000 evaluation samples per SNR, on
the same CPU software versions as above. The seed-42 baselines at full size are
identical to the sweep's and the CNN is within 0.7%.

### Seed overlap in the v1 sweep

The seeds used for the v1 sweep, and at first for the v2 sweep and out-of-distribution
test (42, 43, and 44), do not give independent training data. Generation seeds batch `i` with
`random-seed + i`, so neighbouring seeds share almost all their training and
validation channels, shifted by one batch. This was checked directly on the v2 TDL-A
data; the v1 sweep used the same seeding scheme and seeds. What differs between
those runs is the pairing of channels with SNRs in v2, the model
initialisation, and the evaluation channels.

- No test data leaked into training: evaluation uses separate seeds, starting at
  100042. The v1 averages are valid.
- The v1 seed-to-seed spread is understated, so "wins on every seed" is weaker evidence
  than three independent repeats.
- All v2 results above now use seeds 42, 1042, and 2042, whose training channels are
  independent. Seeds 43 and 44 were replaced in the sweep and the out-of-distribution
  test. The averages moved by less than 5% (8% for the CNN at 25 dB), and no
  ranking of averages between the CNN and another estimator changed: the CNN still beats the learned LMMSE in the same 18
  of 43 out-of-distribution pairs.
- The v1 sweep has not been repeated. Space new seeds by at least 1,000.

Limits of the v2 results:

- Three seeds only, and the out-of-distribution test uses one training channel
  (TDL-A, 300 ns, 200 Hz).
- Sionna's true-statistics LMMSE interpolates one grid dimension at a time, so it
  is not a strict lower bound. The learned LMMSE uses the joint time-frequency
  covariance, which is a likely reason it scores slightly better in-distribution.
- The simulation applies the channel in the frequency domain, so it does not model
  inter-symbol interference. The longest TDL-A path is about 2.9 us at 300 ns and
  9.7 us at 1000 ns, longer than the 1.4 us cyclic prefix. A real receiver would
  have extra interference in those cases.

## Next Step

1. Review the drafted background and references in `docs/report.md`.
2. Optionally add uncoded BER (bit error rate).
