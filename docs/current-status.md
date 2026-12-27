# Current Project Status

Last updated: 2026-12-27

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
| TDL-A, -5 dB | 1.9734 | 0.1803 | 0.2950 | 0.1710 | 0.2518 |
| TDL-A, 0 dB | 0.6245 | 0.0906 | 0.2018 | 0.0839 | 0.1134 |
| TDL-A, 5 dB | 0.1979 | 0.0406 | 0.1515 | 0.0363 | 0.0497 |
| TDL-A, 10 dB | 0.0630 | 0.0168 | 0.1215 | 0.0146 | 0.0207 |
| TDL-A, 15 dB | 0.0203 | 0.0064 | 0.1002 | 0.0056 | 0.0088 |
| TDL-B, -5 dB | 1.9511 | 0.1929 | 0.2737 | 0.1857 | 0.2513 |
| TDL-B, 0 dB | 0.6173 | 0.0922 | 0.1758 | 0.0870 | 0.1132 |
| TDL-B, 5 dB | 0.1955 | 0.0400 | 0.1197 | 0.0367 | 0.0496 |
| TDL-B, 10 dB | 0.0621 | 0.0160 | 0.0907 | 0.0143 | 0.0205 |
| TDL-B, 15 dB | 0.0200 | 0.0059 | 0.0744 | 0.0053 | 0.0088 |
| TDL-C, -5 dB | 1.9460 | 0.1657 | 0.2169 | 0.1613 | 0.2298 |
| TDL-C, 0 dB | 0.6159 | 0.0848 | 0.1228 | 0.0805 | 0.1059 |
| TDL-C, 5 dB | 0.1953 | 0.0411 | 0.0851 | 0.0374 | 0.0493 |
| TDL-C, 10 dB | 0.0623 | 0.0182 | 0.0691 | 0.0158 | 0.0215 |
| TDL-C, 15 dB | 0.0203 | 0.0074 | 0.0607 | 0.0062 | 0.0095 |

- The learned LMMSE beats the CNN on every profile, SNR, and seed (45 of 45). The
  CNN's mean NMSE is 30% to 65% higher.
- The CNN beats LS-lin everywhere, by 53% to 88%. It beats the mismatched LMMSE in
  14 of 15 profile/SNR pairs, losing on TDL-C at -5 dB.
- Retraining barely helps the CNN on TDL-B: at 5 dB it scores 0.0496, against
  0.0498 for the CNN trained on TDL-A. The learned LMMSE improves from 0.0517 to
  0.0367. This suggests the CNN makes little use of profile-specific statistics.

Files: `results/tables/grid-neural-comparison-v2-sweep*-v1.csv` and
`results/figures/grid-neural-comparison-v2-sweep-v1-nmse.png` (the `-v1` suffix is the sweep output
format, not the experiment version). Provenance: code at commit `19524e4`, seeds
42, 43, and 44, 1,000 evaluation samples per SNR, on the same CPU software versions
as below. The TDL-A runs agree with the in-distribution results below: the
baselines are identical and the retrained CNNs are within 2.1%.

### Out-of-distribution results

One CNN per seed was trained on TDL-A, 300 ns, 200 Hz, -5 to 15 dB, then tested
under nine conditions without retraining. `lmmse-learned` was fitted once on the
same data. Mean NMSE over three seeds:

| Test condition (no retraining) | LS-lin | LMMSE, true statistics | LMMSE, mismatched | LMMSE, learned | CNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| in-distribution, -5 dB | 1.9734 | 0.1803 | 0.2950 | 0.1710 | 0.2523 |
| in-distribution, 5 dB | 0.1979 | 0.0406 | 0.1515 | 0.0363 | 0.0498 |
| in-distribution, 15 dB | 0.0203 | 0.0064 | 0.1002 | 0.0056 | 0.0088 |
| profile-tdl-b, -5 dB | 1.9511 | 0.1929 | 0.2737 | 0.2547 | 0.2504 |
| profile-tdl-b, 5 dB | 0.1955 | 0.0400 | 0.1197 | 0.0517 | 0.0498 |
| profile-tdl-b, 15 dB | 0.0200 | 0.0059 | 0.0744 | 0.0072 | 0.0087 |
| profile-tdl-c, -5 dB | 1.9460 | 0.1657 | 0.2169 | 0.2215 | 0.2380 |
| profile-tdl-c, 5 dB | 0.1953 | 0.0411 | 0.0851 | 0.0558 | 0.0523 |
| profile-tdl-c, 15 dB | 0.0203 | 0.0074 | 0.0607 | 0.0168 | 0.0114 |
| delay-100ns, -5 dB | 1.9791 | 0.1155 | 0.1186 | 0.2188 | 0.2226 |
| delay-100ns, 5 dB | 0.1980 | 0.0218 | 0.0312 | 0.0458 | 0.0460 |
| delay-100ns, 15 dB | 0.0199 | 0.0033 | 0.0175 | 0.0063 | 0.0083 |
| delay-1000ns, -5 dB | 2.0234 | 0.2486 | 0.6601 | 0.5502 | 0.4000 |
| delay-1000ns, 5 dB | 0.2358 | 0.0631 | 0.3519 | 0.2401 | 0.1786 |
| delay-1000ns, 15 dB | 0.0572 | 0.0110 | 0.2657 | 0.1773 | 0.1090 |
| doppler-0hz, -5 dB | 1.9729 | 0.1683 | 0.2830 | 0.1616 | 0.2407 |
| doppler-0hz, 5 dB | 0.1977 | 0.0323 | 0.1383 | 0.0333 | 0.0448 |
| doppler-0hz, 15 dB | 0.0202 | 0.0041 | 0.0863 | 0.0051 | 0.0076 |
| doppler-400hz, -5 dB | 1.9778 | 0.2002 | 0.3304 | 0.1983 | 0.2864 |
| doppler-400hz, 5 dB | 0.1994 | 0.0466 | 0.1903 | 0.0459 | 0.0645 |
| doppler-400hz, 15 dB | 0.0216 | 0.0071 | 0.1407 | 0.0080 | 0.0128 |
| delay-1000ns-doppler-400hz, -5 dB | 2.0200 | 0.2715 | 0.6792 | 0.5750 | 0.4283 |
| delay-1000ns-doppler-400hz, 5 dB | 0.2365 | 0.0720 | 0.3822 | 0.2653 | 0.1919 |
| delay-1000ns-doppler-400hz, 15 dB | 0.0583 | 0.0121 | 0.2987 | 0.1848 | 0.1137 |
| snr-outside-training, -10 dB | 6.2390 | 0.3165 | 0.4633 | 0.3086 | 0.6165 |
| snr-outside-training, 20 dB | 0.0068 | 0.0023 | 0.0828 | 0.0021 | 0.0048 |
| snr-outside-training, 25 dB | 0.0026 | 0.0008 | 0.0709 | 0.0008 | 0.0040 |

- **Same channel as training:** the learned-covariance LMMSE beats the CNN at
  every SNR. The CNN's NMSE is 36% to 56% higher, although both use the same
  training data. The CNN still beats LS-lin (by 57% to 87%) and the mismatched
  LMMSE (by 14% to 91%).
- **Doppler of 0 or 400 Hz:** same ranking; the learned LMMSE stays ahead.
- **TDL-B, TDL-C, or 100 ns delay spread:** the CNN and the learned LMMSE are
  close, and which one wins depends on the SNR. The clearest CNN lead is TDL-C at
  15 dB (0.0114 against 0.0168). At 100 ns the mismatched LMMSE, whose
  assumptions are then nearly right, beats both up to 5 dB.
- **1000 ns delay spread:** the CNN beats the learned LMMSE at every SNR, by 26%
  to 39%, but both degrade badly. Plain LS-lin beats both at 10 and 15 dB.
- **SNR outside -5 to 15 dB:** the learned LMMSE wins. The CNN is twice as bad at
  -10 dB, and at 25 dB it loses even to LS-lin.
- **Overall:** the CNN beats the learned LMMSE in 18 of 43 condition/SNR pairs and
  never beats the true-statistics LMMSE.

The defensible claim is narrow: with the same training data, a linear estimator
with a learned covariance is better when test conditions match training, and the
CNN is more robust when the delay spread is much longer than in training.

Full tables (including 0 and 10 dB, LS-nn, and standard deviations) are in
`results/tables/grid-neural-comparison-v2-ood*.csv`; the figure is `results/figures/grid-neural-comparison-v2-ood-nmse.png`.

Provenance: code at commit `cae96d8`, seeds 42, 43, and 44, 1,000 evaluation
samples per SNR, CPU, Python 3.12.3, Sionna 2.2.1, PyTorch 2.16.0, NumPy 2.2.6.
Seeds 43 and 44 ran out of memory when three seeds were scored at once, so they
were scored again from their saved checkpoints. Repeating the in-distribution
condition for seed 42 that way reproduced its original values. The figure's
legend was moved afterwards; its data is unchanged.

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

### Seed overlap in the earlier results

The seeds used for the v1 sweep, v2 sweep, and out-of-distribution results (42, 43,
and 44) do not give independent training data. Generation seeds batch `i` with
`random-seed + i`, so neighbouring seeds share almost all their training and
validation channels, shifted by one batch. This was checked directly on the v2 TDL-A
data; the v1 sweep used the same seeding scheme and seeds. What differs between
those runs is the pairing of channels with SNRs in v2, the model
initialisation, and the evaluation channels.

- No test data leaked into training: evaluation uses separate seeds, starting at
  100042. The reported averages are valid.
- The seed-to-seed spread is understated, so "wins on every seed" is weaker evidence
  than three independent repeats.
- The size tests use seeds 42, 1042, and 2042, whose training channels are
  independent. On TDL-A at full size they give the same ranking and similar averages
  (at 5 dB: learned LMMSE 0.0372 against 0.0363, CNN 0.0507 against 0.0497). The
  CNN's standard deviation is 1.4 to 3.3 times larger, a rough figure from three runs.
- TDL-B, TDL-C, and the out-of-distribution results have not been repeated with
  independent seeds. Space new seeds by at least 1,000.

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

1. Finish the background and references in `docs/report.md`.
2. Optionally repeat the v2 sweep and out-of-distribution runs with independent
   seeds (42, 1042, 2042).
3. Optionally add uncoded BER (bit error rate).
