# Lightweight Neural OFDM (orthogonal frequency-division multiplexing) Channel Estimation for Low-Resource 6G-Like Environments

## Abstract

This living report describes an early-stage reproducible study of pilot-based
OFDM (orthogonal frequency-division multiplexing) channel estimation under
constrained conditions. The current codebase implements a simplified
Rayleigh/AWGN (additive white Gaussian noise) simulation, Sionna resource-grid
simulation, classical estimators, dataset tooling, and an intentionally small
neural estimator. A July 2026 validation notebook shows the CNN (convolutional
neural network) improving over LS (least-squares) interpolation across TDL-A
(tapped delay line A), TDL-B (tapped delay line B), and TDL-C (tapped delay line
C), while covariance-informed LMMSE (linear minimum mean squared error) remains
the strongest estimator. Experiments evaluate whether a lightweight model offers
useful error or robustness tradeoffs under low SNR (signal-to-noise ratio),
sparse pilots, limited data, and compute constraints. On a harder sparse-pilot,
mobile channel, an LMMSE whose covariance is learned from the CNN's training data
beats the CNN in matched conditions on TDL-A, TDL-B, and TDL-C, while the CNN is
more robust to a much longer delay spread. On TDL-A the learned-covariance LMMSE
wins at every training-set and model size tested, and with only 50 training grids it
still beats the largest CNN trained on 5,600.

## Introduction

Accurate channel estimates are required for coherent wireless reception.
Classical estimators provide strong, interpretable baselines, while learned
estimators may help when model assumptions are incomplete. Any learned method
must justify its additional data and compute cost through controlled comparison.

## Background

Document OFDM (orthogonal frequency-division multiplexing) resource grids,
pilots, fading, AWGN (additive white Gaussian noise), LS (least-squares)
estimation, LMMSE (linear minimum mean squared error) assumptions, and relevant
neural channel-estimation literature here. References must be added before this
section is treated as a literature review.

## Problem setup

The current implemented model is `y = h*x + n`, with independent unit-power
Rayleigh coefficients, known non-zero pilots, and circular complex Gaussian
noise. Complex values are represented as real/imaginary feature pairs for ML
(machine learning).

## Low-resource constraints

The study will vary SNR (signal-to-noise ratio), pilot density,
training-dataset size, model capacity, and measured inference cost. The initial
sparse-pilot experiment evaluates only observed positions; full-grid
reconstruction is future work.

## Methods

Experiments are configured in YAML (YAML Ain't Markup Language) and run through
reusable package modules. Seeds, sample counts, SNR (signal-to-noise ratio)
values, pilot density, and output paths are explicit. Figures and CSV
(comma-separated values) tables are generated rather than manually transcribed.

## Baselines

LS (least-squares) estimation is implemented as element-wise division by known
non-zero pilots. LMMSE (linear minimum mean squared error) is implemented both
for the simplified NumPy model and as a covariance-informed Sionna grid
interpolator using the configured TDL (tapped delay line) profile. The v2
comparison adds two more LMMSE baselines: one that assumes the wrong channel
statistics, and one that estimates the joint time-frequency covariance from the
CNN's own training channels.

## Neural estimator

The PyTorch MLP (multilayer perceptron) flattens real/imaginary pilot features,
applies one small hidden layer, and predicts channel features; a small CNN
(convolutional neural network) estimates the channel across a full resource
grid. Architecture selection, parameter counts, training protocol,
deterministic seed policy, and best-validation checkpoint selection are
implemented. Training-set size and CNN width are varied in the size tests; other
architecture choices are not.

## Experiments

The implemented baseline profile sweeps LS (least-squares) NMSE (normalized
mean squared error) over SNR (signal-to-noise ratio). The first low-resource
profile reduces pilot density and evaluation sample count while declaring data
and model-size targets. The grid neural comparison evaluates LS-nn
(least-squares with nearest-neighbor interpolation), LS-lin (least-squares with
linear interpolation), model-informed LMMSE (linear minimum mean squared error),
and a small CNN (convolutional neural network) on a Sionna TDL (tapped delay
line) resource grid. Repeated-seed validation across standardized Sionna TDL
channel profiles is implemented.

The v2 sweep trains and tests on the same profile, for TDL-A, TDL-B, and TDL-C.
The v2 out-of-distribution experiment trains one CNN per seed on TDL-A with 300 ns
delay spread and 200 Hz Doppler, then scores it without retraining on other
profiles, delay spreads, Doppler values, and SNRs.

The size tests refit the learned LMMSE and the CNN on 50 to 5,600 TDL-A training
grids and retrain the CNN with 8 to 64 filters. Every CNN gets about the same number
of gradient steps, so small data is not confused with short training.

## Results

### Grid comparison v1

The latest validated notebook run used the grid neural comparison over TDL-A
(tapped delay line A), TDL-B (tapped delay line B), and TDL-C (tapped delay line
C), with three random seeds per channel profile and 1,000 evaluation samples per
SNR (signal-to-noise ratio). It produced the expected monotonic NMSE (normalized
mean squared error) improvement with SNR for every estimator. The CNN
(convolutional neural network) substantially reduced NMSE relative to LS-lin
(least-squares with linear interpolation), with 100% win rate across the 15
channel/SNR combinations and mean improvement ranging from 78.75% to 87.07%.
LMMSE (linear minimum mean squared error) still produced the lowest NMSE in
every tested case. This supports a stronger but still bounded conclusion: the
lightweight CNN is robustly useful versus LS interpolation across the tested
TDL-A/B/C settings, but it does not beat the model-informed LMMSE benchmark.

### Matched-profile sweep (v2)

Mean NMSE over three seeds:

| Trained and tested on | LS-lin | LMMSE, true statistics | LMMSE, mismatched | LMMSE, learned | CNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| TDL-A, -5 dB | 1.9734 | 0.1803 | 0.2950 | 0.1710 | 0.2518 |
| TDL-A, 5 dB | 0.1979 | 0.0406 | 0.1515 | 0.0363 | 0.0497 |
| TDL-A, 15 dB | 0.0203 | 0.0064 | 0.1002 | 0.0056 | 0.0088 |
| TDL-B, -5 dB | 1.9511 | 0.1929 | 0.2737 | 0.1857 | 0.2513 |
| TDL-B, 5 dB | 0.1955 | 0.0400 | 0.1197 | 0.0367 | 0.0496 |
| TDL-B, 15 dB | 0.0200 | 0.0059 | 0.0744 | 0.0053 | 0.0088 |
| TDL-C, -5 dB | 1.9460 | 0.1657 | 0.2169 | 0.1613 | 0.2298 |
| TDL-C, 5 dB | 0.1953 | 0.0411 | 0.0851 | 0.0374 | 0.0493 |
| TDL-C, 15 dB | 0.0203 | 0.0074 | 0.0607 | 0.0062 | 0.0095 |

- The learned LMMSE beats the CNN on every profile, SNR, and seed (45 of 45). The
  CNN's mean NMSE is 30% to 65% higher.
- The CNN beats LS-lin everywhere, by 53% to 88%. It beats the mismatched LMMSE in
  14 of 15 profile/SNR pairs, losing on TDL-C at -5 dB.
- Retraining barely helps the CNN on TDL-B: at 5 dB it scores 0.0496, against
  0.0498 for the CNN trained on TDL-A. The learned LMMSE improves from 0.0517 to
  0.0367. This suggests the CNN makes little use of profile-specific statistics.

### Out-of-distribution evaluation (v2)

Mean NMSE at 5 dB over three seeds:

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

### Training-set and model size (v2)

Mean NMSE on TDL-A over three seeds with independent training channels:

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

Cost of one estimate from ready-made LS pilot estimates, on one server CPU thread:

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

Timings are rough and exclude the CNN's LS-lin input and the learned LMMSE's weight
computation, about 1.2 ms for each new SNR.

This answers the low-resource question for matched conditions: when data and compute
are scarce, the learned linear estimator is the better choice, unless storage is the
tightest limit.

The full tables, figures, and provenance are listed in
[`current-status.md`](current-status.md).

Pilot density has not been varied. BER (bit error rate) should be reported
only after an end-to-end decision path exists.

## Limitations

The committed sample dataset uses one SNR (signal-to-noise ratio), each grid
CNN (convolutional neural network) in the v1 sweep trains at one dataset-generation
SNR, the grid LMMSE (linear minimum mean squared error) benchmark assumes
knowledge of the configured TDL (tapped delay line) profile, and no end-to-end
BER (bit error rate) receiver is connected yet.

The v1 sweep, v2 sweep, and out-of-distribution runs used seeds 42, 43, and 44, whose
training channels almost completely overlap. No test data leaked into training and
the averages are valid, but the seed-to-seed spread is understated. The size tests
use independent training channels and confirm the TDL-A ranking; the other results
have not been repeated. Details are in [`current-status.md`](current-status.md).

For the v2 results:

- Three seeds only, and the out-of-distribution test uses one training channel
  (TDL-A, 300 ns, 200 Hz).
- Sionna's true-statistics LMMSE interpolates one grid dimension at a time, so it
  is not a strict lower bound. The learned LMMSE uses the joint time-frequency
  covariance, which is a likely reason it scores slightly better in-distribution.
- The simulation applies the channel in the frequency domain, so it does not model
  inter-symbol interference. The longest TDL-A path is about 2.9 us at 300 ns and
  9.7 us at 1000 ns, longer than the 1.4 us cyclic prefix. A real receiver would
  have extra interference in those cases.

## Future work

1. Repeat the v2 sweep and out-of-distribution runs with independent seeds.
2. Add pilot-pattern ablations.
3. Measure latency and memory use on a constrained device.
4. Connect BER to a documented end-to-end receiver.

## References

References will be added as the background and methods are developed. No
placeholder citation should be interpreted as a completed literature review.
