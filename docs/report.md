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

### OFDM and pilots

OFDM (orthogonal frequency-division multiplexing) splits a wide channel into many
narrow subcarriers and can be implemented with the discrete Fourier transform [1].
When the cyclic prefix is longer than the channel's delays and the channel changes
little within one symbol, each resource element sees a single complex gain:

$$Y[k,l] = H[k,l] X[k,l] + N[k,l]$$

Here $k$ is the subcarrier, $l$ the OFDM symbol, and $N$ is AWGN (additive white
Gaussian noise) with variance $\sigma^2$. The receiver knows $X$ only at the pilots.
Channel estimation means recovering $H$ over the whole grid from those few noisy
observations. This is possible because $H$ is correlated: a longer delay spread makes
it vary faster across subcarriers, and a higher Doppler makes it vary faster across
symbols. Sparser pilots cost less throughput but leave more to interpolate.

### Classical estimators

LS (least-squares) estimation divides by the known pilot. It needs no channel
statistics, but it keeps all the noise, and it needs separate interpolation between
pilots. Comparisons of pilot layouts and interpolation methods are well established [2].

LMMSE (linear minimum mean squared error) estimation also uses the channel's
correlation. With unit-power pilots, pilot LS estimates $\hat{h}_p$, and a zero-mean
channel, the full-grid estimate is

$$\hat{h} = R_{hp}\left(R_{pp} + \sigma^2 I\right)^{-1}\hat{h}_p$$

where $R_{pp}$ is the channel covariance between pilots and $R_{hp}$ the covariance
between the whole grid and the pilots. Early OFDM work estimated the channel from its
time-domain statistics [3] and reduced the cost of LMMSE with low-rank
approximations [4]. Filtering over time and frequency jointly is the optimal linear
approach, but two one-dimensional filters in sequence are simpler and nearly as
good [5].

The weakness of LMMSE is that $R$ and $\sigma^2$ must be known. Real channel
statistics usually are not, so robust designs aim to be insensitive to the mismatch
between assumed and true statistics [6]. This report includes a mismatched LMMSE for
that reason. A second option is to estimate the covariance from $M$ example channels:

$$\hat{R} = \frac{1}{M}\sum_{m=1}^{M} h_m h_m^{H}$$

This is the learned LMMSE used here. It is still a linear estimator, but it needs the
same kind of training data as a neural network.

### Neural estimators

Neural networks have been applied to this problem in several ways. Ye et al. trained a
network to detect symbols directly, with the channel estimated only implicitly [7].
ChannelNet treats the time-frequency response as an image and combines
super-resolution with denoising [8]. ReEsNet uses a residual network designed for
channel estimation [9], and Interpolation-ResNet lowers its cost by replacing a learned
upsampling layer with plain interpolation [10]. The CNN (convolutional neural network)
in this report follows the same general idea: it takes the LS-lin (least-squares with
linear interpolation) estimate as input and predicts a correction to it.

Other work sits between the two families. Neumann et al. derived a network structure
from the MMSE (minimum mean squared error) estimator itself [11]. Attention-aided MMSE
uses a neural network to learn a linear filter, so that inference is a single linear
operation [12].

The closest comparison found is by Mashhadi and Gündüz, who also fitted the LMMSE
covariance on the network's training set [13]. In their massive multi-antenna
setting the network beat that LMMSE. The matched-channel results below go the other way,
for a small CNN on a single-antenna link, so neither outcome should be
assumed to carry over to other settings.

Two questions from this literature matter most here:

- **How strong is the baseline?** ChannelNet comes close to an MMSE estimator with full
  channel statistics at low SNR (signal-to-noise ratio) and beats one with estimated
  statistics, but the full-statistics MMSE stays best [8]. Hu et al. found that, for a
  linear Gaussian model, a neural network almost matches LMMSE, and overtakes it once the
  assumed covariance is wrong enough [14]. Mei et al. related training-set size to error
  for a linear learned estimator [15].
- **Does it generalize?** Many networks are trained and tested on the same or similar
  channels and degrade on others. Luan and Thompson address this by designing the
  training data [16].

### What theory predicts

If the channel is zero-mean and jointly Gaussian, and its covariance and the noise power are
known, the LMMSE estimate is also the best possible estimate in mean squared error. No
neural network can then beat it on average. TDL-A, TDL-B, and TDL-C (tapped delay line
profiles A, B, and C) from 3GPP TR 38.901 [17] have only Rayleigh-fading taps, so the simulated
channels here are close to this case. With enough training grids, the learned LMMSE
approaches that optimum. A neural network therefore has room to win only when test
conditions differ from training, when training data is too scarce to estimate the
covariance, or when the channel is not Gaussian.

This report tests the first two. It does not propose a new architecture. It compares a
small CNN with an LMMSE fitted to the same training data, in matched conditions, on
unseen channels, and with reduced data and model size. The resource-grid
simulations use Sionna [18].

This section covers the work needed to place the experiments. It is not a systematic
literature review.

## Problem setup

The task is to estimate the channel at every resource element of an OFDM (orthogonal
frequency-division multiplexing) grid from noisy observations at the pilots. The link
has one transmit and one receive antenna. Every estimator sees the same received grid
and known pilots; the LMMSE estimators and the v2 CNN are also given the noise level. The main results use two setups:

| Setting | Grid comparison v1 | Grid comparison v2 |
| --- | --- | --- |
| Grid | 72 subcarriers x 14 symbols | 144 subcarriers x 14 symbols |
| Pilot symbols | 2 (indices 2 and 11) | 2 (indices 2 and 11) |
| Pilots within those symbols | every subcarrier | every 4th subcarrier, plus the last |
| Pilots per grid | 144 of 1,008 (14.3%) | 74 of 2,016 (3.7%) |
| Channel profiles | TDL-A, TDL-B, TDL-C | TDL-A, TDL-B, TDL-C |
| Delay spread | 100 ns | 300 ns |
| Maximum Doppler | 0 Hz | 200 Hz (about 62 km/h) |
| CNN training SNR | 10 dB | -5 to 15 dB |

Both use 30 kHz subcarrier spacing and a 3.5 GHz carrier, and are tested from -5 to
15 dB SNR (signal-to-noise ratio) in 5 dB steps. The out-of-distribution test also
changes the v2 delay spread, Doppler, profile, and SNR range.

The score is NMSE (normalized mean squared error) over the full grid, so it includes
the positions between pilots. The CNN (convolutional neural network) handles complex
values as separate real and imaginary channels.

The repository also keeps an earlier, simpler NumPy model, `y = h*x + n`, with
independent Rayleigh coefficients and an estimate only at the pilots. It is used for
the first LS (least-squares) baseline and the small MLP (multilayer perceptron), not
for the grid results below.

## Low-resource constraints

"Low-resource" covers four limits, which are tested to different degrees:

- **Few pilots:** v2 uses 3.7% of the grid for pilots. Density was not varied on its
  own, so its separate effect is unknown.
- **Little training data:** the size tests use 50 to 5,600 training grids.
- **Small models:** the CNN is tested with 8 to 64 filters, or 2,122 to 113,730
  parameters. The main 32-filter model has 29,218, within the project's target of
  50,000; the 64-filter model exceeds that target and is included for comparison.
- **Limited compute:** stored values, multiplications, and running time are reported
  for one server CPU thread. Nothing has been measured on a constrained device.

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
| TDL-A, -5 dB | 2.0117 | 0.1834 | 0.2977 | 0.1745 | 0.2588 |
| TDL-A, 5 dB | 0.2017 | 0.0416 | 0.1530 | 0.0372 | 0.0507 |
| TDL-A, 15 dB | 0.0207 | 0.0066 | 0.1016 | 0.0057 | 0.0090 |
| TDL-B, -5 dB | 2.0093 | 0.2006 | 0.2823 | 0.1925 | 0.2619 |
| TDL-B, 5 dB | 0.2013 | 0.0414 | 0.1238 | 0.0379 | 0.0509 |
| TDL-B, 15 dB | 0.0206 | 0.0061 | 0.0770 | 0.0055 | 0.0090 |
| TDL-C, -5 dB | 1.9964 | 0.1700 | 0.2200 | 0.1650 | 0.2345 |
| TDL-C, 5 dB | 0.2004 | 0.0422 | 0.0871 | 0.0383 | 0.0503 |
| TDL-C, 15 dB | 0.0208 | 0.0075 | 0.0622 | 0.0063 | 0.0096 |

- The learned LMMSE beats the CNN on every profile, SNR, and seed (45 of 45). The
  CNN's mean NMSE is 30% to 64% higher.
- The CNN beats LS-lin everywhere, by 54% to 88%. It beats the mismatched LMMSE in
  14 of 15 profile/SNR pairs, losing on TDL-C at -5 dB.
- Retraining barely helps the CNN on TDL-B: at 5 dB it scores 0.0509, against
  0.0512 for the CNN trained on TDL-A. The learned LMMSE improves from 0.0535 to
  0.0379. This suggests the CNN makes little use of profile-specific statistics.

### Out-of-distribution evaluation (v2)

Mean NMSE at 5 dB over three seeds:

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

The v1 sweep used seeds 42, 43, and 44, whose training channels almost completely
overlap. No test data leaked into training and the averages are valid, but the
seed-to-seed spread is understated. All v2 results use seeds with independent training
channels. Details are in [`current-status.md`](current-status.md).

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

1. Add pilot-pattern ablations.
2. Measure latency and memory use on a constrained device.
3. Connect BER to a documented end-to-end receiver.

## References

1. S. B. Weinstein and P. M. Ebert, "Data transmission by frequency-division multiplexing using the discrete Fourier transform," *IEEE Transactions on Communication Technology*, vol. 19, no. 5, pp. 628-634, 1971. doi:10.1109/TCOM.1971.1090705
2. S. Coleri, M. Ergen, A. Puri, and A. Bahai, "Channel estimation techniques based on pilot arrangement in OFDM systems," *IEEE Transactions on Broadcasting*, vol. 48, no. 3, pp. 223-229, 2002. doi:10.1109/TBC.2002.804034
3. J.-J. van de Beek, O. Edfors, M. Sandell, S. K. Wilson, and P. O. Börjesson, "On channel estimation in OFDM systems," in *Proc. IEEE Vehicular Technology Conference*, vol. 2, pp. 815-819, 1995. doi:10.1109/VETEC.1995.504981
4. O. Edfors, M. Sandell, J.-J. van de Beek, S. K. Wilson, and P. O. Börjesson, "OFDM channel estimation by singular value decomposition," *IEEE Transactions on Communications*, vol. 46, no. 7, pp. 931-939, 1998. doi:10.1109/26.701321
5. P. Hoeher, S. Kaiser, and P. Robertson, "Two-dimensional pilot-symbol-aided channel estimation by Wiener filtering," in *Proc. IEEE ICASSP*, vol. 3, pp. 1845-1848, 1997. doi:10.1109/ICASSP.1997.598897
6. Y. Li, L. J. Cimini, and N. R. Sollenberger, "Robust channel estimation for OFDM systems with rapid dispersive fading channels," *IEEE Transactions on Communications*, vol. 46, no. 7, pp. 902-915, 1998. doi:10.1109/26.701317
7. H. Ye, G. Y. Li, and B.-H. F. Juang, "Power of deep learning for channel estimation and signal detection in OFDM systems," *IEEE Wireless Communications Letters*, vol. 7, no. 1, pp. 114-117, 2018. doi:10.1109/LWC.2017.2757490
8. M. Soltani, V. Pourahmadi, A. Mirzaei, and H. Sheikhzadeh, "Deep learning-based channel estimation," *IEEE Communications Letters*, vol. 23, no. 4, pp. 652-655, 2019. doi:10.1109/LCOMM.2019.2898944
9. L. Li, H. Chen, H.-H. Chang, and L. Liu, "Deep residual learning meets OFDM channel estimation," *IEEE Wireless Communications Letters*, vol. 9, no. 5, pp. 615-618, 2020. doi:10.1109/LWC.2019.2962796
10. D. Luan and J. Thompson, "Low complexity channel estimation with neural network solutions," in *Proc. International ITG Workshop on Smart Antennas (WSA)*, 2021. arXiv:2201.09934
11. D. Neumann, T. Wiese, and W. Utschick, "Learning the MMSE channel estimator," *IEEE Transactions on Signal Processing*, vol. 66, no. 11, pp. 2905-2917, 2018. doi:10.1109/TSP.2018.2799164
12. T. Ha, C. Jung, H. Kim, J. Park, and J. Park, "Learning MMSE filters for OFDM channel estimation: Attention transformer gains at linear inference," 2025. arXiv:2506.00452
13. M. B. Mashhadi and D. Gündüz, "Pruning the pilots: Deep learning-based pilot design and channel estimation for MIMO-OFDM systems," *IEEE Transactions on Wireless Communications*, vol. 20, no. 10, pp. 6315-6328, 2021. doi:10.1109/TWC.2021.3073309
14. Q. Hu, F. Gao, H. Zhang, S. Jin, and G. Y. Li, "Deep learning for channel estimation: Interpretation, performance, and comparison," *IEEE Transactions on Wireless Communications*, vol. 20, no. 4, pp. 2398-2412, 2021. doi:10.1109/TWC.2020.3042074
15. K. Mei, J. Liu, X. Zhang, N. Rajatheva, and J. Wei, "Performance analysis on machine learning-based channel estimation," *IEEE Transactions on Communications*, vol. 69, no. 8, pp. 5183-5193, 2021. doi:10.1109/TCOMM.2021.3083597
16. D. Luan and J. Thompson, "Achieving robust channel estimation neural networks by designed training data," 2025. arXiv:2507.12630
17. 3GPP, "Study on channel model for frequencies from 0.5 to 100 GHz," Technical Report TR 38.901.
18. J. Hoydis, S. Cammerer, F. Ait Aoudia, A. Vem, N. Binder, G. Marcus, and A. Keller, "Sionna: An open-source library for next-generation physical layer research," 2022. arXiv:2203.11854
