# Full results

Complete tables, provenance, and limits for the results summarised in
[`report.md`](report.md). NMSE (normalized mean squared error) is averaged over three
seeds; lower is better.

## Grid Comparison v1

TDL-A, TDL-B, and TDL-C (tapped delay line profiles), seeds 42, 1042, and 2042, and
1,000 evaluation samples per SNR (signal-to-noise ratio).

Mean NMSE over three seeds:

| Channel | SNR (signal-to-noise ratio, dB) | LS-lin (least-squares with linear interpolation) | LMMSE (linear minimum mean squared error) | Neural CNN (convolutional neural network) |
| --- | ---: | ---: | ---: | ---: |
| TDL-A | -5 | 2.868190 | 0.046794 | 0.433725 |
| TDL-A | 0 | 0.907001 | 0.018030 | 0.126641 |
| TDL-A | 5 | 0.286819 | 0.006643 | 0.038144 |
| TDL-A | 10 | 0.090700 | 0.002359 | 0.013147 |
| TDL-A | 15 | 0.028682 | 0.000845 | 0.005837 |
| TDL-B | -5 | 2.884669 | 0.047908 | 0.465694 |
| TDL-B | 0 | 0.912213 | 0.018245 | 0.130371 |
| TDL-B | 5 | 0.288467 | 0.006510 | 0.037720 |
| TDL-B | 10 | 0.091221 | 0.002206 | 0.012661 |
| TDL-B | 15 | 0.028847 | 0.000756 | 0.005459 |
| TDL-C | -5 | 2.915435 | 0.048437 | 0.478082 |
| TDL-C | 0 | 0.921941 | 0.019813 | 0.134585 |
| TDL-C | 5 | 0.291544 | 0.007379 | 0.038916 |
| TDL-C | 10 | 0.092194 | 0.002655 | 0.013037 |
| TDL-C | 15 | 0.029154 | 0.000929 | 0.005713 |

- The CNN beats LS-lin for every channel, SNR, and seed, by 80% to 87% on average.
- LMMSE is best everywhere. It uses the true channel statistics, which the CNN does
  not have.
- The v1 CNN trains at one SNR (10 dB).

Files: `results/tables/grid-neural-comparison-v1-sweep*.csv` and
`results/figures/grid-neural-comparison-v1-sweep-v1-nmse.png`. Provenance: commit
`0612031`, CPU, Python 3.12, Sionna 2.2.1, PyTorch 2.16.0, NumPy 2.2.6.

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
  This gain holds only against the learned LMMSE trained at 300 ns; robust LMMSE
  closes it in v3.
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

### Choosing seeds

Generation seeds batch `i` with `random-seed + i`, so neighbouring seeds such as 42 and
43 share almost all their training channels. Space seeds by at least 1,000. Evaluation
uses separate seeds, starting at 100042, so no test data leaks into training.

Earlier versions of the v1 sweep, the v2 sweep, and the out-of-distribution test used
seeds 42, 43, and 44. All three were repeated with seeds 42, 1042, and 2042, and every
result here comes from those runs. No conclusion changed: v1 averages moved by about 6%
or less, and v2 averages by less than 5% (8% for the CNN at 25 dB).

Limits of the v2 results:

- Latency was measured on one server CPU thread, not a constrained device, and memory
  use was not measured.
- Three seeds only, and the out-of-distribution test uses one training channel
  (TDL-A, 300 ns, 200 Hz).
- Sionna's true-statistics LMMSE interpolates one grid dimension at a time, so it
  is not a strict lower bound. The learned LMMSE uses the joint time-frequency
  covariance, which is a likely reason it scores slightly better in-distribution.
- The simulation applies the channel in the frequency domain, so it does not model
  inter-symbol interference. The longest TDL-A path is about 2.9 us at 300 ns and
  9.7 us at 1000 ns, longer than the 1.4 us cyclic prefix. A real receiver would
  have extra interference in those cases.

## Grid Comparison v3 (3 seeds)

All v3 sweeps are complete: seeds 42, 1042, and 2042, at CPs of 6 and 48 samples.
The combined results below are final. The seed-42 details that follow are kept
as a record of the first run.

v3 keeps the v2 training setup and changes the question: under which mismatch
conditions does the CNN beat a properly trained classical estimator, and by how
much? The CNN wins a point only when its NMSE is below learned LMMSE, robust
LMMSE, and LS-lin. Robust LMMSE averages the TDL-A frequency covariance over
100-1500 ns. Oracle LMMSE uses the true test statistics and, on the CFO axis,
compensates the known offset. Tests use the time-domain channel path, 1,000
evaluation grids, and evaluation batches of 64.

### Combined three-seed results

Mean NMSE ± sample standard deviation across seeds at 5 dB, CP 48:

| Training and test channel | CNN | learned LMMSE | robust LMMSE | LS-lin | oracle LMMSE | CNN wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean, TDL-A 300 ns | 0.0561 ± 0.0004 | 0.0384 ± 0.0005 | 0.0719 ± 0.0005 | 0.2001 ± 0.0026 | 0.0552 ± 0.0004 | 0/3 |
| clean, TDL-A 400 ns | 0.0672 ± 0.0016 | 0.0708 ± 0.0013 | 0.0724 ± 0.0011 | 0.2003 ± 0.0039 | 0.0574 ± 0.0008 | 3/3 |
| clean, TDL-A 1000 ns | 0.1807 ± 0.0101 | 0.2427 ± 0.0041 | 0.1122 ± 0.0024 | 0.2398 ± 0.0062 | 0.0760 ± 0.0013 | 0/3 |
| clean, TDL-A 1500 ns | 0.2440 ± 0.0099 | 0.2383 ± 0.0072 | 0.1478 ± 0.0049 | 0.3134 ± 0.0095 | 0.0826 ± 0.0024 | 0/3 |
| mixed, TDL-A 300 ns | 0.0652 ± 0.0014 | 0.0550 ± 0.0014 | 0.0719 ± 0.0005 | 0.2001 ± 0.0026 | 0.0552 ± 0.0004 | 0/3 |
| mixed, TDL-A 400 ns | 0.0672 ± 0.0016 | 0.0584 ± 0.0018 | 0.0724 ± 0.0011 | 0.2003 ± 0.0039 | 0.0574 ± 0.0008 | 0/3 |
| mixed, TDL-A 1000 ns | 0.1135 ± 0.0014 | 0.1055 ± 0.0024 | 0.1122 ± 0.0024 | 0.2398 ± 0.0062 | 0.0760 ± 0.0013 | 0/3 |
| mixed, TDL-A 1500 ns | 0.1734 ± 0.0013 | 0.1717 ± 0.0049 | 0.1478 ± 0.0049 | 0.3134 ± 0.0095 | 0.0826 ± 0.0024 | 0/3 |
| clean, CFO 0.05 | 0.7765 ± 0.0149 | 0.9422 ± 0.0017 | 0.6524 ± 0.0033 | 1.4028 ± 0.0020 | 0.0552 ± 0.0004 | 0/3 |

The CP-6 table is in the [README](../README.md#v3-channel-mismatch-3-seeds).

| Seed | CNN wins | CFO wins | Wins excluding CFO |
| --- | ---: | ---: | ---: |
| 42 | 23 / 330 | 14 / 50 | 9 / 280 |
| 1042 | 23 / 330 | 14 / 50 | 9 / 280 |
| 2042 | 25 / 330 | 14 / 50 | 11 / 280 |

Sixteen points are CNN wins in all three seeds: clean TDL-A at 400 ns and 5, 10,
and 15 dB for both CPs (6 points), mixed TDL-C at 1500 ns and 0 dB for both CPs
(2 points), and 8 CFO points. The CFO wins do not show robustness: at every
non-zero offset tested, the CNN and all three classical baselines have at least
3.7 times the NMSE of the CFO-compensated oracle.

With clean training, robust LMMSE is better than the CNN, learned LMMSE, and
LS-lin at every TDL-A delay spread from 500 to 1500 ns, for all SNRs, seeds, and
both CPs.

Files: `results/tables/grid-neural-comparison-v3-3seed.csv`,
`results/tables/grid-neural-comparison-v3-3seed-summary.csv`,
`results/tables/grid-neural-comparison-v3-3seed-margins.csv`, and
`results/figures/grid-neural-comparison-v3-3seed-headline.png`.
The summary's `nmse-std` is the sample standard deviation across seeds (0 for a
single seed). In the margin tables, each gain is the mean of the per-seed
percentage gains, and a positive gain means the CNN has lower NMSE.
`python experiments/grid-neural-comparison-v3/combine-mismatch.py` rebuilds these
files from the individual seed tables.

Provenance: seed 42 ran on CPU. Seeds 1042 and 2042 ran with the same code on a
Google Colab T4 GPU. See [`results/README.md`](../results/README.md) for the
individual seed files.

### Pipeline check

A smoke run with seed 42, 64 training grids, 2 epochs, 16 evaluation grids, CP 6,
and 5 dB finished. Those NMSE values only show that training, scoring, and the
headline figure work. They are not scientific results.

Files: `results/tables/grid-neural-comparison-v3-smoke*.csv` and
`results/figures/grid-neural-comparison-v3-smoke-headline.png`.

### Seed 42, CP 6: delay spread at 5 dB

Clean training is TDL-A, 300 ns, 200 Hz. Mixed training draws the delay spread
per batch from 100-1000 ns. The values in this and the following seed-42 subsections are from seed 42 only;
see the combined results above for all seeds.

| Test condition | LS-lin | learned LMMSE | robust LMMSE | oracle | CNN, clean | CNN, mixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TDL-A, 100 ns | 0.1972 | 0.0474 / 0.0520 | 0.0592 | 0.0285 | 0.0506 | 0.0594 |
| TDL-A, 300 ns | 0.2086 | 0.0375 / 0.0540 | 0.0709 | 0.0548 | 0.0552 | 0.0635 |
| TDL-A, 400 ns | 0.2099 | 0.0694 / 0.0575 | 0.0713 | 0.0571 | 0.0663 | 0.0652 |
| TDL-A, 1000 ns | 0.2674 | 0.2371 / 0.1112 | 0.1182 | 0.0827 | 0.1815 | 0.1243 |
| TDL-A, 1500 ns | 0.3462 | 0.2349 / 0.1795 | 0.1583 | 0.0955 | 0.2450 | 0.1885 |
| TDL-C, 1000 ns | 0.2715 | 0.1184 / 0.1062 | 0.1087 | 0.0749 | 0.1247 | 0.1102 |
| TDL-C, 1500 ns | 0.3109 | 0.2466 / 0.1454 | 0.1535 | 0.0937 | 0.1859 | 0.1484 |

The learned-LMMSE column shows clean / mixed. LS-lin, robust LMMSE, and the
oracle do not depend on the training regime.

- Clean training, 5 dB: the CNN wins 1 of 13 delay-spread points, TDL-A at
  400 ns (0.0663 against learned 0.0694 and robust 0.0713). From 500 ns upward
  the CNN still beats learned LMMSE on several TDL-A points, but robust LMMSE
  is better, so those points are not CNN wins.
- Mixed training, 5 dB: the CNN wins 0 of 13 delay-spread points and 0 of 2
  extra profile points (TDL-B and TDL-C at 300 ns). Mixed training lowers the
  CNN NMSE at 1000 ns from 0.1815 to 0.1243, and learned LMMSE from 0.2371 to
  0.1112. The matched 300 ns cost is 0.0552 to 0.0635 for the CNN and 0.0375
  to 0.0540 for learned LMMSE.
- At 1000 ns the clean CNN beats learned LMMSE at every SNR, but robust LMMSE
  stays ahead. At 10 and 15 dB, LS-lin also beats the clean CNN there
  (0.1364 and 0.0949 against 0.1402 and 0.1180).

### Seed 42, CP 6: CFO at 5 dB

Clean-trained models, TDL-A, 300 ns:

| CFO / subcarrier spacing | LS-lin | learned LMMSE | robust LMMSE | oracle | CNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.2086 | 0.0375 | 0.0709 | 0.0548 | 0.0552 |
| 0.02 | 1.1267 | 0.8181 | 0.7520 | 0.0548 | 0.7448 |
| 0.05 | 2.1103 | 1.5244 | 1.2311 | 0.0548 | 1.2944 |
| 0.10 | 1.9328 | 1.6934 | 1.7265 | 0.0548 | 1.6859 |
| 0.20 | 3.7765 | 3.4190 | 3.4305 | 0.0548 | 3.3452 |

The CNN wins 3 of 5 CFO points at 5 dB, but every non-oracle estimator is far
from the CFO-aware oracle once the offset is non-zero. The oracle stays at
0.0548 because it compensates the known offset.

### Seed 42, CP 6: win count

Across 33 condition groups and 5 SNRs, the CNN wins 16 of 165 points. Most of
those wins are CFO points where every uncompensated estimator has failed. On
the delay-spread axis the clean CNN wins TDL-A 400 ns at 5, 10, and 15 dB. The
mixed CNN wins TDL-C 1500 ns at -5 and 0 dB.

![NMSE versus test delay spread](../results/figures/grid-neural-comparison-v3-headline.png)

Files: `results/tables/grid-neural-comparison-v3.csv`,
`results/tables/grid-neural-comparison-v3-summary.csv`,
`results/tables/grid-neural-comparison-v3-margins.csv`, and
`results/figures/grid-neural-comparison-v3-headline.png`. Provenance: seed 42,
CP 6, CPU, Python 3.12.3, Sionna 2.2.1, PyTorch 2.16.0, NumPy 2.2.6. The run
started from commit `7407756` plus the uncommitted v3 code on `v3-mismatch`.
