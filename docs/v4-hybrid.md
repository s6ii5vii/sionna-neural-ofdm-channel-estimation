# v4 hybrid estimator (results pending)

v3 found that the CNN wins only just past the training delay spread, at 400 ns,
while robust LMMSE is better from 500 ns upward. v4 keeps the same small
convolutional family, but the network no longer starts from LS-lin. It sees the
robust LMMSE estimate, the LS-lin estimate, and the SNR, and it predicts a
correction that is added to robust LMMSE. The last layer starts at zero, so an
untrained hybrid equals robust LMMSE.

Training uses the v3 seeds 42, 1042, and 2042, cyclic prefixes of 6 and 48, and
both clean 300 ns training and mixed 100-1000 ns training. The test grid is the
same 330 points per seed, with 1,000 samples per point and NMSE as the metric.
The hybrid wins a delay-spread point only when it beats LS-lin, learned LMMSE,
and robust LMMSE. CFO points are reported separately and are not counted as
wins. Released v3 CNN numbers are copied into the v4 tables for comparison.

Results are pending. The owner will run the three seeds. A smoke run only
checks that training, scoring, and the tables work; those smoke numbers are not
results.

```bash
python experiments/grid-neural-comparison-v4/run-hybrid.py --seeds 42 --suffix=-seed-42
python experiments/grid-neural-comparison-v4/run-hybrid.py --seeds 1042 --suffix=-seed-1042
python experiments/grid-neural-comparison-v4/run-hybrid.py --seeds 2042 --suffix=-seed-2042
python experiments/grid-neural-comparison-v4/combine-hybrid.py
```
