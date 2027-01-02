# Experiments

Each directory contains a versioned configuration and a small runner. Install the
package in editable mode before running an experiment:

```bash
python -m pip install -e ".[ml]"
python -m channel_estimation.train experiments/grid-neural-comparison-v2/config.yaml
python experiments/grid-neural-comparison-v2/run-experiment.py
```

Experiment scripts write generated tables and figures under `results/`.

`grid-neural-comparison-v1/` also includes a heavier validation sweep:

```bash
python experiments/grid-neural-comparison-v1/run-sweep.py
```

By default, the sweep trains and evaluates the CNN (convolutional neural
network) across three TDL (tapped delay line) channel models and three random
seeds. Each run uses separate training-data, model, and evaluation seed streams.
It writes raw NMSE (normalized mean squared error) rows, summary statistics,
neural margin statistics against LS-lin (least-squares estimator with linear
interpolation) and covariance-informed LMMSE (linear minimum mean squared
error), and a channel-specific comparison figure under `results/`.

`grid-neural-comparison-v2/` is a harder version of the same comparison: a
wider, frequency-selective, time-varying channel, pilots on every 4th
subcarrier, a CNN trained across -5 to 15 dB with SNR (signal-to-noise ratio)
input, dilated convolutions, and a residual output, plus an LMMSE (linear
minimum mean squared error) baseline built from mismatched channel statistics and
one whose covariance is learned from the CNN's training data. It uses the same
`run-experiment.py` and `run-sweep.py` entry points. `run-ood.py` trains once per
seed and scores the conditions in the config's `ood` block without retraining;
`run-ablation.py` varies the training-set size and the CNN width, and `run-latency.py`
times the CNN and the learned LMMSE on one CPU thread. All results are in
`docs/results.md`.

`grid-neural-comparison-v3/` scores mismatch conditions without changing the v2
defaults. `run-mismatch.py` trains clean and mixed models, then tests delay
spread, cyclic prefix, and carrier-frequency offset. `--smoke` runs one seed on
a reduced grid. The full command is:

```bash
python experiments/grid-neural-comparison-v3/run-mismatch.py --seeds 42 1042 2042
```

To rebuild the published three-seed tables and figure from the saved results,
without retraining:

```bash
python experiments/grid-neural-comparison-v3/combine-mismatch.py
```

Space seeds by at least 1,000, as the defaults (42, 1042, 2042) do. Generation adds
the batch index to the seed, so neighbouring seeds such as 42 and 43 share most of
their training channels.
