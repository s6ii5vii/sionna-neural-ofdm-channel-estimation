# Results

Experiment runners save plots to `results/figures/` and machine-readable tables
to `results/tables/`.

New runs are ignored by git; add a table or figure with `git add -f` when the report
needs it.

Committed neural results over three seeds:

- `grid-neural-comparison-v1-sweep*`: the easier v1 setup;
- `grid-neural-comparison-v2-sweep*`: trained and tested on the same TDL profile;
- `grid-neural-comparison-v2-ood*`: tested on unseen channels without retraining;
- `grid-neural-comparison-v2-ablation*`: training-set and CNN size varied;
- `grid-neural-comparison-v2-latency.csv`: single-thread CPU cost (one timing run,
  not seed-averaged).

Provenance and limits are in [`docs/results.md`](../docs/results.md).
