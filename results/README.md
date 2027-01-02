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

v3 mismatch outputs:

- `grid-neural-comparison-v3-3seed*`: final combined results over seeds 42, 1042,
  and 2042, with both cyclic prefixes (6 and 48). The summary stores the mean and
  sample standard deviation across seeds; the margins count CNN wins per condition;
- `grid-neural-comparison-v3.csv`, `grid-neural-comparison-v3-summary.csv`,
  `grid-neural-comparison-v3-margins.csv`, and
  `grid-neural-comparison-v3-headline.png`: seed 42, CP 6, kept from the first run;
- `grid-neural-comparison-v3-seed-42-cp6*` and
  `grid-neural-comparison-v3-seed-42-cp48*`: seed 42, separated by cyclic prefix.
  The CP-6 files duplicate the first seed-42 run;
- `grid-neural-comparison-v3-seed-1042*` and
  `grid-neural-comparison-v3-seed-2042*`: the other two seeds, both cyclic prefixes;
- `grid-neural-comparison-v3-smoke*`: pipeline check only, not a scientific result.

Provenance and limits are in [`docs/results.md`](../docs/results.md).
