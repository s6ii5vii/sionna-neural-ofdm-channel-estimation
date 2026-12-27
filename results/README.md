# Results

Experiment runners save plots to `results/figures/` and machine-readable tables
to `results/tables/`.

Generated results should be reproducible from a committed configuration and
experiment script. Avoid committing large sweeps, model checkpoints, or
intermediate arrays. Small, meaningful tables or figures may be committed later
when they support a reviewed report and their provenance is documented.

Committed neural results over three seeds:

- `grid-neural-comparison-v2-sweep*`: trained and tested on the same TDL profile;
- `grid-neural-comparison-v2-ood*`: tested on unseen channels without retraining;
- `grid-neural-comparison-v2-ablation*`: training-set and CNN size varied;
- `grid-neural-comparison-v2-latency.csv`: single-thread CPU cost (one timing run,
  not seed-averaged).

Provenance and limits are
in [`docs/current-status.md`](../docs/current-status.md).
