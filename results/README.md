# Results

Experiment runners save plots to `results/figures/` and machine-readable tables
to `results/tables/`.

Generated results should be reproducible from a committed configuration and
experiment script. Avoid committing large sweeps, model checkpoints, or
intermediate arrays. Small, meaningful tables or figures may be committed later
when they support a reviewed report and their provenance is documented.

Committed neural results: `grid-neural-comparison-v2-ood*` (three tables and one figure), the
three-seed test on unseen channels without retraining. Provenance and limits are
in [`docs/current-status.md`](../docs/current-status.md).
