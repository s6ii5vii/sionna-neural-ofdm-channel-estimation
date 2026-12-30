import copy
from pathlib import Path

import numpy as np
import pytest

from channel_estimation import ood
from channel_estimation.baselines import (
    estimate_channel_covariance,
    learned_grid_lmmse_estimate,
)
from channel_estimation.config import ConfigError, load_config, validate_config

V2_CONFIG = (
    Path(__file__).parents[1] / "experiments/grid-neural-comparison-v2/config.yaml"
)


def smooth_grids(count, rng, shape=(4, 6)):
    """Low-rank correlated grids, so pilots carry information about the rest."""
    basis = rng.normal(size=(3, *shape)) + 1j * rng.normal(size=(3, *shape))
    gains = rng.normal(size=(count, 3)) + 1j * rng.normal(size=(count, 3))
    return np.einsum("bk,kst->bst", gains, basis)


def pilot_mask():
    mask = np.zeros((4, 6), dtype=bool)
    mask[1, ::2] = True
    mask[3, ::2] = True
    return mask


def test_learned_lmmse_recovers_full_grid_at_negligible_noise():
    grids = smooth_grids(300, np.random.default_rng(0))
    covariance = estimate_channel_covariance(grids[:200].reshape(200, -1))
    # non-pilot values must be ignored, so corrupt them.
    observed = np.where(pilot_mask(), grids[200:], 1e6)
    estimate = learned_grid_lmmse_estimate(observed, covariance, pilot_mask(), 1e-9)
    np.testing.assert_allclose(estimate, grids[200:], atol=1e-3)


def test_learned_lmmse_matches_the_explicit_formula():
    rng = np.random.default_rng(1)
    grids = smooth_grids(50, rng)
    r = estimate_channel_covariance(grids.reshape(50, -1))
    p = pilot_mask().ravel()
    weight = r[:, p] @ np.linalg.inv(r[np.ix_(p, p)] + 0.3 * np.eye(p.sum()))
    expected = np.stack([weight @ g.ravel()[p] for g in grids]).reshape(grids.shape)
    np.testing.assert_allclose(
        learned_grid_lmmse_estimate(grids, r, pilot_mask(), 0.3), expected
    )


def test_learned_lmmse_rejects_mismatched_covariance():
    with pytest.raises(ValueError, match="flattened grid"):
        learned_grid_lmmse_estimate(
            np.zeros((2, 4, 6), dtype=complex), np.eye(3), pilot_mask(), 0.1
        )


def test_ood_configs_share_checkpoint_and_only_change_the_channel():
    config = load_config(V2_CONFIG)
    before = copy.deepcopy(config)
    shifted = ood.build_ood_configs(config)
    assert config == before
    assert shifted["in-distribution"]["experiment"] == config["experiment"]
    assert shifted["delay-1000ns"]["experiment"]["delay-spread-ns"] == 1000
    for item in shifted.values():
        assert item["training"] == config["training"]
        assert item["neural"] == config["neural"]


@pytest.mark.parametrize(
    "conditions",
    [{}, {"bad": {"num-subcarriers": 72}}, {"bad": {"channel-model": "nope"}}],
)
def test_config_rejects_bad_ood_conditions(conditions):
    config = load_config(V2_CONFIG)
    config["ood"] = {"conditions": conditions}
    with pytest.raises(ConfigError, match="ood"):
        validate_config(config)


def test_config_rejects_learned_lmmse_without_training_data():
    config = load_config(V2_CONFIG)
    for key in ("training", "neural", "ood"):
        del config[key]
    with pytest.raises(ConfigError, match="lmmse-learned"):
        validate_config(config)


def test_ood_seed_trains_once_and_scores_every_condition(monkeypatch, tmp_path):
    config = load_config(V2_CONFIG)
    config["output"] = {"tables-dir": str(tmp_path), "figures-dir": str(tmp_path)}
    trained = []
    monkeypatch.setattr(ood, "train_model", trained.append)
    monkeypatch.setattr(
        ood,
        "evaluate_grid_baselines",
        lambda cfg: [
            {"estimator": name, "snr-db": 0.0, "nmse": nmse, "num-samples": 1}
            for name, nmse in (("ls-lin", 1.0), ("lmmse-learned", 0.4), ("neural-cnn", 0.5))
        ],
    )
    rows = ood.run_ood_seed(config, 42)
    assert len(trained) == 1
    assert {row["condition"] for row in rows} == set(config["ood"]["conditions"])
    outputs = ood.write_ood_outputs(config, rows)
    assert all(path.is_file() for path in outputs.values())
    assert "lmmse-learned" in outputs["margins-table"].read_text()
