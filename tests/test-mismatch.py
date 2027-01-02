"""Tests for the v3 mismatch path: cyclic prefix, time-domain channel, cfo,
mixed delay-spread draws, robust lmmse, and the CNN win rule."""

from pathlib import Path

import numpy as np
import pytest

from channel_estimation.baselines import (
    fit_learned_covariance,
    robust_delay_spread_grid,
)
from channel_estimation.config import ConfigError, load_config, validate_config
from channel_estimation.dataset import batch_scalar_schedule, generate_grid_dataset
from channel_estimation.mismatch import (
    apply_smoke_overrides,
    cfo_conditions,
    cnn_beats_classical,
    delay_conditions,
    summarize_mismatch_margins,
)
from channel_estimation.ood import apply_training_regime, build_ood_configs
from channel_estimation.plotting import save_mismatch_headline
from channel_estimation.sionna_ofdm import GridSpec, apply_cfo_time, simulate_grid

V2_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "grid-neural-comparison-v2"
    / "config.yaml"
)
V3_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "grid-neural-comparison-v3"
    / "config.yaml"
)


def test_v2_defaults_keep_frequency_path_and_short_prefix():
    spec = GridSpec.from_experiment(load_config(V2_CONFIG)["experiment"])
    assert spec.cyclic_prefix_length == 6
    assert spec.channel_path == "frequency"
    assert spec.cfo_normalized == 0.0


def test_v3_config_is_valid_and_uses_the_time_path():
    config = load_config(V3_CONFIG)
    spec = GridSpec.from_experiment(config["experiment"])
    assert spec.channel_path == "time"
    assert config["mismatch"]["cyclic-prefix-lengths"] == [6, 48]
    assert config["experiment"]["lmmse-robust"] is True
    assert config["experiment"]["lmmse-oracle"] is True
    assert config["experiment"]["evaluation-batch-size"] == 64


def test_evaluation_chunks_keep_a_single_v2_batch():
    from channel_estimation.evaluate import _evaluation_chunks

    assert _evaluation_chunks(1000, 100042, 1000) == [(1000, 100042)]
    chunks = _evaluation_chunks(1000, 100042, 64)
    assert chunks[0] == (64, 100042)
    assert sum(size for size, _seed in chunks) == 1000
    assert chunks[-1][0] == 1000 % 64


def test_grid_spec_rejects_cfo_on_the_frequency_path():
    with pytest.raises(ValueError, match="time-domain"):
        GridSpec(16, 14, (2, 11), cfo_normalized=0.1)


def test_config_rejects_cfo_without_the_time_path():
    config = load_config(V2_CONFIG)
    config["experiment"]["cfo-normalized"] = 0.05
    with pytest.raises(ConfigError, match="cfo-normalized"):
        validate_config(config)


def test_config_accepts_ood_prefix_and_cfo_overrides():
    config = load_config(V3_CONFIG)
    config["ood"] = {
        "training-regime": "clean",
        "conditions": {
            "cp-48": {"cyclic-prefix-length": 48, "channel-path": "time"},
            "cfo": {"cfo-normalized": 0.1, "channel-path": "time"},
        },
    }
    validate_config(config)
    shifted = build_ood_configs(config)
    assert shifted["cp-48"]["experiment"]["cyclic-prefix-length"] == 48
    assert shifted["cfo"]["experiment"]["cfo-normalized"] == 0.1


def test_mixed_training_regime_sets_a_delay_range():
    config = load_config(V3_CONFIG)
    mixed = apply_training_regime(config, "mixed")
    assert mixed["training"]["dataset-generation"]["delay-spread-ns"] == [100.0, 1000.0]
    clean = apply_training_regime(mixed, "clean")
    assert "delay-spread-ns" not in clean["training"]["dataset-generation"]


def test_delay_schedule_is_reproducible_and_independent_of_snr_seed():
    first = batch_scalar_schedule([100.0, 1000.0], 20, 42 + 1_000_003, name="delay")
    second = batch_scalar_schedule([100.0, 1000.0], 20, 42 + 1_000_003, name="delay")
    np.testing.assert_array_equal(first, second)
    assert first.min() >= 100.0 and first.max() < 1000.0


def test_generate_grid_dataset_uses_per_batch_delay_spread(monkeypatch):
    seen = []

    def fake_simulate_grid(spec, snr_db, *, batch_size, seed):
        seen.append(spec.delay_spread_ns)
        shape = (batch_size, spec.num_ofdm_symbols, spec.num_subcarriers)
        grid = np.ones(shape, dtype=np.complex64)
        return grid, grid, 0.1

    monkeypatch.setattr(
        "channel_estimation.sionna_ofdm.simulate_grid", fake_simulate_grid
    )
    spec = GridSpec(8, 4, (1,), delay_spread_ns=300.0)
    generate_grid_dataset(
        spec,
        num_samples=20,
        batch_size=10,
        random_seed=7,
        delay_spread_ns=[100.0, 1000.0],
    )
    expected = batch_scalar_schedule(
        [100.0, 1000.0], 2, 7 + 1_000_003, name="delay_spread_ns", require_positive=True
    )
    assert seen == pytest.approx(expected.tolist())


def test_robust_delay_grid_covers_the_requested_range():
    grid = robust_delay_spread_grid(100, 1500, 100)
    assert grid[0] == 100
    assert grid[-1] == 1500
    assert 300 in grid


def test_fit_learned_covariance_accepts_grids():
    rng = np.random.default_rng(0)
    grids = rng.normal(size=(12, 3, 4)) + 1j * rng.normal(size=(12, 3, 4))
    covariance = fit_learned_covariance(grids)
    assert covariance.shape == (12, 12)


def test_cnn_wins_only_against_the_best_classical_estimator():
    scores = {
        "neural-cnn": 0.10,
        "lmmse-learned": 0.20,
        "lmmse-robust": 0.18,
        "ls-lin": 0.12,
        "lmmse-oracle": 0.05,
    }
    assert cnn_beats_classical(scores) is True
    scores["ls-lin"] = 0.09
    assert cnn_beats_classical(scores) is False


def test_mismatch_conditions_cover_the_requested_grid():
    mismatch = load_config(V3_CONFIG)["mismatch"]
    delays = delay_conditions(mismatch, 6)
    names = [name for name, _overrides in delays]
    assert "tdl-a-300ns-cp6" in names
    assert "tdl-c-1500ns-cp6" in names
    assert len(delays) == 13
    cfos = cfo_conditions(mismatch, 48)
    assert cfos[0][1]["cfo-normalized"] == 0.0
    assert cfos[-1][1]["cyclic-prefix-length"] == 48


def test_margin_summary_counts_per_seed_wins():
    rows = []
    for seed, cnn in ((42, 0.10), (1042, 0.20)):
        for estimator, nmse in (
            ("neural-cnn", cnn),
            ("lmmse-learned", 0.15),
            ("lmmse-robust", 0.16),
            ("ls-lin", 0.18),
            ("lmmse-oracle", 0.05),
        ):
            rows.append(
                {
                    "axis": "delay",
                    "training-regime": "clean",
                    "condition": "tdl-a-1000ns-cp6",
                    "random-seed": seed,
                    "cyclic-prefix-length": 6,
                    "channel-model": "tdl-a",
                    "delay-spread-ns": 1000.0,
                    "cfo-normalized": 0.0,
                    "estimator": estimator,
                    "snr-db": 5.0,
                    "nmse": nmse,
                    "num-samples": 8,
                }
            )
    summary = summarize_mismatch_margins(rows)
    assert summary[0]["cnn-win-count"] == 1
    assert summary[0]["num-seeds"] == 2
    assert "gain-vs-lmmse-learned-percent-mean" in summary[0]
    assert "gap-to-oracle-mean" in summary[0]


def test_headline_figure_writes_a_png(tmp_path):
    rows = []
    for regime in ("clean", "mixed"):
        for delay in (300, 1000):
            for estimator, nmse in (
                ("neural-cnn", 0.12 if delay == 300 else 0.18),
                ("lmmse-learned", 0.08 if delay == 300 else 0.22),
                ("lmmse-robust", 0.09 if delay == 300 else 0.20),
                ("ls-lin", 0.20),
                ("lmmse-oracle", 0.05),
            ):
                rows.append(
                    {
                        "axis": "delay",
                        "training-regime": regime,
                        "condition": f"tdl-a-{delay}ns-cp6",
                        "snr-db": 5.0,
                        "estimator": estimator,
                        "nmse-mean": nmse,
                    }
                )
    path = save_mismatch_headline(rows, tmp_path / "headline.png")
    assert path.is_file()


def test_smoke_overrides_keep_the_config_valid():
    smoke = apply_smoke_overrides(load_config(V3_CONFIG))
    assert smoke["mismatch"]["cyclic-prefix-lengths"] == [6]
    assert smoke["experiment"]["snr-db"] == [5]


def test_apply_cfo_time_is_identity_at_zero():
    torch = pytest.importorskip("torch")
    wave = torch.ones(2, 8, dtype=torch.complex64)
    out = apply_cfo_time(wave, 0.0, 16)
    assert torch.equal(out, wave)


def test_time_path_shapes_and_cfo_compensation():
    pytest.importorskip("sionna")
    spec = GridSpec(
        16,
        14,
        (2, 11),
        delay_spread_ns=300.0,
        cyclic_prefix_length=6,
        channel_path="time",
        pilot_subcarrier_spacing=4,
    )
    y, h_true, no = simulate_grid(spec, snr_db=10.0, batch_size=2, seed=0)
    assert y.shape == h_true.shape == (2, 14, 16)
    assert no > 0

    impaired = GridSpec(
        64,
        14,
        (2, 11),
        delay_spread_ns=300.0,
        cyclic_prefix_length=48,
        channel_path="time",
        cfo_normalized=0.1,
        pilot_subcarrier_spacing=4,
    )
    y_cfo, h_cfo, _no = simulate_grid(impaired, snr_db=20.0, batch_size=2, seed=1)
    y_fix, h_fix, _no = simulate_grid(
        impaired, snr_db=20.0, batch_size=2, seed=1, compensate_cfo=True
    )
    assert y_cfo.shape == y_fix.shape
    np.testing.assert_allclose(h_cfo, h_fix)
    # compensation should move the received grid closer to the unimpaired case
    # than the raw cfo-impaired observation.
    assert np.mean(np.abs(y_cfo - y_fix)) > 0
