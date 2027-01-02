"""Tests for the v4 hybrid residual estimator and win rule."""

from pathlib import Path

import numpy as np
import pytest

from channel_estimation.config import load_config
from channel_estimation.hybrid import (
    hybrid_beats_classical,
    load_v3_cnn_lookup,
    summarize_hybrid_margins,
)
from channel_estimation.models import build_hybrid_estimator, count_parameters
from channel_estimation.plotting import save_hybrid_headline

V4_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "grid-neural-comparison-v4"
    / "config.yaml"
)


def test_v4_config_is_valid():
    config = load_config(V4_CONFIG)
    assert config["experiment"]["name"] == "grid-neural-comparison-v4"
    assert config["mismatch"]["seeds"] == [42, 1042, 2042]
    assert config["training"]["hybrid-dataset-path"].endswith("hybrid-dataset.npz")


def test_hybrid_starts_at_robust_lmmse():
    torch = pytest.importorskip("torch")
    model = build_hybrid_estimator(4, 8, filters=4, num_layers=2, dilations=(1, 2))
    robust = torch.randn((2, 4, 8, 2))
    ls_grid = torch.randn((2, 4, 8, 2))
    snr = torch.tensor([5.0, 10.0])
    torch.testing.assert_close(model(robust, ls_grid, snr), robust)
    assert count_parameters(model) < 50_000


def test_hybrid_wins_only_against_the_best_classical_estimator():
    scores = {
        "neural-hybrid": 0.10,
        "lmmse-learned": 0.20,
        "lmmse-robust": 0.12,
        "ls-lin": 0.18,
    }
    assert hybrid_beats_classical(scores) is True
    scores["lmmse-robust"] = 0.09
    assert hybrid_beats_classical(scores) is False


def test_cfo_points_are_not_counted_as_wins():
    rows = []
    for estimator, nmse in (
        ("neural-hybrid", 0.10),
        ("lmmse-learned", 0.20),
        ("lmmse-robust", 0.18),
        ("ls-lin", 0.30),
        ("lmmse-oracle", 0.05),
    ):
        rows.append(
            {
                "axis": "cfo",
                "training-regime": "clean",
                "condition": "cfo-0p1-cp6",
                "random-seed": 42,
                "cyclic-prefix-length": 6,
                "channel-model": "tdl-a",
                "delay-spread-ns": 300.0,
                "cfo-normalized": 0.1,
                "estimator": estimator,
                "snr-db": 5.0,
                "nmse": nmse,
                "num-samples": 8,
            }
        )
    summary = summarize_hybrid_margins(rows)
    assert summary[0]["hybrid-win-count"] == 0
    assert summary[0]["counted-as-win"] == 0


def test_delay_win_is_counted():
    rows = []
    for estimator, nmse in (
        ("neural-hybrid", 0.10),
        ("lmmse-learned", 0.20),
        ("lmmse-robust", 0.18),
        ("ls-lin", 0.30),
        ("lmmse-oracle", 0.05),
        ("neural-cnn-v3", 0.16),
    ):
        rows.append(
            {
                "axis": "delay",
                "training-regime": "clean",
                "condition": "tdl-a-400ns-cp6",
                "random-seed": 42,
                "cyclic-prefix-length": 6,
                "channel-model": "tdl-a",
                "delay-spread-ns": 400.0,
                "cfo-normalized": 0.0,
                "estimator": estimator,
                "snr-db": 5.0,
                "nmse": nmse,
                "num-samples": 8,
            }
        )
    summary = summarize_hybrid_margins(rows)
    assert summary[0]["hybrid-win-count"] == 1
    assert "gain-vs-neural-cnn-v3-percent-mean" in summary[0]


def test_v3_cnn_lookup_reads_released_tables():
    lookup = load_v3_cnn_lookup(load_config(V4_CONFIG))
    assert lookup
    assert (42, "clean", "tdl-a-300ns-cp6", 5.0) in lookup


def test_hybrid_headline_writes_a_png(tmp_path):
    rows = []
    for regime in ("clean", "mixed"):
        for delay in (300, 1000):
            for estimator, nmse in (
                ("neural-hybrid", 0.11),
                ("neural-cnn-v3", 0.13),
                ("lmmse-learned", 0.12),
                ("lmmse-robust", 0.10),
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
    path = save_hybrid_headline(rows, tmp_path / "hybrid-headline.png")
    assert path.is_file()
