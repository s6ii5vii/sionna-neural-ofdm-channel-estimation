import json
from pathlib import Path

import numpy as np
import pytest

from channel_estimation import ablation
from channel_estimation.config import ConfigError, load_config, validate_config
from channel_estimation.dataset import load_npz_dataset, save_npz_dataset

V2_CONFIG = (
    Path(__file__).parents[1] / "experiments/grid-neural-comparison-v2/config.yaml"
)


def fake_dataset(train=100, held_out=20):
    data = {}
    for split, count in (("train", train), ("val", held_out), ("test", held_out)):
        values = np.arange(count, dtype=np.float32)
        grids = np.broadcast_to(values[:, None, None, None], (count, 2, 3, 2))
        data[f"x_{split}"], data[f"y_{split}"] = grids, grids + 0.5
        data[f"snr_db_{split}"] = values
    return data


def test_subsets_are_nested_aligned_and_full_size_is_unchanged():
    data = fake_dataset()
    small = ablation.subset_dataset(data, 10, seed=1)
    large = ablation.subset_dataset(data, 50, seed=1)
    assert [len(small[f"x_{s}"]) for s in ("train", "val", "test")] == [10, 2, 20]
    assert set(small["snr_db_train"]) < set(large["snr_db_train"])
    np.testing.assert_array_equal(small["x_train"][:, 0, 0, 0], small["snr_db_train"])
    np.testing.assert_array_equal(small["y_train"], small["x_train"] + 0.5)
    full = ablation.subset_dataset(data, 100, seed=1)
    for key, value in data.items():
        np.testing.assert_array_equal(full[key], value)


@pytest.mark.parametrize("size", [0, 101])
def test_subset_rejects_bad_sizes(size):
    with pytest.raises(ValueError, match="num_train"):
        ablation.subset_dataset(fake_dataset(), size, seed=1)


def test_points_vary_one_axis_and_train_the_shared_point_once():
    points = ablation.build_ablation_points(load_config(V2_CONFIG))
    assert len(points) == len(set(points)) == 8
    assert (5600, 32) in points and (50, 32) in points and (5600, 64) in points
    assert (50, 64) not in points


def test_default_seeds_give_independent_training_channels():
    generation = load_config(V2_CONFIG)["training"]["dataset-generation"]
    batches = -(-generation["num-samples"] // generation["batch-size"])
    seeds = sorted(ablation.DEFAULT_ABLATION_SEEDS)
    assert min(b - a for a, b in zip(seeds, seeds[1:])) > batches


@pytest.mark.parametrize(
    "block", [{}, {"filters": [8]}, {"filters": [8, 8], "train-samples": [5]}]
)
def test_config_rejects_bad_ablation(block):
    config = load_config(V2_CONFIG)
    config["ablation"] = block
    with pytest.raises(ConfigError, match="ablation"):
        validate_config(config)


def test_points_keep_the_step_budget_and_write_outputs(monkeypatch, tmp_path):
    base = load_config(V2_CONFIG)
    base["output"] = {"tables-dir": str(tmp_path), "figures-dir": str(tmp_path)}
    base["ablation"] = {"train-samples": [32, 128], "filters": [8, 32]}
    config = ablation.seed_config(base, 42)
    # absolute paths keep the test's files out of the repository.
    monkeypatch.setattr(ablation, "resolve_path", lambda _c, value: tmp_path / value)
    save_npz_dataset(tmp_path / config["training"]["dataset-path"], fake_dataset(128))
    seen = {}

    def fake_train(point):
        training = point["training"]
        size = len(load_npz_dataset(tmp_path / training["dataset-path"])["x_train"])
        seen[size, training["hidden-units"]] = training["epochs"]
        checkpoint = tmp_path / training["checkpoint-path"]
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        count = training["hidden-units"] * 100
        checkpoint.with_suffix(".report.json").write_text(
            json.dumps({"parameter-count": count})
        )
        return checkpoint

    def fake_evaluate(_config, *, sionna_lmmse):
        assert not sionna_lmmse
        return [
            {"estimator": name, "snr-db": 0.0, "nmse": 0.5, "num-samples": 1}
            for name in ("lmmse-learned", "neural-cnn")
        ]

    monkeypatch.setattr(ablation, "train_model", fake_train)
    monkeypatch.setattr(ablation, "evaluate_grid_baselines", fake_evaluate)
    rows = []
    for size, width in ablation.build_ablation_points(base):
        rows += ablation.run_ablation_point(
            config, seed=42, num_train=size, filters=width
        )
    # 30 epochs of 4 steps at full size, so 120 epochs of 1 step at 32 samples.
    assert seen == {(32, 32): 120, (128, 32): 30, (128, 8): 30}
    assert [p.name for p in (tmp_path / "data").iterdir()] == [
        Path(config["training"]["dataset-path"]).name
    ]
    outputs = ablation.write_ablation_outputs(base, rows)
    assert all(path.is_file() for path in outputs.values())
    summary = ablation.summarize_ablation_rows(base, rows)
    assert sum(r["ablation"] == "filters" for r in summary) == 4
    assert sum(r["ablation"] == "train-samples" for r in summary) == 4
