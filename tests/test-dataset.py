from pathlib import Path

import numpy as np
import pytest

from channel_estimation.dataset import (
    DATASET_METADATA_KEY,
    EXPECTED_SPLIT_KEYS,
    dataset_metadata,
    generate_grid_dataset,
    load_npz_dataset,
    split_dataset,
)


def test_load_dataset_missing_path():
    with pytest.raises(FileNotFoundError, match="Dataset file not found"):
        load_npz_dataset(Path("does-not-exist.npz"))


def test_load_dataset_round_trip(tmp_path):
    path = tmp_path / "sample.npz"
    arrays = {key: np.zeros((2, 3, 5, 2), dtype=np.float32) for key in EXPECTED_SPLIT_KEYS}
    np.savez(path, **arrays)
    loaded = load_npz_dataset(path)
    assert set(loaded) == set(EXPECTED_SPLIT_KEYS)
    assert loaded["x_train"].shape == (2, 3, 5, 2)


def test_dataset_metadata_round_trip(tmp_path):
    path = tmp_path / "metadata.npz"
    arrays = {key: np.zeros((2, 3, 5, 2), dtype=np.float32) for key in EXPECTED_SPLIT_KEYS}
    arrays[DATASET_METADATA_KEY] = np.asarray('{"fingerprint": "abc"}')
    np.savez(path, **arrays)

    assert dataset_metadata(load_npz_dataset(path)) == {"fingerprint": "abc"}


def test_generate_grid_dataset_rejects_unknown_input_source():
    with pytest.raises(ValueError, match="input_source"):
        generate_grid_dataset(
            object(),
            num_samples=1,
            batch_size=1,
            input_source="pilots-only",
        )


def test_load_dataset_rejects_mismatched_split_shapes(tmp_path):
    path = tmp_path / "malformed.npz"
    arrays = {key: np.zeros((2, 3, 5, 2), dtype=np.float32) for key in EXPECTED_SPLIT_KEYS}
    arrays["y_val"] = np.zeros((2, 4, 5, 2), dtype=np.float32)
    np.savez(path, **arrays)

    with pytest.raises(ValueError, match="validation split"):
        load_npz_dataset(path)


def test_load_dataset_rejects_inconsistent_grid_dimensions(tmp_path):
    path = tmp_path / "inconsistent.npz"
    arrays = {key: np.zeros((2, 3, 5, 2), dtype=np.float32) for key in EXPECTED_SPLIT_KEYS}
    arrays["x_test"] = np.zeros((2, 4, 5, 2), dtype=np.float32)
    arrays["y_test"] = np.zeros((2, 4, 5, 2), dtype=np.float32)
    np.savez(path, **arrays)

    with pytest.raises(ValueError, match="same grid dimensions"):
        load_npz_dataset(path)


def test_split_dataset_rejects_empty_partition():
    values = np.zeros((3, 4, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="non-empty"):
        split_dataset(values, values)


def test_load_dataset_rejects_arrays_that_are_not_grids(tmp_path):
    path = tmp_path / "flat.npz"
    np.savez(path, **{key: np.zeros((2, 3, 2)) for key in EXPECTED_SPLIT_KEYS})
    with pytest.raises(ValueError, match="ofdm grid"):
        load_npz_dataset(path)
