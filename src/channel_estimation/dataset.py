"""Dataset loading, validation, splitting, and generation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from .sionna_ofdm import GridSpec

EXPECTED_SPLIT_KEYS = (
    "x_train",
    "y_train",
    "x_val",
    "y_val",
    "x_test",
    "y_test",
)
DATASET_METADATA_KEY = "metadata_json"


def _grid_generator_code_hash() -> str:
    digest = hashlib.sha256()
    for name in ("dataset.py", "sionna_ofdm.py", "baselines.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def grid_dataset_metadata(config: Mapping[str, object]) -> dict[str, object]:
    """Return reproducibility metadata for a configured grid dataset."""
    experiment = dict(config["experiment"])  # type: ignore[arg-type]
    training = dict(config["training"])  # type: ignore[arg-type]
    generation = dict(training["dataset-generation"])
    payload = {
        "schema-version": 1,
        "generator-code-hash": _grid_generator_code_hash(),
        "experiment": {
            key: experiment.get(key)
            for key in (
                "num-subcarriers",
                "num-ofdm-symbols",
                "pilot-ofdm-symbol-indices",
                "channel-model",
                "delay-spread-ns",
                "max-doppler-hz",
                "pilot-subcarrier-spacing",
            )
        },
        "generation": generation,
    }
    # optional v3 keys are recorded only when the config sets them, so a v2
    # dataset fingerprint stays the same unless the generator code itself changed.
    extras = {
        key: experiment[key]
        for key in ("cyclic-prefix-length", "channel-path", "cfo-normalized")
        if key in experiment
    }
    if extras:
        payload["experiment"].update(extras)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["fingerprint"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def dataset_metadata(dataset: Mapping[str, ArrayLike]) -> dict[str, object] | None:
    """Decode optional JSON metadata stored in an NPZ dataset."""
    value = dataset.get(DATASET_METADATA_KEY)
    if value is None:
        return None
    try:
        return json.loads(str(np.asarray(value).item()))
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Dataset metadata is not valid JSON.") from exc


def load_npz_dataset(
    path: str | Path,
    *,
    required_keys: tuple[str, ...] | None = EXPECTED_SPLIT_KEYS,
) -> dict[str, NDArray[np.generic]]:
    """Load an NPZ dataset into memory and optionally validate required keys."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    with np.load(dataset_path, allow_pickle=False) as archive:
        if required_keys:
            missing = sorted(set(required_keys) - set(archive.files))
            if missing:
                raise KeyError(f"Dataset is missing required arrays: {missing}")
        dataset = {key: archive[key] for key in archive.files}

    if required_keys == EXPECTED_SPLIT_KEYS:
        validate_split_dataset(dataset)
    return dataset


def validate_split_dataset(dataset: Mapping[str, ArrayLike]) -> None:
    """Validate shapes for the standard train, validation, and test arrays.

    every array must be an ofdm resource grid shaped ``(samples, ofdm-symbols,
    subcarriers, 2)`` with the same grid size in all splits.
    """
    expected_feature_shape: tuple[int, ...] | None = None
    for split, label in (
        ("train", "training"),
        ("val", "validation"),
        ("test", "test"),
    ):
        inputs = np.asarray(dataset[f"x_{split}"])
        targets = np.asarray(dataset[f"y_{split}"])
        if inputs.shape != targets.shape:
            raise ValueError(f"Input and target shapes differ for the {label} split.")
        if inputs.ndim != 4 or inputs.shape[-1] != 2:
            raise ValueError(
                f"The {label} split must be an ofdm grid ending in a real/imaginary "
                "axis of length 2."
            )
        if inputs.shape[0] == 0:
            raise ValueError(f"The {label} split must not be empty.")
        if not np.issubdtype(inputs.dtype, np.number) or not np.issubdtype(
            targets.dtype, np.number
        ):
            raise ValueError(f"The {label} split must contain numeric arrays.")

        feature_shape = inputs.shape[1:]
        if expected_feature_shape is None:
            expected_feature_shape = feature_shape
        elif feature_shape != expected_feature_shape:
            raise ValueError("All dataset splits must use the same grid dimensions.")


def complex_to_features(values: ArrayLike) -> NDArray[np.floating]:
    """Represent complex values with a final real/imaginary feature axis."""
    array = np.asarray(values)
    if not np.iscomplexobj(array):
        raise ValueError("complex_to_features expects a complex-valued array.")
    return np.stack((array.real, array.imag), axis=-1)


def features_to_complex(values: ArrayLike) -> NDArray[np.complexfloating]:
    """Convert a final ``[..., 2]`` real/imaginary axis to complex values."""
    array = np.asarray(values)
    if array.shape[-1:] != (2,):
        raise ValueError("Expected a final feature axis of length 2.")
    return array[..., 0] + 1j * array[..., 1]


def split_dataset(
    inputs: ArrayLike,
    targets: ArrayLike,
    *,
    train_fraction: float = 0.7,
    validation_fraction: float = 0.15,
) -> dict[str, NDArray[np.generic]]:
    """Split aligned arrays deterministically without shuffling."""
    x = np.asarray(inputs)
    y = np.asarray(targets)
    if len(x) != len(y):
        raise ValueError("inputs and targets must contain the same sample count.")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be in (0, 1).")
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1).")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must leave a test split.")

    train_end = int(len(x) * train_fraction)
    validation_end = train_end + int(len(x) * validation_fraction)
    if train_end == 0 or validation_end == train_end or validation_end == len(x):
        raise ValueError(
            "Split fractions must produce non-empty train, validation, and test sets."
        )
    return {
        "x_train": x[:train_end],
        "y_train": y[:train_end],
        "x_val": x[train_end:validation_end],
        "y_val": y[train_end:validation_end],
        "x_test": x[validation_end:],
        "y_test": y[validation_end:],
    }


def batch_scalar_schedule(
    value: float | tuple[float, float] | list[float],
    num_batches: int,
    random_seed: int,
    *,
    name: str = "value",
    require_positive: bool = False,
) -> NDArray[np.float64]:
    """Return one scalar per generated batch.

    a single number is repeated. a ``[low, high]`` pair draws one value per
    batch uniformly from that range. the draw uses its own generator seeded by
    ``random_seed`` and is therefore reproducible.
    """
    if num_batches <= 0:
        raise ValueError("num_batches must be positive.")
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"A {name} range must be a [low, high] pair.")
        low, high = float(value[0]), float(value[1])
        if not (np.isfinite(low) and np.isfinite(high)) or low >= high:
            raise ValueError(f"A {name} range must be finite with low < high.")
        if require_positive and low <= 0:
            raise ValueError(f"A {name} range must be positive.")
        rng = np.random.default_rng(random_seed)
        return rng.uniform(low, high, size=num_batches)
    scalar = float(value)
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    if require_positive and scalar <= 0:
        raise ValueError(f"{name} must be positive.")
    return np.full(num_batches, scalar)


def batch_snr_schedule(
    snr_db: float | tuple[float, float] | list[float],
    num_batches: int,
    random_seed: int,
) -> NDArray[np.float64]:
    """Return the SNR (dB) used for each generated batch.

    a single number gives a fixed SNR. a ``[low, high]`` pair draws one SNR per
    batch uniformly from that range so a model can be trained across operating
    points instead of at one favorable SNR. the draw uses its own generator
    seeded by ``random_seed`` and is therefore reproducible.
    """
    if num_batches <= 0:
        raise ValueError("num_batches must be positive.")
    if isinstance(snr_db, (list, tuple)):
        if len(snr_db) != 2:
            raise ValueError("An SNR range must be a [low, high] pair.")
        low, high = float(snr_db[0]), float(snr_db[1])
        if not (np.isfinite(low) and np.isfinite(high)) or low >= high:
            raise ValueError("An SNR range must be finite with low < high.")
        rng = np.random.default_rng(random_seed)
        return rng.uniform(low, high, size=num_batches)
    value = float(snr_db)
    if not np.isfinite(value):
        raise ValueError("snr_db must be finite.")
    return np.full(num_batches, value)


def split_snr_values(
    snr_values: ArrayLike,
    *,
    train_fraction: float = 0.7,
    validation_fraction: float = 0.15,
) -> dict[str, NDArray[np.generic]]:
    """Split per-sample SNR values with the same boundaries as ``split_dataset``."""
    values = np.asarray(snr_values)
    train_end = int(len(values) * train_fraction)
    validation_end = train_end + int(len(values) * validation_fraction)
    return {
        "snr_db_train": values[:train_end],
        "snr_db_val": values[train_end:validation_end],
        "snr_db_test": values[validation_end:],
    }


def generate_grid_dataset(
    spec: "GridSpec",
    *,
    num_samples: int = 2000,
    snr_db: float | tuple[float, float] | list[float] = 10.0,
    random_seed: int = 42,
    batch_size: int = 256,
    input_source: str = "received",
    dtype: np.dtype = np.float32,
    delay_spread_ns: float | tuple[float, float] | list[float] | None = None,
    cfo_normalized: float | tuple[float, float] | list[float] | None = None,
) -> dict[str, NDArray[np.generic]]:
    """Generate a split dataset of ofdm resource grids using Sionna.

    each example is paired with the true frequency-domain channel over the full
    grid (target), both represented with a trailing real/imaginary axis.
    ``input_source`` selects the neural input: ``"received"`` uses the raw
    received resource grid, while ``"ls-nn"`` and ``"ls-lin"`` use pilot-aware
    least-squares interpolation as a denoising/refinement input. produces arrays shaped
    ``(samples, num-ofdm-symbols, num-subcarriers, 2)``.

    ``snr_db`` is either one value or a ``[low, high]`` range; with a range each
    batch is simulated at its own SNR (see ``batch_snr_schedule``). the SNR of
    every sample is stored as ``snr_db_train``/``snr_db_val``/``snr_db_test``.

    ``delay_spread_ns`` and ``cfo_normalized`` follow the same rule. when they
    are omitted, every batch uses the values already stored on ``spec``. delay
    and cfo draws use separate seeds so a fixed snr schedule stays unchanged.

    this requires the ml stack (Sionna 2.x, which uses PyTorch); ``sionna_ofdm``
    is imported lazily so the rest of the dataset utilities stay usable without
    it.
    """
    if num_samples <= 0 or batch_size <= 0:
        raise ValueError("num_samples and batch_size must be positive.")
    if input_source not in ("received", "ls-nn", "ls-lin"):
        raise ValueError("input_source must be 'received', 'ls-nn', or 'ls-lin'.")

    from dataclasses import replace

    from .sionna_ofdm import simulate_grid, simulate_grid_tensors, to_numpy

    num_batches = -(-num_samples // batch_size)
    snr_schedule = batch_snr_schedule(snr_db, num_batches, random_seed)
    delay_value = spec.delay_spread_ns if delay_spread_ns is None else delay_spread_ns
    cfo_value = spec.cfo_normalized if cfo_normalized is None else cfo_normalized
    delay_schedule = batch_scalar_schedule(
        delay_value,
        num_batches,
        random_seed + 1_000_003,
        name="delay_spread_ns",
        require_positive=True,
    )
    cfo_schedule = batch_scalar_schedule(
        cfo_value, num_batches, random_seed + 2_000_003, name="cfo_normalized"
    )

    received_batches: list[NDArray[np.complexfloating]] = []
    channel_batches: list[NDArray[np.complexfloating]] = []
    snr_batches: list[NDArray[np.floating]] = []
    collected = 0
    batch_index = 0
    while collected < num_samples:
        this_batch = min(batch_size, num_samples - collected)
        batch_snr = float(snr_schedule[batch_index])
        batch_spec = replace(
            spec,
            delay_spread_ns=float(delay_schedule[batch_index]),
            cfo_normalized=float(cfo_schedule[batch_index]),
        )
        if input_source == "received":
            received, channels, _no = simulate_grid(
                batch_spec,
                batch_snr,
                batch_size=this_batch,
                seed=random_seed + batch_index,
            )
        else:
            from .baselines import grid_ls_estimate

            y, h_freq, no, resource_grid = simulate_grid_tensors(
                batch_spec,
                batch_snr,
                batch_size=this_batch,
                seed=random_seed + batch_index,
            )
            interpolation = input_source.removeprefix("ls-")
            received = grid_ls_estimate(
                y, no, resource_grid, interpolation_type=interpolation
            ).reshape((this_batch, spec.num_ofdm_symbols, spec.num_subcarriers))
            channels = to_numpy(h_freq).reshape(
                (this_batch, spec.num_ofdm_symbols, spec.num_subcarriers)
            )
        received_batches.append(received)
        channel_batches.append(channels)
        snr_batches.append(np.full(this_batch, batch_snr, dtype=np.float32))
        collected += this_batch
        batch_index += 1

    observations = np.concatenate(received_batches, axis=0)
    channels = np.concatenate(channel_batches, axis=0)
    inputs = complex_to_features(observations).astype(dtype)
    targets = complex_to_features(channels).astype(dtype)
    dataset = split_dataset(inputs, targets)
    dataset.update(split_snr_values(np.concatenate(snr_batches)))
    return dataset


def save_npz_dataset(
    path: str | Path,
    dataset: Mapping[str, ArrayLike],
) -> Path:
    """Save dataset arrays to a compressed NPZ archive."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path, **{key: np.asarray(value) for key, value in dataset.items()}
    )
    return output_path
