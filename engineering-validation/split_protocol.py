"""METR-LA chronological split lock and forecast-free archive verification."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import zipfile

import h5py
import numpy as np
from numpy.lib import format as npy_format


ROOT = Path(__file__).resolve().parents[1]
RAW_SHA256 = "64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05"
INPUT_OFFSETS = np.arange(-11, 1, dtype=np.int64)
TARGET_OFFSETS = np.arange(1, 13, dtype=np.int64)
STEPS_PER_DAY = 288
STEP_NS = 300_000_000_000


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def index_hash(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Origins:
    first: int
    stop: int  # Exclusive.

    def indices(self):
        return np.arange(self.first, self.stop, dtype=np.int64)

    def targets(self):
        return self.indices()[:, None] + TARGET_OFFSETS

    def trim(self, count):
        return Origins(self.first, self.stop - count)


def get_split_ranges(size):
    first = int(-INPUT_OFFSETS[0])
    stop = size - int(TARGET_OFFSETS[-1])
    count = stop - first
    train_stop = first + round(count * 0.7)
    val_stop = stop - round(count * 0.2)
    original = {"train": Origins(first, train_stop), "val": Origins(train_stop, val_stop),
                "test_boundary": Origins(val_stop, stop)}
    overlap = int(TARGET_OFFSETS[-1] - TARGET_OFFSETS[0])
    clean = {"train": original["train"].trim(overlap), "val": original["val"].trim(overlap),
             "test_boundary": original["test_boundary"]}
    return original, clean


def read_raw(path, sensor_ids):
    raw_hash = sha256_file(path)
    require(raw_hash == RAW_SHA256, "METR-LA source hash differs from this locked protocol")
    with h5py.File(path, "r") as archive:
        axis_ns = archive["df/axis1"][:]
        labels = tuple(value.decode("ascii") for value in archive["df/axis0"][:])
        values = archive["df/block0_values"]
        require(values.shape == (len(axis_ns), len(labels)), "raw speed and timestamp axes differ")
        _, clean = get_split_ranges(len(axis_ns))
        speed_stop = clean["test_boundary"].first + int(TARGET_OFFSETS[0])
        speed = values[:speed_stop]
    require(axis_ns.shape == (34_272,) and np.issubdtype(axis_ns.dtype, np.integer),
            "unexpected raw timestamp shape/type")
    require(np.all(np.diff(axis_ns) == STEP_NS), "raw timestamps are not a unique 5-minute grid")
    require(labels == tuple(sensor_ids) and len(set(labels)) == len(labels),
            "sensor order in raw data and road graph differs")
    return axis_ns, speed, raw_hash


def check_archive(path, origins, axis_ns, speed, batch_size=128):
    """Check archive windows against raw data before the reserved test targets."""
    with np.load(path, allow_pickle=False) as archive:
        for name, offsets in (("x_offsets", INPUT_OFFSETS), ("y_offsets", TARGET_OFFSETS)):
            require(np.array_equal(archive[name].ravel(), offsets), f"{path.name} {name} mismatch")
    time_of_day = np.remainder(axis_ns, STEPS_PER_DAY * STEP_NS) / (STEPS_PER_DAY * STEP_NS)
    origin_index = origins.indices()
    expected_shape = (len(origin_index), len(INPUT_OFFSETS), speed.shape[1], 2)
    quarantined = {}
    with zipfile.ZipFile(path) as archive:
        for name, offsets in (("x", INPUT_OFFSETS), ("y", TARGET_OFFSETS)):
            skipped = 0
            with archive.open(f"{name}.npy") as member:
                version = npy_format.read_magic(member)
                readers = {(1, 0): npy_format.read_array_header_1_0, (2, 0): npy_format.read_array_header_2_0}
                shape, fortran, dtype = readers[version](member)
                require(shape == expected_shape and not fortran and dtype.kind == "f",
                        f"{path.name} {name} has an unexpected layout")
                per_window = int(np.prod(shape[1:]))
                for start in range(0, shape[0], batch_size):
                    batch = origin_index[start:start + batch_size]
                    expected_indices = batch[:, None] + offsets
                    values = np.frombuffer(member.read(len(batch) * per_window * dtype.itemsize),
                                           dtype=dtype).reshape(len(batch), *shape[1:])
                    allowed = expected_indices < len(speed)
                    skipped += np.count_nonzero(~allowed)
                    require(np.array_equal(values[..., 0][allowed], speed[expected_indices[allowed]], equal_nan=True),
                            f"{path.name} {name} speed mismatch at batch starting {start}")
                    expected_times = np.broadcast_to(time_of_day[expected_indices, None], values[..., 1].shape)
                    require(np.array_equal(values[..., 1], expected_times),
                            f"{path.name} {name} clock feature mismatch at batch starting {start}")
                require(not member.read(1), f"{path.name} {name} has unexpected trailing data")
            quarantined[name] = int(skipped)
    return {"sha256": sha256_file(path), "verified_x_y_window_layouts": len(origin_index),
            "quarantined_speed_steps": quarantined}


def fit_train_scaler(speed, train):
    """Population mean/std weighted by every retained training input occurrence."""
    first = train.first + INPUT_OFFSETS[0]
    stop = train.stop + INPUT_OFFSETS[-1]
    speed = np.asarray(speed[first:stop], dtype=np.float64)
    weights = np.convolve(np.ones(len(train.indices()), dtype=np.int64),
                          np.ones(len(INPUT_OFFSETS), dtype=np.int64))
    require(np.isfinite(speed).all(), "nonfinite value in the scaler fitting inputs")
    count = int(weights.sum() * speed.shape[1])
    mean = (weights @ speed.sum(axis=1)) / count
    std = np.sqrt((weights @ np.square(speed - mean).sum(axis=1)) / count)
    require(np.isfinite(std) and std > 0, "invalid training scaler")
    return {"mean": float(mean), "std_population": float(std), "values_count": count,
            "first_input_index": int(first), "last_input_index": int(stop - 1), "includes_raw_zeros": True}


def verify_and_lock(root, sensor_ids):
    axis, speed, raw_hash = read_raw(root / "data/metr-la.h5", sensor_ids)
    original, clean = get_split_ranges(len(axis))
    raw_targets = {key: np.unique(axis[group.targets()]) for key, group in original.items()}
    targets = {key: np.unique(axis[group.targets()]) for key, group in clean.items()}
    require(all(group.targets().max() < len(speed) for key, group in clean.items() if key != "test_boundary"),
            "a retained training/validation target uses quarantined raw speeds")
    archive_checks = {
        key: check_archive(root / "data/METR-LA" / f"{key}.npz", original[key], axis, speed)
        for key in ("train", "val")
    }
    for left, right in (("train", "val"), ("val", "test_boundary"), ("train", "test_boundary")):
        require(targets[left][-1] < targets[right][0]
                and not np.intersect1d(targets[left], targets[right]).size, "target timestamps overlap")
    ranges = {}
    for key, origins in clean.items():
        indices = origins.indices()
        inputs = indices[:, None] + INPUT_OFFSETS
        verify_targets = origins.targets()
        require(np.all(axis[inputs] <= axis[indices, None])
                and np.all(axis[verify_targets] > axis[indices, None]), "noncausal window offsets")
        ranges[key] = {
            "origin_start_inclusive": origins.first, "origin_stop_exclusive": origins.stop,
            "windows": len(indices), "first_target_index": int(verify_targets.min()),
            "last_target_index": int(verify_targets.max()),
            "first_target_local_clock": str(np.datetime64(int(targets[key][0]), "ns")),
            "last_target_local_clock": str(np.datetime64(int(targets[key][-1]), "ns")),
            "origin_ids_sha256": index_hash(indices), "origin_unix_nanoseconds_sha256": index_hash(axis[indices]),
            "target_unix_nanoseconds_sha256": index_hash(targets[key]),
        }
    scaler = fit_train_scaler(speed, clean["train"])
    require(scaler["last_input_index"] < ranges["val"]["first_target_index"], "future scaler input")
    timestamp_intersections = {
        f"{left}_{right}": len(np.intersect1d(raw_targets[left], raw_targets[right]))
        for left, right in (("train", "val"), ("val", "test_boundary"))
    }
    return {
        "protocol": "METR-LA, keep downstream forecast origins; trim upstream target crossings",
        "raw_sha256": raw_hash, "raw_time_axis_sha256": index_hash(axis), "raw_time_zone": "unspecified",
        "sensor_order_sha256": hashlib.sha256("\n".join(sensor_ids).encode("ascii")).hexdigest(),
        "input_offsets": INPUT_OFFSETS.tolist(), "target_offsets": TARGET_OFFSETS.tolist(),
        "splits": ranges, "before_trim_target_overlaps": timestamp_intersections,
        "after_trim_target_overlaps": {
            f"{left}_{right}": len(np.intersect1d(targets[left], targets[right]))
            for left, right in (("train", "val"), ("val", "test_boundary"), ("train", "test_boundary"))
        },
        "scaler_train_inputs_only": scaler, "preexisting_archive_checks": archive_checks,
        "last_raw_speed_index_loaded_from_hdf": len(speed) - 1,
        "test_archive_opened": False,
    }
