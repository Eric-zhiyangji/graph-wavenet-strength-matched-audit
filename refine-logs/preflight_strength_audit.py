"""Read-only preflight for the local METR-LA data and tensor-only checkpoints."""
import argparse
from collections import OrderedDict
from datetime import datetime, timedelta
import hashlib
from importlib import import_module
import io
import json
from pathlib import Path
import pickle
import struct
import zipfile

import numpy as np

RANDOM_SEEDS = (2026121701, 2026121702, 2026121703, 2026121704, 2026121705)
RAW_METR_SHA256 = "64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def max_abs(values):
    return float(np.max(np.abs(values)))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def balance(kernel, reference, tolerance=1e-10, max_steps=10_000):
    """Match off-diagonal margins, then restore the original diagonal."""
    n = reference.shape[0]
    require(reference.shape == (n, n) and n > 1, "expected a square support")
    off = ~np.eye(n, dtype=bool)
    require(np.all(np.isfinite(reference)) and np.all(reference >= 0), "invalid reference")
    diagonal = reference.diagonal()
    residual = np.where(off, reference, 0.0)
    rows, columns = residual.sum(axis=1), residual.sum(axis=0)
    active = off & (rows[:, None] > 0) & (columns[None, :] > 0)
    matrix = np.where(active, kernel, 0.0).astype(np.float64)
    require(np.all(np.isfinite(matrix)) and np.all(matrix[active] > 0), "invalid active kernel")
    for step in range(1, max_steps + 1):
        for axis, margin in ((1, rows), (0, columns)):
            current = matrix.sum(axis=axis)
            require(np.all(current[margin > 0] > 0), "infeasible active margin")
            scale = np.divide(margin, current, out=np.ones_like(margin), where=current > 0)
            if axis == 1:
                matrix *= scale[:, None]
            else:
                matrix *= scale[None, :]
        error = max(max_abs(matrix.sum(axis=1) - rows), max_abs(matrix.sum(axis=0) - columns))
        if error <= tolerance:
            np.fill_diagonal(matrix, diagonal)
            return matrix, step
    raise ValueError(f"IPF did not converge in {max_steps} iterations (error={error})")


def permuted_rows(reference, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    kernel = np.zeros_like(reference)
    for row in range(len(reference)):
        off = np.arange(len(reference)) != row
        kernel[row, off] = rng.permutation(reference[row, off])
    return kernel


def rebuild_tensor(storage, offset, shape, stride, requires_grad, hooks):
    del requires_grad, hooks
    return np.ndarray(
        shape=shape, dtype=storage.dtype, buffer=storage,
        offset=offset * storage.itemsize,
        strides=tuple(step * storage.itemsize for step in stride),
    )


class StateReader(pickle.Unpickler):
    """Restricted reader for the tensor ZIP format used by the local files."""

    def __init__(self, archive, prefix):
        super().__init__(io.BytesIO(archive.read(prefix + "data.pkl")))
        self.archive = archive
        self.prefix = prefix
        byteorder = archive.read(prefix + "byteorder")
        require(byteorder in (b"little", b"big"), "unsupported checkpoint byte order")
        self.endian = "<" if byteorder == b"little" else ">"
        self.locations = set()

    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch._utils", "_rebuild_tensor_v2"): rebuild_tensor,
            ("torch", "FloatStorage"): "f4",
            ("torch", "LongStorage"): "i8",
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"unsupported checkpoint global {module}.{name}")
        return allowed[module, name]

    def persistent_load(self, identifier):
        kind, storage_type, key, location, size = identifier
        require(kind == "storage" and key.isdecimal(), "invalid storage ID")
        self.locations.add(location)
        contents = self.archive.read(self.prefix + "data/" + key)
        array = np.frombuffer(contents, dtype=self.endian + storage_type)
        require(array.size == size, "storage size mismatch")
        return array


def read_state(path):
    with zipfile.ZipFile(path) as archive:
        prefix, = [name.removesuffix("data.pkl") for name in archive.namelist()
                    if name.endswith("/data.pkl")]
        reader = StateReader(archive, prefix)
        state = reader.load()
        require(isinstance(state, OrderedDict) and
                all(isinstance(value, np.ndarray) for value in state.values()), "expected tensor state_dict")
        return state, sorted(reader.locations)


class RoadReader(pickle.Unpickler):
    """Restricted reader for the checked-in NumPy adjacency pickle."""

    def find_class(self, module, name):
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            return getattr(import_module(module), name)
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        raise pickle.UnpicklingError(f"unsupported adjacency global {module}.{name}")


def read_road_data(root):
    with (root / "data/sensor_graph/adj_mx.pkl").open("rb") as stream:
        ids, index, weights = RoadReader(stream, encoding="latin1").load()
    require(all(index[sensor] == position for position, sensor in enumerate(ids)), "road index mismatch")
    roads = (weights > 0) | (weights.T > 0)
    np.fill_diagonal(roads, False)
    return ids, roads


def compare(reference, candidate, roads):
    off = ~np.eye(len(reference), dtype=bool)
    a, b = np.where(off, reference, 0.0), np.where(off, candidate, 0.0)
    a_norm = np.linalg.norm(a)
    top_a = np.argsort(-np.where(off, reference, -np.inf), axis=1, kind="stable")[:, :5]
    top_b = np.argsort(-np.where(off, candidate, -np.inf), axis=1, kind="stable")[:, :5]
    row_sums = b.sum(axis=1, keepdims=True)
    p = np.divide(b, row_sums, out=np.zeros_like(b), where=row_sums > 0)
    positive = p > 0
    entropy = -np.sum(p[positive] * np.log(p[positive])) / len(reference)
    return {
        "row_error": max_abs(candidate.sum(axis=1) - reference.sum(axis=1)),
        "column_error": max_abs(candidate.sum(axis=0) - reference.sum(axis=0)),
        "diagonal_error": max_abs(candidate.diagonal() - reference.diagonal()),
        "min": float(candidate.min()),
        "max": float(candidate.max()),
        "total": float(candidate.sum()),
        "row_sum_range": [float(candidate.sum(axis=1).min()), float(candidate.sum(axis=1).max())],
        "column_sum_range": [float(candidate.sum(axis=0).min()), float(candidate.sum(axis=0).max())],
        "diagonal_range": [float(candidate.diagonal().min()), float(candidate.diagonal().max())],
        "frobenius_off_relative": float(np.linalg.norm(b - a) / a_norm) if a_norm else None,
        "off_nnz": int(np.count_nonzero(b)),
        "mean_top5_overlap": float((top_a[:, :, None] == top_b[:, None, :]).sum(axis=(1, 2)).mean() / 5),
        "mean_off_row_entropy": float(entropy),
        "median_off_row_hhi": float(np.median(np.square(p).sum(axis=1))),
        "off_mass_on_road_union": float(np.sum(candidate[roads]) / b.sum()) if b.sum() else None,
    }


def checkpoint_report(path, roads, details):
    state, locations = read_state(path)
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        require(np.isfinite(value).all(), f"nonfinite tensor {key}")
        digest.update(repr((key, value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    result = {
        "sha256": sha256_file(path), "tensor_sha256": digest.hexdigest(),
        "archive_locations": locations, "state_tensors": len(state),
        "bn_batches_tracked": [int(state[k]) for k in state if k.endswith("num_batches_tracked")],
        "key_shapes": {
            k: list(state[k].shape) for k in (
                "nodevec1", "nodevec2", "start_conv.weight", "filter_convs.0.weight",
                "gate_convs.0.weight", "skip_convs.0.weight", "gconv.0.mlp.mlp.weight",
                "end_conv_1.weight", "end_conv_2.weight",
            )
        },
        "gcn_layers": sum(k.endswith(".mlp.mlp.weight") for k in state),
    }
    if not details:
        return result
    logits = np.maximum(state["nodevec1"].astype(np.float64) @ state["nodevec2"], 0)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    reference = (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32).astype(np.float64)
    require(np.all(reference > 0), "softmax precision lost strictly positive support")
    square = reference @ reference
    result["original"] = compare(reference, reference, roads)
    result["original_square"] = compare(square, square, roads)
    regenerated, _ = balance(reference, reference)
    require(max_abs(regenerated - reference) <= 1e-10, "identity IPF check failed")
    identity = np.eye(len(reference))
    regenerated, _ = balance(np.ones_like(identity), identity)
    require(np.array_equal(regenerated, identity), "zero residual identity check failed")
    result["ipf_noop_and_identity_pass"] = True
    kernels = [("max_entropy", np.ones_like(reference))]
    kernels.extend((f"random_{seed}", permuted_rows(reference, seed)) for seed in RANDOM_SEEDS)
    result["replacements"] = {}
    for name, kernel in kernels:
        candidate, steps = balance(kernel, reference)
        deployed = candidate.astype(np.float32).astype(np.float64)
        report = compare(reference, candidate, roads)
        deployed_report = compare(reference, deployed, roads)
        for values, threshold in ((report, 1e-10), (deployed_report, 1e-6)):
            require(max(values[k] for k in ("row_error", "column_error", "diagonal_error")) <= threshold,
                    f"{name} exceeded marginal tolerance")
            require(values["min"] > 0, f"{name} lost positivity")
            require(abs(values["total"] - reference.sum()) / reference.sum() <= 1e-7,
                    f"{name} exceeded global mass tolerance")
        require(np.array_equal(reference.diagonal(), deployed.diagonal()),
                f"{name} changed the deployed diagonal")
        candidate_square = deployed @ deployed
        squared_report = compare(square, candidate_square, roads)
        require(np.isfinite(candidate_square).all() and squared_report["min"] > 0,
                f"{name} invalid squared support")
        require(max_abs(candidate_square.sum(axis=1) - 1.0) <= 1e-6,
                f"{name} exceeded squared row-stochastic tolerance")
        original = result["original"]
        entropy_gap = abs(report["mean_off_row_entropy"] - original["mean_off_row_entropy"])
        hhi_ratio = report["median_off_row_hhi"] / original["median_off_row_hhi"]
        road_gap = abs(report["off_mass_on_road_union"] - original["off_mass_on_road_union"])
        result["replacements"][name] = {
            "iterations": steps, "float64": report, "after_fp32_cast": deployed_report,
            "square_after_cast": squared_report,
            "structure_gate": deployed_report["frobenius_off_relative"] >= 0.05 and
                              deployed_report["mean_top5_overlap"] <= 0.90,
            "normalized_entropy_gap": float(entropy_gap / np.log(len(reference) - 1)),
            "median_hhi_ratio": hhi_ratio,
            "road_union_mass_gap": road_gap,
            "concentration_and_road_gate": bool(
                entropy_gap / np.log(len(reference) - 1) <= 0.03 and
                abs(hhi_ratio - 1) <= 0.20 and road_gap <= 0.02
            ),
        }
    return result


def y_windows(path, tail=False, size=1):
    with zipfile.ZipFile(path) as archive, archive.open("y.npy") as stream:
        version = np.lib.format.read_magic(stream)
        read_header = {(1, 0): np.lib.format.read_array_header_1_0,
                       (2, 0): np.lib.format.read_array_header_2_0}[version]
        shape, fortran, dtype = read_header(stream)
        require(not fortran and not dtype.hasobject, f"unsupported array layout in {path}")
        items = int(np.prod(shape[1:]))
        if tail:
            stream.seek((shape[0] - size) * items * dtype.itemsize, io.SEEK_CUR)
        raw = stream.read(size * items * dtype.itemsize)
        return shape, np.frombuffer(raw, dtype=dtype).reshape((size, *shape[1:]))


def raw_axis_report(path, indices, sensor_ids):
    # The known HDF file stores its axis contiguously. Check the hash and the
    # entire integer sequence before interpreting archived timestamps.
    content = path.read_bytes()
    require(hashlib.sha256(content).hexdigest() == RAW_METR_SHA256, "unknown raw HDF layout")
    first_ns = int(np.datetime64("2012-03-01T00:00:00", "ns").astype(np.int64))
    step_ns, count = 300_000_000_000, 34_272
    marker = struct.pack("<q", first_ns)
    start = content.find(marker)
    require(start >= 0 and start == content.rfind(marker), "raw timestamp start is ambiguous")
    axis = np.frombuffer(content, dtype="<i8", count=count, offset=start)
    require(np.array_equal(axis, first_ns + step_ns * np.arange(count)), "raw 5-minute grid mismatch")
    # The pinned file stores fixed-width sensor IDs adjacent in axis0.
    labels = "".join(sensor_ids).encode("ascii")
    require(content.find(labels) >= 0 and len(sensor_ids) == len(set(sensor_ids)),
            "raw HDF and graph sensor order mismatch")
    first_time = datetime(2012, 3, 1)
    return {
        "raw_sha256": RAW_METR_SHA256, "raw_time_steps": count, "time_zone": "unspecified",
        "verified_sensor_count": len(sensor_ids),
        "boundary_times": {str(i): (first_time + timedelta(minutes=5 * i)).isoformat() for i in indices},
    }


def data_report(root, sensor_ids):
    data = root / "data/METR-LA"
    with np.load(data / "train.npz", allow_pickle=False) as train, np.load(
            data / "val.npz", allow_pickle=False) as validation:
        x = train["x_offsets"].ravel()
        y = train["y_offsets"].ravel()
        require(np.array_equal(x, validation["x_offsets"].ravel()), "inconsistent input offsets")
        require(np.array_equal(y, validation["y_offsets"].ravel()), "inconsistent target offsets")
    n_train, training_tail = y_windows(data / "train.npz", tail=True, size=1)
    n_val, validation_start = y_windows(data / "val.npz", size=1)
    require(np.all(np.diff(y) == 1), "expected contiguous targets")
    shared = int(y[-1] - y[0])
    require(np.array_equal(training_tail[0, 1:], validation_start[0, :-1], equal_nan=True),
            "train/validation boundary slices differ")
    # Test archive and its labels are outside this preflight. Infer its first
    # origin from the chronological split implementation.
    first_origin = -int(x[0])
    first_val_origin = first_origin + n_train[0]
    first_test_origin = first_val_origin + n_val[0]
    report = {
        "x_offsets": x.tolist(), "y_offsets": y.tolist(),
        "train_windows": n_train[0], "val_windows": n_val[0],
        "train_val_equal_target_slices": shared,
        "val_test_overlap_from_generator": shared,
        "train_clean_windows": n_train[0] - shared, "val_clean_windows": n_val[0] - shared,
        "first_val_origin": first_val_origin, "first_test_origin_from_generator": first_test_origin,
        "last_clean_train_target": int(first_val_origin - shared - 1 + y[-1]),
        "first_val_target": int(first_val_origin + y[0]),
        "last_clean_val_target": int(first_test_origin - shared - 1 + y[-1]),
        "first_test_target_from_generator": int(first_test_origin + y[0]),
    }
    indices = [report[key] for key in (
        "last_clean_train_target", "first_val_target", "last_clean_val_target",
        "first_test_target_from_generator",
    )]
    report.update(raw_axis_report(root / "data/metr-la.h5", indices, sensor_ids))
    require(report["last_clean_train_target"] < report["first_val_target"] and
            report["last_clean_val_target"] < report["first_test_target_from_generator"],
            "clean target sets overlap")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root
    sensor_ids, roads = read_road_data(root)
    files = sorted((root / "garage").glob("metr*.pth"))
    detailed = {"metr_exp1_best_3.36.pth", "metr_epoch_7_2.99.pth"}
    result = {
        "numpy": np.__version__,
        "scope": "CPU engineering only; no training, model forward, or test archive",
        "sensor_graph_sha256": sha256_file(root / "data/sensor_graph/adj_mx.pkl"),
        "data": data_report(root, sensor_ids),
        "checkpoints": {path.name: checkpoint_report(path, roads, path.name in detailed) for path in files},
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
