"""Offline three-pair A/M analysis under execution registration v1.0."""
import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from protocol import G1, Group, LOCKS, ROOT, SEEDS, attest, fresh, read, require, verify_locks, work_root, write

BLOCKS = (288, 144, 576)
REPLICATES = 10_000
TIME_SEED = 2026121712
GROUP_SEED = 2026121713
QUANTILES = (.0125, .9875)
MARGIN = .05
STEP = np.timedelta64(5, "m")


@dataclass
class Evidence:
    identity: Group
    origins: np.ndarray
    dates: np.ndarray
    sensors: tuple
    labels: np.ndarray
    mask: np.ndarray
    counts: np.ndarray
    errors: np.ndarray   # Origin x (A, M) summed absolute errors at 60 minutes.


def integer_hash(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def aligned(records):
    require(tuple(record.identity.group_id for record in records) == tuple(SEEDS), "expected every group in G1/G2/G3 order")
    base = records[0]
    n = len(base.origins)
    require(n >= max(BLOCKS) and base.dates.shape == (n,) and base.dates.dtype.kind == "M"
            and np.all(np.diff(base.origins) == 1) and np.all(np.diff(base.dates) == STEP),
            "invalid chronological origin or five-minute grid")
    for record in records:
        require(np.array_equal(record.origins, base.origins) and np.array_equal(record.dates, base.dates), "origin or timestamps differ")
        require(record.sensors == base.sensors and len(set(record.sensors)) == len(record.sensors), "sensor order differs")
        require(record.labels.shape == (n, 12, len(base.sensors)) and record.labels.dtype == np.float32
                and np.array_equal(record.labels, base.labels, equal_nan=True), "shared labels differ")
        require(record.mask.dtype == np.bool_ and np.array_equal(record.mask, base.mask)
                and np.array_equal(record.mask, np.isfinite(record.labels) & (record.labels != 0)), "shared label mask differs")
        require(record.counts.dtype.kind in "iu" and np.array_equal(record.counts, record.mask[:, 11, :].sum(1))
                and np.array_equal(record.counts, base.counts), "per-origin valid label counts differ")
        require(record.errors.shape == (n, 2) and bool(np.isfinite(record.errors).all())
                and bool((record.errors >= 0).all()) and np.all(record.errors[record.counts == 0] == 0), "invalid absolute error totals")
    require(base.counts.sum() > 0, "no eligible labels")
    return base


def draw_blocks(n, length):
    rng = np.random.Generator(np.random.PCG64(TIME_SEED))
    parts = (n + length - 1) // length
    starts = rng.integers(0, n - length + 1, size=(REPLICATES, parts), dtype=np.int64)
    sizes = np.full(parts, length, dtype=np.int64)
    sizes[-1] = n - length * (parts - 1)
    return starts, starts + sizes


def sample_sums(data, starts, stops):
    prefix = np.concatenate((np.zeros((1, data.shape[1])), np.cumsum(data, axis=0, dtype=np.float64)))
    return (prefix[stops] - prefix[starts]).sum(axis=1, dtype=np.float64)


def interval(draws):
    lo, hi = map(float, np.quantile(draws, QUANTILES, method="linear"))
    return {"interval_mph": [lo, hi], "strictly_within_margin": -MARGIN < lo and hi < MARGIN,
            "includes_zero": lo <= 0 <= hi, "a_advantage_over_margin_excluded": hi <= MARGIN,
            "entirely_above_plus_margin": lo > MARGIN, "entirely_below_minus_margin": hi < -MARGIN}


def analyze(records):
    base = aligned(records)
    differences = np.column_stack([e.errors[:, 1] - e.errors[:, 0] for e in records])
    points = differences.sum(axis=0, dtype=np.float64) / base.counts.sum()
    groups = {key: {"mae_mph": dict(zip(("A", "M"), (e.errors.sum(0) / base.counts.sum()).tolist())),
                    "effect_mph": float(point), "direction": "M_higher" if point > 0 else "A_higher" if point < 0 else "tie",
                    "valid_60m_targets": int(base.counts.sum()), "intervals": {}}
              for key, e, point in zip(SEEDS, records, points)}
    rng = np.random.Generator(np.random.PCG64(GROUP_SEED))
    group_draws = rng.integers(0, 3, size=(REPLICATES, 3), dtype=np.int64)
    fixed, joint, replay = {}, {}, {"group_indices": group_draws}
    for length in BLOCKS:
        starts, stops = draw_blocks(len(base.counts), length)
        sums = sample_sums(np.column_stack((differences, base.counts)), starts, stops)
        require(np.all(sums[:, 3] > 0), "bootstrap replicate has a zero denominator")
        per_group = sums[:, :3] / sums[:, 3, None]
        fixed_draws = per_group.mean(axis=1)
        joint_draws = np.take_along_axis(per_group, group_draws, axis=1).mean(axis=1)
        fixed[str(length)], joint[str(length)] = interval(fixed_draws), interval(joint_draws)
        for index, key in enumerate(groups):
            groups[key]["intervals"][str(length)] = interval(per_group[:, index])
        replay.update({f"starts_{length}": starts, f"fixed_{length}": fixed_draws, f"joint_{length}": joint_draws})
    days = base.dates.astype("datetime64[D]")
    leave_out = {}
    for date in np.unique(days):
        rest = days != date
        count = int(base.counts[rest].sum())
        require(count > 0, "leave-date-out has a zero denominator")
        per_group = differences[rest].sum(0) / count
        leave_out[str(date)] = {"remaining_valid_targets": count, "group_effect_mph": dict(zip(SEEDS, per_group.tolist())),
                                "mean_effect_mph": float(per_group.mean())}
    for record in groups.values():
        record["practical_equivalence"] = all(i["strictly_within_margin"] for i in record["intervals"].values())
    report = {"mode": "three_group_A_M_validation", "contrast": "M_minus_A_60m", "scope": "fixed enrolled groups",
              "mean_effect_mph": float(points.mean()), "groups": groups, "main_block": BLOCKS[0], "margin_mph": MARGIN,
              "fixed_group_intervals": fixed, "seed_time_sensitivity": joint, "leave_one_date_out": leave_out,
              "conditional_equivalence": all(i["strictly_within_margin"] for i in fixed.values()),
              "joint_within_margin_at_all_lengths": all(i["strictly_within_margin"] for i in joint.values()),
              "joint_scope": "three seed pairs; population coverage not assured",
              "origins": len(base.origins), "all_masked_origins_retained": int((base.counts == 0).sum()),
              "bootstrap": {"time_seed": TIME_SEED, "group_seed": GROUP_SEED, "replicates_per_length": REPLICATES,
                            "quantiles": list(QUANTILES), "interpolation": "linear"}}
    return report, replay


def load_archive(directory, identity, report_sha):
    path = attest(directory / "validation_report.json", report_sha)
    report = read(path)
    require(report["mode"] == "validation_only" and report["status"] == "complete", "not a completed validation run")
    if identity.group_id != "G1":
        require(report["group"] == identity.receipt() and report["arms_selected"] == ["A", "M"], "validation archive group/arms differ")
    split = report["split_receipt"]
    locked = read(ROOT / "engineering-validation/SPLIT_LOCK.json")
    require(split["split_lock"] == locked and split["allowed_speed_splits"] == ["train", "val"]
            and split["test_speed_and_archives_accessed"] is False and split["last_raw_speed_row_loaded"] == 27410,
            "validation split differs from lock")
    def array(name):
        return np.load(attest(directory / name, report["artifact_sha256"][name]), allow_pickle=False, mmap_mode="r")
    origins, dates = array("raw_origins.npy"), array("origin_timestamps.npy")
    limits = locked["splits"]["val"]
    require(len(origins) == len(dates) == limits["windows"] and integer_hash(origins) == limits["origin_ids_sha256"]
            and integer_hash(dates.astype("datetime64[ns]").astype(np.int64)) == limits["origin_unix_nanoseconds_sha256"],
            "archive time/origin digest mismatch")
    labels, mask = array("targets_mph.npy"), array("valid_mask.npy")
    sensors = tuple(split["sensor_ids"])
    require(len(sensors) == 207 and hashlib.sha256("\n".join(sensors).encode()).hexdigest() == locked["sensor_order_sha256"],
            "archive sensor order differs")
    require(labels.shape == mask.shape == (len(origins), 12, len(sensors)), "archive tensor shapes differ")
    with np.load(attest(directory / "origin_statistics.npz", report["artifact_sha256"]["origin_statistics.npz"]), allow_pickle=False) as totals:
        counts = totals["valid_targets_60m"]
        observed = []
        mask60 = mask[:, 11, :]
        for arm in ("A", "M"):
            predictions = array(f"predictions_{arm}_mph.npy")
            errors = array(f"absolute_errors_{arm}_mph.npy")
            require(predictions.shape == errors.shape == labels.shape and predictions.dtype == errors.dtype == np.float32,
                    "archive prediction or error shape/dtype differs")
            p, target, err = predictions[:, 11, :], labels[:, 11, :], errors[:, 11, :]
            require(np.isfinite(p[mask60]).all() and np.all(err[~mask60] == 0)
                    and np.array_equal(err[mask60], np.abs(p[mask60] - target[mask60])), "archived errors do not match predictions")
            require(np.array_equal(totals[f"arm_{arm}"][:, 11, 0], counts), "arm-specific label counts differ")
            observed.append(err.sum(1, dtype=np.float64))
        errors = np.column_stack(observed)
        np.testing.assert_allclose(errors, np.column_stack([totals[f"arm_{arm}"][:, 11, 1] for arm in ("A", "M")]), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(errors[:, 1] - errors[:, 0], totals["difference_numerator_M_minus_A_60m"], rtol=1e-12, atol=1e-12)
    return Evidence(identity, origins, dates, sensors, labels, mask, counts, errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--g2-report-sha256", required=True)
    parser.add_argument("--g3-report-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_locks()
    root = work_root(args.work_root)
    output = fresh(args.output, root / "analysis")
    hashes = [LOCKS[str((G1 / "validation_report.json").relative_to(ROOT))], args.g2_report_sha256, args.g3_report_sha256]
    inputs = [G1, root / "G2/validation", root / "G3/validation"]
    records = [load_archive(path, Group(group, *seeds), digest) for (group, seeds), path, digest in zip(SEEDS.items(), inputs, hashes)]
    report, replay = analyze(records)
    output.mkdir()
    np.savez_compressed(output / "bootstrap_replay.npz", **replay)
    write(output / "summary.json", report | {"status": "complete", "input_report_sha256": dict(zip(SEEDS, hashes)),
                                             "registered_lock_sha256": LOCKS, "statistic_entry_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})


if __name__ == "__main__":
    main()
