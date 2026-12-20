"""Independently recompute the A/M validation analysis from archived tensors."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ARMS = ("A", "M")
BLOCKS = (288, 144, 576)
SEED = 2026121712
REPLICATES = 10_000
QUANTILES = (.0125, .9875)
LIMIT = .05
TOLERANCE = {"rtol": 1e-12, "atol": 1e-12}


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bootstrap_direct(differences, counts, block_length):
    positions = np.arange(len(counts))
    group, offset = np.divmod(positions, block_length)
    rng = np.random.Generator(np.random.PCG64(SEED))
    starts = rng.integers(0, len(counts) - block_length + 1, size=(REPLICATES, group[-1] + 1))
    ratios = np.empty(REPLICATES)
    for begin in range(0, REPLICATES, 128):
        batch = slice(begin, begin + 128)
        indices = starts[batch][:, group] + offset
        denominators = counts[indices].sum(axis=1)
        require(np.all(denominators > 0), "bootstrap sample has no valid targets")
        ratios[batch] = differences[indices].sum(axis=1) / denominators
    return np.quantile(ratios, QUANTILES)


def verify(run, pilot, engineering, output):
    report, preflight, execution = (read(run / name) for name in ("validation_report.json", "preflight.json", "run_receipt.json"))
    receipt = read(engineering)
    manifest = dict((name, digest) for digest, name in
                    (line.split(maxsplit=1) for line in (run / "artifact_sha256.txt").read_text().splitlines()))
    require(set(manifest) == {path.name for path in run.iterdir()} - {"artifact_sha256.txt"}
            and all(sha(run / name) == digest for name, digest in manifest.items()), "transport digest mismatch")
    require(all(manifest[name] == digest for name, digest in report["artifact_sha256"].items()), "internal archive digest mismatch")
    require(report["status"] == "complete" and report["mode"] == "validation_only"
            and preflight["status"] == execution["status"] == "PASS" and execution["exit_status"] == 0
            and execution["formal_attempts"] == execution["validation_passes_per_arm"] == 1
            and not execution["anomalies"] and read(run / "anomalies.json") == [], "formal execution not clean")
    require(report["code_sha256"] == preflight["deployed_entry_sha256"] == preflight["local_entry_sha256"]
            == receipt["validation_code_sha256"] and report["environment"] == preflight["environment"]
            and report["provenance"] == preflight["provenance"] == receipt["provenance"], "run provenance mismatch")
    split = report["split_receipt"]
    ref_targets = pilot / "validation_targets_mph.npy"
    pilot_hashes = read(pilot / "archive_receipt.json")["output_sha256"]
    require(sha(ref_targets) == pilot_hashes[ref_targets.name]
            and sha(run / "targets_mph.npy") == pilot_hashes[ref_targets.name]
            and sha(pilot / "pilot_report.json") == preflight["frozen_pilot_report_sha256"], "reference archive differs")
    require(split["allowed_speed_splits"] == ["train", "val"] and split["last_raw_speed_row_loaded"] == 27410
            and not split["test_speed_and_archives_accessed"] and split["phys_support_sha256"] == preflight["physical_graph_sha256"]
            and split["scaler_fit_from_training_inputs"] == preflight["train_scaler"]
            and split["split_lock"]["splits"]["test_boundary"]["first_target_index"] == 27411, "dataset scope mismatch")

    origins = np.load(run / "raw_origins.npy", allow_pickle=False)
    dates = np.load(run / "origin_timestamps.npy", allow_pickle=False)
    require(np.array_equal(origins, np.load(pilot / "raw_origins.npy", allow_pickle=False))
            and len(origins) == 3414 and np.all(np.diff(origins) == 1) and np.all(np.diff(dates) == np.timedelta64(5, "m"))
            and hashlib.sha256(dates.astype("<i8").tobytes()).hexdigest()
            == split["split_lock"]["splits"]["val"]["origin_unix_nanoseconds_sha256"], "paired origin record differs")

    def array(name, dtype):
        a = np.load(run / f"{name}.npy", allow_pickle=False, mmap_mode="r")
        require(a.shape == (len(origins), 12, 207) and a.dtype == np.dtype(dtype), f"bad archive shape or dtype: {name}")
        return a

    targets, mask = array("targets_mph", "<f4"), array("valid_mask", "?")
    predictions = {arm: array(f"predictions_{arm}_mph", "<f4") for arm in ARMS}
    errors = {arm: array(f"absolute_errors_{arm}_mph", "<f4") for arm in ARMS}
    counts = np.empty((len(origins), 12), dtype=np.int64)
    tables = {arm: np.empty((len(origins), 12, 4), dtype=np.float64) for arm in ARMS}
    for i in range(0, len(origins), 64):
        batch = slice(i, i+64)
        y, valid = targets[batch], mask[batch]
        np.testing.assert_array_equal(valid, np.isfinite(y) & (y != 0))
        counts[batch] = valid.sum(axis=2)
        for arm in ARMS:
            p = predictions[arm][batch]
            require(np.isfinite(p[valid]).all(), "nonfinite valid forecast")
            err = np.zeros(y.shape, dtype=np.float32)
            np.subtract(p, y, out=err, where=valid)
            np.abs(err, out=err)
            np.testing.assert_array_equal(err, errors[arm][batch])
            e = err.astype(np.float64)
            denominator = np.where(valid, np.abs(y), 1)
            tables[arm][batch] = np.stack((counts[batch], e.sum(2), np.square(e).sum(2), (e / denominator).sum(2)), axis=-1)
    n = counts[:, 11]
    d = tables["M"][:, 11, 1] - tables["A"][:, 11, 1]
    with np.load(run / "origin_statistics.npz", allow_pickle=False) as totals:
        for arm in ARMS:
            np.testing.assert_allclose(totals[f"arm_{arm}"], tables[arm], **TOLERANCE)
        np.testing.assert_array_equal(totals["valid_targets_60m"], n)
        np.testing.assert_array_equal(totals["difference_numerator_M_minus_A_60m"], d)
    require(n.sum() == report["valid_60m_targets"] and int((n == 0).sum()) == report["all_masked_60m_origins_retained"],
            "primary denominator differs")
    np.testing.assert_allclose(d.sum() / n.sum(), report["effect_mph"], **TOLERANCE)
    require(report["contrast"] == "M_minus_A" and report["practical_margin_mph"] == LIMIT
            and report["main_block_origins"] == BLOCKS[0] and report["bootstrap"]["seed"] == SEED
            and report["bootstrap"]["replicates"] == REPLICATES and tuple(report["bootstrap"]["quantiles"]) == QUANTILES,
            "registered statistics settings differ")
    for length in BLOCKS:
        lo, hi = bootstrap_direct(d, n, length)
        interval = report["intervals_by_block"][str(length)]
        np.testing.assert_allclose([lo, hi], interval["interval_mph"], **TOLERANCE)
        require(interval["excludes_zero"] == (lo > 0 or hi < 0)
                and interval["entirely_above_plus_delta"] == (lo > LIMIT)
                and interval["entirely_below_minus_delta"] == (hi < -LIMIT)
                and interval["entirely_within_practical_margin"] == (lo > -LIMIT and hi < LIMIT)
                and interval["upper_at_most_plus_delta"] == (hi <= LIMIT), "practical threshold classification differs")
    days = dates.astype("datetime64[D]")
    daily = report["daily_60m_comparisons"]
    require(set(daily) == set(map(str, np.unique(days))), "date coverage differs")
    for date, item in daily.items():
        on = days == np.datetime64(date)
        require(n[on].sum() == item["valid_targets"] and n[~on].sum() == item["leave_date_out_valid_targets"],
                "leave-date-out denominator differs")
        np.testing.assert_allclose(d[~on].sum() / n[~on].sum(), item["leave_date_out_difference_mph"], **TOLERANCE)
        if item["valid_targets"]:
            np.testing.assert_allclose(d[on].sum() / n[on].sum(), item["difference_mph"], **TOLERANCE)
        else:
            require(item["difference_mph"] is None, "empty date has a reported effect")

    horizon = []
    for arm in ARMS:
        counts12, absolute, squared, percentage = tables[arm].sum(0).T
        metrics = np.vstack((absolute/counts12, np.sqrt(squared/counts12), 100*percentage/counts12)).T
        np.testing.assert_allclose(metrics, np.column_stack([report["arms"][arm][key] for key in ("mae_mph", "rmse_mph", "mape_percent")]), **TOLERANCE)
        np.testing.assert_allclose(metrics.mean(0), report["arms"][arm]["macro_horizon_average"], **TOLERANCE)
        np.testing.assert_array_equal(counts12, report["arms"][arm]["valid_count_by_horizon"])
        horizon.extend([arm, (i+1)*5, int(counts12[i]), *values] for i, values in enumerate(metrics))

    output.mkdir(exist_ok=False)
    for name, header, records in (
        ("horizon_metrics.csv", ("arm", "minutes", "valid_targets", "mae_mph", "rmse_mph", "mape_percent"), horizon),
        ("daily_comparisons.csv", ("origin_date", *next(iter(daily.values()))), ([date, *record.values()] for date, record in daily.items())),
    ):
        with (output / name).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(records)
    replay = {"status": "PASS", "matched_remote_file_hashes": len(manifest), "raw_prediction_values": 2 * targets.size,
              "shared_pilot_label_and_origin_identity": True, "bootstrap_method": "direct shared-index sums",
              "recomputed_draws": REPLICATES * len(BLOCKS), "origins": len(origins), "daily_rows": len(daily),
              "effect_mph": float(d.sum() / n.sum()), "report_sha256": sha(run / "validation_report.json")}
    (output / "archive_verification.json").write_text(json.dumps(replay, indent=2) + "\n")
    print(json.dumps(replay, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "pilot", "engineering", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    verify(**vars(parser.parse_args()))
