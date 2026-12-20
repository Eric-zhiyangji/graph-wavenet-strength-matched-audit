"""Verify a completed Pilot from the archived FP32 predictions and make figures."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from pilot_statistics import summarize

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("AA", "MM", *(f"R{s}" for s in range(2026121701, 2026121706)), "MA", "AM")
RANDOM = ARMS[2:7]
LABEL = {"AA": "A, A²", "MM": "M, M²", "MA": "M, A²", "AM": "A, M²"} | {
    name: f"R{i}" for i, name in enumerate(RANDOM, 1)}


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def stored_terms(prediction, labels):
    mask = np.isfinite(labels) & (labels != 0)
    require(np.isfinite(prediction[mask]).all(), "nonfinite eligible prediction in archive")
    # Match float32 subtraction and the registered float64 reductions.
    error = np.where(mask, np.abs(prediction - labels), 0).astype(np.float64)
    denominator = np.where(mask, np.abs(labels), 1).astype(np.float64)
    return np.stack((mask.sum(2), error.sum(2), np.square(error).sum(2),
                     (error / denominator).sum(2)), axis=-1)


def compare_json(expected, actual, path):
    if isinstance(expected, dict):
        require(expected.keys() == actual.keys(), f"key mismatch at {path}")
        for key, value in expected.items():
            compare_json(value, actual[key], f"{path}.{key}")
    elif isinstance(expected, list):
        require(len(expected) == len(actual), f"length mismatch at {path}")
        for i, value in enumerate(expected):
            compare_json(value, actual[i], f"{path}[{i}]")
    elif isinstance(expected, float):
        np.testing.assert_allclose(expected, actual, rtol=1e-10, atol=2e-11, err_msg=path)
    else:
        require(expected == actual, f"value mismatch at {path}")


def verify(directory):
    receipt = read_json(directory / "archive_receipt.json")
    report = read_json(directory / "pilot_report.json")
    readiness = read_json(ROOT / "donor-acceptance/cuda_readiness.json")
    split = read_json(ROOT / "engineering-validation/SPLIT_LOCK.json")
    artifacts = receipt["output_sha256"]
    require(tuple(receipt["completed_arms"]) == ARMS and tuple(report["arms"]) == ARMS,
            "Pilot must contain exactly the nine registered arms in order")
    for name, digest in artifacts.items():
        require(sha256(directory / name) == digest, f"backup integrity mismatch: {name}")
    local_inputs = {
        "donor_manifest": ROOT / "donor-acceptance/backups/donor-metrla-seed20261217/donor_manifest.json",
        "training_audit": ROOT / "donor-acceptance/training_audit.json",
        "readiness": ROOT / "donor-acceptance/cuda_readiness.json",
        "synthetic_receipt": ROOT / "donor-acceptance/pilot_entry_synthetic.json",
        "registered_plan": ROOT / "refine-logs/EXPERIMENT_PLAN.md",
        "locked_pilot_entry": ROOT / "scientific-pilot/run_pilot.py",
        "archive_wrapper": ROOT / "scientific-pilot/archive_pilot.py",
    }
    require(receipt["input_sha256"] == {k: sha256(v) for k, v in local_inputs.items()},
            "local reproducibility inputs differ from the run")
    require(report["checkpoint_sha256"] == readiness["checkpoint_sha256"] and
            report["readiness_sha256"] == receipt["input_sha256"]["readiness"], "donor/readiness mismatch")
    targets = np.load(directory / "validation_targets_mph.npy", mmap_mode="r", allow_pickle=False)
    origins = np.load(directory / "raw_origins.npy", allow_pickle=False)
    val = split["splits"]["val"]
    require(np.array_equal(origins, np.arange(val["origin_start_inclusive"], val["origin_stop_exclusive"])),
            "validation origin order differs from the locked validation range")
    require(targets.shape == (3414, 12, 207) and targets.dtype == np.dtype("<f4"), "label array shape/dtype mismatch")
    require(len(receipt["sensor_ids"]) == targets.shape[2], "missing ordered sensor identifiers")
    sensor_hash = hashlib.sha256("\n".join(receipt["sensor_ids"]).encode()).hexdigest()
    require(sensor_hash == split["sensor_order_sha256"], "archived sensor order differs from split lock")
    timestamps = np.datetime64(val["first_target_local_clock"]) + (
        np.arange(len(origins)) - 1) * np.timedelta64(5, "m")
    tables = {}
    with np.load(directory / "origin_statistics.npz", allow_pickle=False) as saved:
        require(np.array_equal(saved["raw_origins"], origins) and np.array_equal(saved["timestamps"], timestamps),
                "paired records are not aligned to the validation clock")
        for name in ARMS:
            forecast = np.load(directory / "predictions_mph" / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            require(forecast.shape == targets.shape and forecast.dtype == targets.dtype, f"invalid raw archive: {name}")
            parts = [stored_terms(forecast[i:i + 64], targets[i:i + 64]) for i in range(0, len(origins), 64)]
            tables[name] = np.concatenate(parts)
            np.testing.assert_allclose(tables[name], saved[f"arm_{name}"], rtol=1e-12, atol=2e-10)
        recomputed, differences = summarize(tables, RANDOM, timestamps)
        for key, value in differences.items():
            np.testing.assert_allclose(value, saved[key], rtol=1e-12, atol=2e-10)
    compare_json(recomputed, {k: report[k] for k in recomputed}, "pilot_report")
    records = [json.loads(line) for line in (directory / "run_events.jsonl").read_text().splitlines()]
    require([r["arm"] for r in records if r["event"] == "arm_complete"] == list(ARMS)
            and records[-1]["event"] == "nine_arm_pilot_complete", "incomplete ordered execution log")
    require(all(len(entry["batch_seconds"]) == 54 for entry in report["resources"].values()),
            "incorrect validation pass batch count")
    return report, receipt, tables


def export_csv(output, report):
    with (output / "horizon_metrics.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["arm", "horizon_step", "horizon_minutes", "mae_mph", "rmse_mph", "mape_percent", "valid_labels"])
        for arm, values in report["arms"].items():
            for i in range(12):
                w.writerow([arm, i + 1, 5 * (i + 1), values["mae_mph"][i], values["rmse_mph"][i],
                            values["mape_percent"][i], values["valid_count_by_horizon"][i]])
    with (output / "daily_primary_comparisons.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["date", "valid_labels", "daily_M", "daily_R_mean",
                    "remaining_valid_labels", "leave_date_out_M", "leave_date_out_R_mean"])
        for day, values in report["daily_primary_comparisons"].items():
            w.writerow([day, values["valid_60m_targets"], *(values["daily_primary_differences_mph"] or ["", ""]),
                        values["remaining_valid_60m_targets"], *values["leave_date_out_mph"]])


def plot_results(output, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    color = {"AA": "#122740", "MM": "#016a71", "MA": "#9a5923", "AM": "#754579"}
    palette = ["#7a8e9d", "#9d7769", "#968448", "#7b7fac", "#4e8a76"]
    color.update(dict(zip(RANDOM, palette)))
    horizons = np.arange(1, 13) * 5
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    for arm in ARMS:
        values = report["arms"][arm]["mae_mph"]
        axes[0].plot(horizons, values, label=LABEL[arm], color=color[arm],
                     lw=2.5 if arm in ("AA", "MM") else 1.1, alpha=1 if arm in color and arm not in RANDOM else .82)
        delta = np.asarray(values) - report["arms"]["AA"]["mae_mph"]
        if arm != "AA":
            axes[1].plot(horizons, delta, label=LABEL[arm], color=color[arm],
                         lw=2.4 if arm == "MM" else 1.25)
    axes[0].set(title="Validation MAE by forecast horizon", ylabel="Masked MAE (mph)")
    axes[1].set(title="Paired difference from the learned graph", ylabel="Alternative − learned (mph)")
    axes[1].axhline(0, color="#172746", linewidth=.8)
    for ax in axes:
        ax.set(xticks=[5, 15, 30, 45, 60], xlabel="Forecast horizon (minutes)")
        ax.grid(axis="y", color="#e1e6eb")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, ncol=3, fontsize=8)
    fig.savefig(output / "horizon_mae.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.15), layout="constrained")
    positions = []
    ax.axvspan(-report["delta_mph"], report["delta_mph"], color="#e2ede6", zorder=0)
    ax.axvline(0, color="#172746", linewidth=1.0)
    for i, (name, vals) in enumerate(report["primary_intervals_mph"].items()):
        for j, (arm, key) in enumerate((("MM", "M"), ("AA", "R_mean"))):
            pos = 5-i*2-j
            point = report["point_estimates_mph"][key]
            low, high = vals[j]
            ax.hlines(pos, low, high, color=color[arm], lw=2)
            ax.scatter(point, pos, color=color[arm], s=29, zorder=3)
            positions.append((pos, f"{'M' if j == 0 else 'Mean of 5 R'} · {name} steps"))
    ax.set(yticks=[x[0] for x in positions], yticklabels=[x[1] for x in positions],
           xlabel="60-minute masked MAE difference (mph)", title="Paired block bootstrap · multiplicity-adjusted intervals")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e1e6eb")
    fig.savefig(output / "primary_intervals.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report, receipt, tables = verify(args.run)
    export_csv(args.output, report)
    plot_results(args.output, report)
    (args.output / "archive_verification.json").write_text(json.dumps({
        "status": "PASS", "arms": list(tables), "verified_origin_horizon_rows": len(tables) * 3414 * 12,
        "verified_prediction_elements": len(tables) * 3414 * 12 * 207,
        "outcome": report["preregistered_decision"], "end_to_end_seconds": receipt["end_to_end_seconds_including_checksum"],
        "matching": "SHA-256, raw predicted speeds and target mask, per-origin terms, horizon metrics and registered bootstrap",
    }, indent=2) + "\n")
