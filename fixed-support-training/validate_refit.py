"""Validation-only evaluation of the accepted METR-LA A/M epoch-100 pair."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

import train_refit as refit

sys.path.insert(0, str(refit.ROOT / "scientific-pilot"))
import pilot_statistics as stats

CHECKPOINT = "refit_epoch_100.pth"
ACCEPTED_SHA256 = {
    "A": "7534963a6386718a84daf06180b2f45a3183042ecad9d0abf7ecfb4e29c135b2",
    "M": "eea10bd679cd5b4d3d8b4b7d1e66e12b66ccdbf8e4442364d5ea8e20acd60ae4",
}
PRIMARY_HORIZON = 11
BATCH_SIZE = 64
QUANTILES = (.0125, .9875)  # Preserve the two-comparison Pilot family allocation.
STEP = np.timedelta64(5, "m")
donor = refit.donor


def load_pair(run, acceptance_receipt, panel, readiness, donor_dir, device):
    config, graphs, train_split, provenance = refit.load_assets(panel, readiness, donor_dir)
    ready = refit.load_json(readiness)
    stats_sha = donor.sha256_file(Path(stats.__file__))
    donor.require(stats_sha == ready["code_sha256"]["pilot_statistics.py"], "locked Pilot statistics changed")
    accepted = refit.load_json(acceptance_receipt)
    pair, specification = (refit.load_json(run / name) for name in ("pair_manifest.json", "run_config.json"))
    donor.require(accepted["status"] == "PASS" and pair["status"] == "complete" and pair["epoch"] == 100
                  and not pair["selection_uses_validation"] and not pair["formal_test_access"]
                  and donor.sha256_file(run / "pair_manifest.json") == accepted["pair_manifest_sha256"]
                  and tuple(pair["arms"]) == refit.ARMS and tuple(specification["arms"]) == refit.ARMS,
                  "expected the accepted final A/M pair")
    donor.require(specification["mode"] == refit.MODE and specification["configuration"] == config
                  and specification["sources"] == provenance
                  and specification["entry_sha256"] == donor.sha256_file(Path(refit.__file__))
                  and refit.load_json(run / "split_receipt.json") == train_split,
                  "refit configuration, code, or split differs")
    donor.require(accepted["matrix_sha256"] == provenance["matrix_sha256"]
                  and accepted["physical_graph_sha256"] == train_split["phys_support_sha256"],
                  "accepted graph digests differ")
    models = {}
    roads = None
    for arm in refit.ARMS:
        path = run / arm / CHECKPOINT
        info = pair["arms"][arm]
        donor.require(donor.sha256_file(path) == ACCEPTED_SHA256[arm] == info["checkpoint_sha256"]
                      == accepted["arms"][arm]["checkpoint_sha256"]
                      and info["updates"] == 37500, f"wrong final {arm} checkpoint")
        state = torch.load(path, map_location="cpu", weights_only=True)
        donor.require(all(isinstance(value, torch.Tensor) and bool(torch.isfinite(value).all())
                          and (not value.is_floating_point() or value.dtype == torch.float32)
                          for value in state.values()), f"invalid FP32 checkpoint state: {arm}")
        arm_roads = tuple(state[name] for name in refit.GRAPH_STATE[:2])
        donor.require([refit.matrix_hash(graph) for graph in arm_roads] == train_split["phys_support_sha256"],
                      f"wrong physical supports: {arm}")
        if roads is not None:
            donor.require(all(torch.equal(a, m) for a, m in zip(roads, arm_roads)), "A/M physical supports differ")
        roads = arm_roads
        first, second = graphs[arm], graphs[arm + "2"]
        model = refit.FixedSupportGraphWaveNet(config, roads, first, second)
        model.load_state_dict(state, strict=True)
        donor.require(refit.trainable_signature(model) == info["trainable_shapes"], "refit model signature differs")
        model.to(device).requires_grad_(False).eval()
        refit.verify_graphs(model, roads, first, second)
        models[arm] = model
    return models, config, train_split, {**provenance, "refit_checkpoint_sha256": ACCEPTED_SHA256,
                                        "pair_manifest_sha256": accepted["pair_manifest_sha256"],
                                        "acceptance_receipt_sha256": donor.sha256_file(acceptance_receipt),
                                        "statistics_code_sha256": stats_sha}


def validation_inputs(config, train_split):
    # The locked donor loader names its validation-prefix scope “smoke”. It
    # checks both target boundaries before slicing the HDF speed dataset.
    windows, ranges, _, receipt = donor.load_locked_inputs(config, "smoke")
    shared = ("split_lock_sha256", "raw_time_axis_sha256", "sensor_order_sha256", "sensor_ids",
              "scaler_fit_from_training_inputs", "phys_support_sha256", "split_lock")
    donor.require(all(receipt[key] == train_split[key] for key in shared)
                  and receipt["allowed_speed_splits"] == ["train", "val"]
                  and receipt["last_raw_speed_row_loaded"] == 27410
                  and not receipt["test_speed_and_archives_accessed"], "validation prefix or training scaler differs")
    locked = train_split["split_lock"]["splits"]["val"]
    origins = ranges["val"].indices()
    donor.require(len(origins) == locked["windows"] == 3414
                  and donor.index_hash(origins) == locked["origin_ids_sha256"], "locked validation origins differ")
    first = np.datetime64(locked["first_target_local_clock"], "ns") - STEP
    timestamps = first + np.arange(len(origins)) * STEP
    donor.require(donor.index_hash(timestamps.astype(np.int64)) == locked["origin_unix_nanoseconds_sha256"],
                  "validation origin timestamps differ")
    return windows, origins, timestamps, receipt


def compare(tables, timestamps):
    a, m = (tables[arm] for arm in refit.ARMS)
    donor.require(a.shape == m.shape == (len(timestamps), 12, 4)
                  and np.array_equal(a[..., 0], m[..., 0]), "paired metrics or masks differ")
    donor.require(len(timestamps) >= max(stats.BLOCKS) and np.all(np.diff(timestamps) == STEP),
                  "bootstrap requires every origin on the continuous five-minute grid")
    count = a[:, PRIMARY_HORIZON, 0]
    delta = m[:, PRIMARY_HORIZON, 1] - a[:, PRIMARY_HORIZON, 1]
    total_count = count.sum()
    donor.require(total_count > 0, "no valid 60-minute paired targets")
    intervals = {}
    for block in stats.BLOCKS:
        draws = stats.bootstrap_ratios(delta[:, None], count, block)[:, 0]
        lower, upper = map(float, np.quantile(draws, QUANTILES))
        intervals[str(block)] = {"interval_mph": [lower, upper], "excludes_zero": lower > 0 or upper < 0,
                                 "entirely_above_plus_delta": lower > stats.DELTA,
                                 "entirely_below_minus_delta": upper < -stats.DELTA,
                                 "entirely_within_practical_margin": lower > -stats.DELTA and upper < stats.DELTA,
                                 "upper_at_most_plus_delta": upper <= stats.DELTA}
    dates = timestamps.astype("datetime64[D]")
    daily = {}
    for date in np.unique(dates):
        on_date = dates == date
        n_day, n_rest = count[on_date].sum(), count[~on_date].sum()
        donor.require(n_rest > 0, "no targets after excluding a date")
        daily[str(date)] = {"valid_targets": int(n_day), "difference_mph": float(delta[on_date].sum() / n_day) if n_day else None,
                            "leave_date_out_valid_targets": int(n_rest),
                            "leave_date_out_difference_mph": float(delta[~on_date].sum() / n_rest)}
    report = {"contrast": "M_minus_A", "effect_mph": float(delta.sum() / total_count),
              "practical_margin_mph": stats.DELTA, "valid_60m_targets": int(total_count),
              "all_masked_60m_origins_retained": int(np.count_nonzero(count == 0)),
              "main_block_origins": stats.BLOCKS[0], "intervals_by_block": intervals,
              "bootstrap": {"replicates": stats.REPLICATES, "seed": stats.BOOTSTRAP_SEED,
                            "quantiles": list(QUANTILES), "allocation": "unchanged Pilot Bonferroni allocation for two primary contrasts",
                            "reported_primary_contrasts": 1},
              "daily_60m_comparisons": daily,
              "arms": {arm: stats.horizon_metrics(values) for arm, values in tables.items()},
              "scope": "one fixed-support refit pair; conditional on this donor, network, seed, and validation period"}
    return report, {"valid_targets_60m": count.astype(np.int64), "difference_numerator_M_minus_A_60m": delta}


@torch.inference_mode()
def run_pair(models, windows, origins, timestamps, output, device):
    donor.require(tuple(models) == refit.ARMS and np.all(np.diff(origins) == 1)
                  and len(origins) == len(timestamps) and np.all(np.diff(timestamps) == STEP), "paired origin alignment differs")
    donor.require(all(not layer.training for model in models.values() for layer in model.modules()), "expected eval mode")
    shape = (len(origins), 12, 207)
    names = {"targets_mph": "<f4", "valid_mask": "?"}
    for arm in refit.ARMS:
        names.update({f"predictions_{arm}_mph": "<f4", f"absolute_errors_{arm}_mph": "<f4"})
    storage = {name: np.lib.format.open_memmap(output / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)
               for name, dtype in names.items()}
    tables = {arm: np.empty((len(origins), 12, 4), dtype=np.float64) for arm in refit.ARMS}
    np.save(output / "raw_origins.npy", origins, allow_pickle=False)
    np.save(output / "origin_timestamps.npy", timestamps, allow_pickle=False)
    for start in range(0, len(origins), BATCH_SIZE):
        batch_slice = slice(start, min(start + BATCH_SIZE, len(origins)))
        xs, targets = windows.batch(origins[batch_slice], device)
        donor.require(targets.dtype == torch.float32 and targets.shape == (len(xs), 12, 207, 1)
                      and xs.dtype == torch.float32 and not torch.is_autocast_enabled(device.type), "expected native FP32 tensors")
        mask = torch.isfinite(targets) & (targets != 0)
        storage["targets_mph"][batch_slice] = targets[..., 0].cpu().numpy()
        storage["valid_mask"][batch_slice] = mask[..., 0].cpu().numpy()
        for arm, model in models.items():
            prediction = donor.predicted_speed(model, xs, windows.scaler)
            donor.require(prediction.dtype == torch.float32 and prediction.shape == targets.shape
                          and bool((torch.isfinite(prediction) | ~mask).all()), f"invalid {arm} prediction on shared targets")
            error = torch.where(mask, (prediction - targets).abs(), 0.)
            donor.require(bool(torch.isfinite(error).all()), f"nonfinite {arm} masked absolute error")
            storage[f"predictions_{arm}_mph"][batch_slice] = prediction[..., 0].cpu().numpy()
            storage[f"absolute_errors_{arm}_mph"][batch_slice] = error[..., 0].cpu().numpy()
            error = error.to(torch.float64)
            denominator = torch.where(mask, targets.abs(), 1.)
            tables[arm][batch_slice] = torch.stack([value.sum(dim=(2, 3)) for value in (
                mask, error, error.square(), error / denominator)], dim=-1).cpu().numpy()
    for array in storage.values():
        array.flush()
    report, paired = compare(tables, timestamps)
    np.savez_compressed(output / "origin_statistics.npz", arm_A=tables["A"], arm_M=tables["M"], **paired)
    return report


def run_validation(args):
    start = perf_counter()
    device = donor.configure_device(args.device, args.cpu_threads, refit.SEED)
    models, config, train_split, provenance = load_pair(args.run, args.acceptance_receipt, args.panel,
                                                        args.readiness, args.donor_dir, device)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    windows, origins, timestamps, split = validation_inputs(config, train_split)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    result = run_pair(models, windows, origins, timestamps, output, device)
    result.update(status="complete", mode="validation_only", provenance=provenance, split_receipt=split,
                  environment=donor.environment(device), validation_origins=len(origins),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                  archive_axes=["chronological origin", "forecast horizon", "locked sensor order"],
                  masked_absolute_errors="zero at invalid labels; consult valid_mask.npy",
                  origin_statistics_columns=["valid_count", "absolute_error", "squared_error", "absolute_percentage_fraction"],
                  code_sha256=donor.sha256_file(Path(__file__)),
                  artifact_sha256={path.name: donor.sha256_file(path) for path in sorted(output.iterdir())},
                  wall_seconds=perf_counter() - start)
    donor.write_json(output / "validation_report.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("validation",), required=True)
    for option in ("run", "acceptance-receipt", "panel", "readiness", "donor-dir", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-threads", type=int, default=4)
    run_validation(parser.parse_args())


if __name__ == "__main__":
    main()
