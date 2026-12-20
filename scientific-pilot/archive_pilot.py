"""Archive the actual predictions while the locked validation runner scores them."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import run_pilot as pilot

donor = pilot.donor


def event(stream, kind, **fields):
    import json

    record = {"event": kind, "timestamp": datetime.now(timezone.utc).isoformat(), **fields}
    print(json.dumps(record, allow_nan=False), file=stream, flush=True)
    print(json.dumps(record, allow_nan=False), flush=True)


def run(args):
    output = args.output.resolve()
    donor.require(not output.exists(), "the Scientific Pilot output already exists")
    donor.require(donor.sha256_file(Path(pilot.__file__)) ==
                  pilot.load_json(args.readiness_dir / "readiness.json")["code_sha256"]["run_pilot.py"],
                  "prediction archive must wrap the locked Pilot entry")
    real_run_arm, real_terms = pilot.run_arm, pilot.terms
    completed = []
    started = perf_counter()

    def record_arm(model, operators, name, windows, origins, device):
        arm_start = perf_counter()
        shape = (len(origins), 12, 207)
        donor.require(len(origins) == 3414 and name == pilot.ARMS[len(completed)], "unexpected origin count or arm")
        receipts = output / "predictions_mph"
        receipts.mkdir(exist_ok=True)
        targets_path = output / "validation_targets_mph.npy"
        is_first = not completed
        if is_first:
            np.save(output / "raw_origins.npy", origins, allow_pickle=False)
            y = np.lib.format.open_memmap(targets_path, mode="w+", dtype="<f4", shape=shape)
        else:
            donor.require(np.array_equal(np.load(output / "raw_origins.npy", allow_pickle=False), origins),
                          "origin order changed")
            y = np.load(targets_path, mmap_mode="r", allow_pickle=False)
        path = receipts / f"{name}.npy"
        forecast = np.lib.format.open_memmap(path, mode="w+", dtype="<f4", shape=shape)
        offset = 0

        def capture(prediction, target):
            nonlocal offset
            result = real_terms(prediction, target)
            donor.require(prediction.dtype == target.dtype == torch.float32 and prediction.shape[1:] == (12, 207, 1),
                          "unexpected prediction capture axis or dtype")
            end = offset + prediction.shape[0]
            donor.require(end <= len(origins), "received extra predictions")
            labels = target[..., 0].detach().cpu().numpy()
            if is_first:
                y[offset:end] = labels
            else:
                donor.require(np.array_equal(y[offset:end], labels, equal_nan=True), "target labels changed by arm")
            forecast[offset:end] = prediction[..., 0].detach().cpu().numpy()
            offset = end
            return result

        with (output / "run_events.jsonl").open("a", encoding="utf-8") as log:
            event(log, "arm_start", arm=name, origins=len(origins))
            pilot.terms = capture
            try:
                table, runtime = real_run_arm(model, operators, name, windows, origins, device)
                donor.require(offset == len(origins), "missing archived predictions")
                forecast.flush()
                if is_first:
                    y.flush()
            finally:
                pilot.terms = real_terms
            runtime["arm_end_to_end_seconds"] = perf_counter() - arm_start
            runtime["includes_raw_prediction_capture"] = True
            completed.append(name)
            event(log, "arm_complete", arm=name, shape=list(shape),
                  arm_seconds=runtime["arm_end_to_end_seconds"],
                  batch_seconds=runtime["wall_seconds"], peak_allocated_bytes=runtime["peak_allocated_bytes"])
        return table, runtime

    pilot.run_arm = record_arm
    try:
        pilot.run(args)
        donor.require(tuple(completed) == pilot.ARMS, "expected exactly nine completed passes")
        inputs = {
            "donor_manifest": args.donor_dir / "donor_manifest.json",
            "training_audit": args.training_audit,
            "readiness": args.readiness_dir / "readiness.json",
            "synthetic_receipt": args.synthetic_evidence,
            "registered_plan": pilot.PLAN,
            "locked_pilot_entry": Path(pilot.__file__),
            "archive_wrapper": Path(__file__),
        }
        with (output / "run_events.jsonl").open("a", encoding="utf-8") as log:
            event(log, "nine_arm_pilot_complete", wall_seconds=perf_counter() - started)
        artifacts = {str(p.relative_to(output)): donor.sha256_file(p)
                     for p in sorted(output.rglob("*")) if p.is_file()}
        donor.write_json(output / "archive_receipt.json", {
            "completed_arms": completed,
            "end_to_end_seconds_including_checksum": perf_counter() - started,
            "locations": {k: str(v) for k, v in inputs.items()},
            "input_sha256": {k: donor.sha256_file(v) for k, v in inputs.items()},
            "output_sha256": artifacts,
            "prediction_units": "mph before masking",
            "prediction_dtype": "little-endian float32",
            "prediction_axes": ["chronological validation origin", "horizon 1–12", "locked 207-sensor order"],
            "sensor_ids": pilot.load_json(args.donor_dir / "split_receipt.json")["sensor_ids"],
        })
    finally:
        pilot.run_arm, pilot.terms = real_run_arm, real_terms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor-dir", type=Path, required=True)
    parser.add_argument("--readiness-dir", type=Path, required=True)
    parser.add_argument("--training-audit", type=Path, required=True)
    parser.add_argument("--synthetic-evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.set_defaults(mode="pilot")
    run(parser.parse_args())
