"""Audit the copied formal training artifacts without opening any speed data."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baseline-reconstruction"))
import train_donor as donor


def load(path):
    return json.loads(path.read_text())


def audit(directory):
    manifest = load(directory / "donor_manifest.json")
    run = load(directory / "run_config.json")
    split = load(directory / "split_receipt.json")
    checkpoint = directory / "donor_epoch_100.pth"
    for filename, key in (
        ("donor_epoch_100.pth", "checkpoint_sha256"), ("events.jsonl", "training_log_sha256"),
        ("run_config.json", "run_config_sha256"), ("split_receipt.json", "split_receipt_sha256"),
    ):
        donor.require(donor.sha256_file(directory / filename) == manifest[key], f"manifest mismatch: {filename}")
    donor.require(manifest["status"] == "complete" and manifest["epoch"] == 100
                  and manifest["checkpoint"] == checkpoint.name and not manifest["selection_uses_validation"],
                  "checkpoint selection mismatch")
    config = load(donor.CONFIG_PATH)
    donor.require(run["configuration"] == config and run["mode"] == "formal"
                  and run["protocol_sha256"] == donor.sha256_file(donor.CONFIG_PATH)
                  and run["environment"]["device"] == "cuda:0"
                  and run["environment"]["deterministic_algorithms"] and config["seed"] == 20261217,
                  "run configuration mismatch")
    imports = {"train_donor.py": ROOT / "baseline-reconstruction/train_donor.py",
               "split_protocol.py": ROOT / "engineering-validation/split_protocol.py",
               "util.py": ROOT / "util.py", "model.py": ROOT / "model.py"}
    donor.require(run["code_sha256"] == {key: donor.sha256_file(path) for key, path in imports.items()},
                  "training code hashes mismatch")
    bound = {k: v for k, v in run.items() if k not in ("run_signature", "created_at", "command")}
    signature = hashlib.sha256(json.dumps(bound, sort_keys=True, allow_nan=False).encode()).hexdigest()
    donor.require(signature == manifest["run_signature"] == run["run_signature"], "run identity mismatch")
    locked = load(donor.LOCK_PATH)
    fitted = split["scaler_fit_from_training_inputs"]
    donor.require(split["split_lock"] == locked and split["allowed_speed_splits"] == ["train"]
                  and split["split_lock_sha256"] == config["split_lock_sha256"] == donor.sha256_file(donor.LOCK_PATH)
                  and split["raw_speed_prefix_sha256"] == config["raw_speed_prefix_float64_le"]["formal"]["sha256"]
                  and split["last_raw_speed_row_loaded"] == locked["splits"]["train"]["last_target_index"] == 23985
                  and not split["test_speed_and_archives_accessed"]
                  and not any(locked["after_trim_target_overlaps"].values())
                  and all(math.isclose(v, locked["scaler_train_inputs_only"][k], rel_tol=0, abs_tol=1e-10)
                          for k, v in fitted.items()) and fitted["last_input_index"] == 23973,
                  "training data or scaler scope mismatch")

    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    counts = Counter(e["event"] for e in events)
    donor.require(counts == {"train_batch": 37500, "formal_epoch_prepared": 100,
                            "formal_epoch_complete": 100, "run_start": 1, "run_inputs_ready": 1,
                            "formal_donor_saved": 1}, "unexpected event counts, event types, or failure")
    complete = [e for e in events if e["event"] == "formal_epoch_complete"]
    prepared = [e for e in events if e["event"] == "formal_epoch_prepared"]
    donor.require([e["epoch"] for e in complete] == [e["epoch"] for e in prepared] == list(range(1,101))
                  and events[0]["event"] == "run_start" and events[0]["mode"] == "formal"
                  and not events[0]["resume"] and events[-1]["event"] == "formal_donor_saved"
                  and events[-1]["epoch"] == 100 and events[-1]["file"] == checkpoint.name,
                  "epoch or run boundary mismatch")
    donor.verify_commits(directory / "events.jsonl", manifest["committed_epochs"], 100, 375)
    by_epoch = defaultdict(list)
    for e in events:
        if e["event"] == "train_batch":
            donor.require(e["samples"] == 64 and e["valid_targets"] > 0 and e["lr"] == .001
                          and all(math.isfinite(e[k]) and e[k] >= 0 for k in
                                  ("seconds", "mae_mph", "gradient_norm_before_clip")), "invalid batch")
            by_epoch[e["epoch"]].append(e)
    rows = []
    for pre, end, commit in zip(prepared, complete, manifest["committed_epochs"]):
        batches = by_epoch[end["epoch"]]
        count = sum(e["valid_targets"] for e in batches)
        loss = sum(e["mae_mph"] * e["valid_targets"] for e in batches) / count
        donor.require(end["attempt"] == pre["attempt"] == commit["attempt"]
                      and end["updates"] == pre["updates"] == len(batches) == 375
                      and math.isclose(end["train_masked_mae_mph"], loss, rel_tol=1e-12)
                      and math.isclose(pre["train_masked_mae_mph"], loss, rel_tol=1e-12)
                      and all(math.isfinite(end[k]) and end[k] >= 0 for k in
                              ("wall_seconds", "train_seconds", "checkpoint_seconds")),
                      f"invalid epoch summary: {end['epoch']}")
        rows.append({"epoch": end["epoch"], "train_masked_mae_mph": loss,
                     "wall_seconds": end["wall_seconds"], "train_seconds": end["train_seconds"],
                     "checkpoint_seconds": end["checkpoint_seconds"], "updates": len(batches)})

    exported = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restart = torch.load(directory / "latest.resume.pt", map_location="cpu", weights_only=True)
    donor.require(restart["epoch"] == 100 and restart["mode"] == "formal" and restart["run_signature"] == signature
                  and restart["committed_epochs"] == manifest["committed_epochs"]
                  and exported.keys() == restart["model"].keys()
                  and all(torch.isfinite(v).all() and torch.equal(v, restart["model"][k]) for k, v in exported.items()),
                  "final tensors disagree with committed restart")
    steps = sorted({int(item["step"].item()) for item in restart["optimizer"]["state"].values()})
    bn = [int(v.item()) for k, v in exported.items() if k.endswith("num_batches_tracked")]
    donor.require(steps == [37500] and bn == [37500] * 8 and len(exported) == 128, "update counters disagree")
    first, last = rows[0], rows[-1]
    summary = {
        "status": "PASS", "counts": dict(counts), "adam_steps": steps, "bn_updates": bn,
        "wall_seconds_start_to_export": (datetime.fromisoformat(events[-1]["timestamp"]) -
                                         datetime.fromisoformat(events[0]["timestamp"])).total_seconds(),
        "sum_epoch_wall_seconds": sum(row["wall_seconds"] for row in rows),
        "sum_train_seconds": sum(row["train_seconds"] for row in rows),
        "first": first, "last": last, "minimum_training_mae": min(rows, key=lambda row: row["train_masked_mae_mph"]),
        "last_ten_mae_range": [min(row["train_masked_mae_mph"] for row in rows[-10:]),
                              max(row["train_masked_mae_mph"] for row in rows[-10:])],
        "checkpoint_sha256": manifest["checkpoint_sha256"], "last_training_target_row": 23985,
        "last_scaler_input_row": 23973, "source_sha256": run["code_sha256"],
        "backups_sha256": {p.name: donor.sha256_file(p) for p in sorted(directory.iterdir()) if p.is_file()},
    }
    return summary, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result, epochs = audit(args.backup)
    donor.write_json(args.output / "training_audit.json", result)
    with (args.output / "epoch_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(epochs[0]))
        writer.writeheader()
        writer.writerows(epochs)
