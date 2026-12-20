"""Execute the validation-only frozen protocol, or check it using synthetic inputs."""
import argparse
import hashlib
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from prepare import ARMS, PLAN, RANDOM_ARMS, donor, load_json, server_receipt, verified_model
from pilot_statistics import summarize
from support_adapter import FrozenSupportAdapter, native_adaptive_support

BATCH_SIZE = 64


def make_arm(model, operators, name):
    if name == "AA":
        return model
    first, second = {"MM": ("M", "M2"), "MA": ("M", "A2"), "AM": ("A", "M2")}.get(name, (name, name+"2"))
    return FrozenSupportAdapter(model, operators[first], operators[second])


def terms(prediction, target):
    if prediction.shape != target.shape:
        raise ValueError("unexpected Graph WaveNet target shape")
    mask = torch.isfinite(target) & (target != 0)
    donor.require(bool((torch.isfinite(prediction) | ~mask).all()), "nonfinite prediction on an eligible label")
    error = torch.where(mask, (prediction - target).abs(), 0).to(torch.float64)
    denominator = torch.where(mask, target.abs(), 1).to(torch.float64)
    return torch.stack([v.sum(dim=(2, 3)) for v in (
        mask, error, error.square(), error / denominator)], dim=-1).cpu().numpy()


@torch.inference_mode()
def run_arm(model, operators, name, windows, origins, device):
    backbone = make_arm(model, operators, name)
    stack = backbone if name == "AA" else backbone.backbone
    accumulator = torch.zeros(2, device=device, dtype=torch.float64)

    def record_norm(module, args):
        channels = args[0].chunk(7, dim=1)[-2:]
        for i, x in enumerate(channels):
            accumulator[i] += torch.linalg.vector_norm(x, dtype=torch.float64).square()

    hook = stack.gconv[0].mlp.register_forward_pre_hook(record_norm)
    chunks, seconds = [], []
    torch.cuda.reset_peak_memory_stats(device)
    try:
        for start in range(0, len(origins), BATCH_SIZE):
            tick = donor.batch_clock(device)
            inputs, labels = windows.batch(origins[start:start+BATCH_SIZE], device)
            chunks.append(terms(donor.predicted_speed(backbone, inputs, windows.scaler), labels))
            seconds.append(donor.batch_clock(device)-tick)
    finally:
        hook.remove()
    result = np.concatenate(chunks)
    donor.require(result.shape == (len(origins), 12, 4), "origin or horizon lost")
    return result, {
        "batch_seconds": seconds, "wall_seconds": sum(seconds),
        "first_layer_adaptive_slot_frobenius_norm": accumulator.sqrt().cpu().tolist(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
    }


class SyntheticWindows:
    def __init__(self, device, seed, scaler):
        self.scaler = scaler
        generator = torch.Generator(device=device).manual_seed(seed)
        self.x = torch.randn((193, 2, 207, 12), device=device, generator=generator)
        self.y = torch.full((193, 12, 207, 1), 55., device=device)
        self.y[..., ::11, :] = 0

    def batch(self, origins, device):
        return self.x[origins.tolist()], self.y[origins.tolist()]


def synthetic_check(model, operators, device, windows, config):
    synthetic = SyntheticWindows(device, config["seed"], windows.scaler)
    timings = {}
    for name in ("AA", "MM"):
        _, timings[name] = run_arm(model, operators, name, synthetic, np.arange(193), device)
    for name in (x for x in ARMS if x not in ("AA", "MM")):
        run_arm(model, operators, name, synthetic, np.arange(2), device)
    # Exercise denominator weighting, random-loss averaging and the decision gate
    # with known artificial contrasts, independent of the synthetic model's outputs.
    known = np.zeros((600, 12, 4))
    known[..., 0], known[..., 1], known[..., 2], known[..., 3] = 4, 8, 16, .4
    tables = {name: known.copy() for name in ARMS}
    for name in ("MM", *RANDOM_ARMS):
        tables[name][..., 1] += .4
    timestamps = np.datetime64("2000-01-01T00:00") + np.arange(600) * np.timedelta64(5, "m")
    report, _ = summarize(tables, RANDOM_ARMS, timestamps)
    assert report["preregistered_decision"] == "propose_matched_retraining"
    assert abs(report["point_estimates_mph"]["R_mean"]-.1) < 1e-12
    one_day_blocks = report["primary_intervals_mph"]["288"]
    assert np.allclose(one_day_blocks, .1)
    samples = sum(mean(timings[name]["batch_seconds"][1:3]) * occurrences
                  for name, occurrences in (("AA", 1), ("MM", 8)))
    return {"synthetic_only": True, "stats_known_case": "PASS", "arm_routing": list(ARMS),
            "batch_probe": timings, "estimated_9x54_forward_seconds": samples * 54,
            "formal_pilot_executed": False}


def run(args):
    donor.require(__debug__ and args.cpu_threads > 0, "require assertions and positive threads")
    output = args.output.resolve()
    server = server_receipt(output)
    manifest = load_json(args.readiness_dir / "readiness.json")
    donor.require(manifest["structure_gate"] and manifest["status"] in ("PASS", "WARN"),
                  "support panel did not pass readiness gates")
    donor.require(donor.sha256_file(PLAN) == manifest["plan_sha256"], "registered plan changed")
    for name, digest in manifest["source_hashes"].items():
        donor.require(donor.sha256_file(donor.ROOT / name) == digest, f"source changed: {name}")
    for name, digest in manifest["code_sha256"].items():
        donor.require(donor.sha256_file(Path(__file__).with_name(name)) == digest, f"Pilot code changed: {name}")
    panel_path = args.readiness_dir / "support_panel.npz"
    donor.require(donor.sha256_file(panel_path) == manifest["panel_sha256"], "prepared panel changed")
    readiness_sha = donor.sha256_file(args.readiness_dir / "readiness.json")
    if args.mode == "pilot":
        donor.require(args.training_audit and args.synthetic_evidence, "accepted training and synthetic evidence are required")
        audit = load_json(args.training_audit)
        proof = load_json(args.synthetic_evidence)
        source_manifest = load_json(args.donor_dir / "donor_manifest.json")
        donor.require(audit["status"] == "PASS"
                      and audit["checkpoint_sha256"] == manifest["checkpoint_sha256"]
                      and audit["backups_sha256"]["donor_manifest.json"] == donor.sha256_file(args.donor_dir / "donor_manifest.json")
                      and audit["backups_sha256"]["events.jsonl"] == source_manifest["training_log_sha256"]
                      and audit["adam_steps"] == [37500], "accepted training evidence does not match donor")
        donor.require(proof["synthetic_only"] and not proof["formal_pilot_executed"]
                      and proof["readiness_sha256"] == readiness_sha
                      and proof["checkpoint_sha256"] == manifest["checkpoint_sha256"]
                      and proof["stats_known_case"] == "PASS" and proof["arm_routing"] == list(ARMS),
                      "Pilot synthetic evidence belongs to a different readiness run")
    model, device, windows, origins, split, config, checkpoint_sha = verified_model(
        args.donor_dir, args.device, args.cpu_threads, validation_access=args.mode == "pilot")
    donor.require(checkpoint_sha == manifest["checkpoint_sha256"]
                  and donor.index_hash(origins) == manifest["origin_ids_sha256"]
                  and split["split_lock_sha256"] == manifest["split_lock_sha256"]
                  and (args.mode == "synthetic"
                       or split["raw_speed_prefix_sha256"] == manifest["validation_speed_prefix_sha256"])
                  and donor.environment(device) == manifest["environment"]
                  and server["hostname"] == manifest["server"]["hostname"], "prepared donor/data/device differs")
    with np.load(panel_path, allow_pickle=False) as panel:
        digests = {name: hashlib.sha256(panel[name].astype("<f4").tobytes()).hexdigest() for name in panel.files}
        donor.require(digests == manifest["matrix_sha256"], "per-matrix support digests changed")
        operators = {name: torch.from_numpy(panel[name]).to(device) for name in panel.files}
    donor.require(torch.equal(operators["A"], native_adaptive_support(model)), "native adaptive support changed")
    output.mkdir(parents=True, exist_ok=False)
    if args.mode == "synthetic":
        result = synthetic_check(model, operators, device, windows, config)
        result.update({"readiness_sha256": readiness_sha, "checkpoint_sha256": checkpoint_sha,
                       "highest_raw_speed_row_loaded": split["last_raw_speed_row_loaded"]})
        donor.write_json(output / "synthetic_evidence.json", result)
        print(result["estimated_9x54_forward_seconds"])
        return
    tables, resources = {}, {}
    for name in ARMS:
        tables[name], resources[name] = run_arm(model, operators, name, windows, origins, device)
    first_target = split["split_lock"]["splits"]["val"]["first_target_local_clock"]
    start = np.datetime64(first_target) - np.timedelta64(5, "m")
    timestamps = start + np.arange(len(origins))*np.timedelta64(5, "m")
    report, diffs = summarize(tables, RANDOM_ARMS, timestamps)
    np.savez_compressed(output / "origin_statistics.npz", raw_origins=origins, timestamps=timestamps,
                        **{f"arm_{name}": table for name, table in tables.items()}, **diffs)
    donor.write_json(output / "pilot_report.json", report | {
        "resources": resources, "checkpoint_sha256": checkpoint_sha, "readiness_sha256":
        donor.sha256_file(args.readiness_dir / "readiness.json"), "validation_windows": len(origins),
        "random_similarity_warnings": manifest["random_similarity_warnings"],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "pilot"), required=True)
    parser.add_argument("--donor-dir", type=Path, required=True)
    parser.add_argument("--readiness-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-audit", type=Path)
    parser.add_argument("--synthetic-evidence", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-threads", type=int, default=4)
    run(parser.parse_args())
