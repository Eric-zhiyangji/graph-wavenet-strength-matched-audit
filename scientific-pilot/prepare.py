"""Verify the frozen donor and build the preregistered support panel on CUDA."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("baseline-reconstruction", "gpu-preflight", "engineering-validation")]

import train_donor as donor
from run_gpu_preflight import checked_hashes, check_adapter, server_receipt
from support_adapter import native_adaptive_support
from preflight_strength_audit import RANDOM_SEEDS, balance, compare, permuted_rows, read_road_data

RANDOM_ARMS = tuple(f"R{seed}" for seed in RANDOM_SEEDS)
ARMS = ("AA", "MM", *RANDOM_ARMS, "MA", "AM")
PLAN = ROOT / "refine-logs/EXPERIMENT_PLAN.md"


def load_json(path):
    return json.loads(path.read_text())


def verified_model(directory, device, threads, validation_access=True):
    config = load_json(donor.CONFIG_PATH)
    manifest = load_json(directory / "donor_manifest.json")
    checkpoint = directory / "donor_epoch_100.pth"
    checkpoint_sha = donor.sha256_file(checkpoint)
    donor.require(manifest["status"] == "complete" and manifest["epoch"] == 100
                  and manifest["checkpoint"] == checkpoint.name and not manifest["selection_uses_validation"]
                  and manifest["checkpoint_sha256"] == checkpoint_sha, "expected a verified formal donor")
    for name, key in (("run_config.json", "run_config_sha256"), ("split_receipt.json", "split_receipt_sha256")):
        donor.require(donor.sha256_file(directory / name) == manifest[key], f"source digest changed: {name}")
    run = load_json(directory / "run_config.json")
    donor.require(run["configuration"] == config and run["mode"] == "formal", "donor configuration changed")
    donor.require(torch.device(device).type == "cuda", "Pilot verification requires CUDA")
    actual_device = donor.configure_device(device, threads, config["seed"])
    scope = "smoke" if validation_access else "formal"
    windows, ranges, roads, split = donor.load_locked_inputs(config, scope)
    reference = load_json(directory / "split_receipt.json")
    donor.require(reference["allowed_speed_splits"] == ["train"] and reference["last_raw_speed_row_loaded"] == 23985
                  and not reference["test_speed_and_archives_accessed"]
                  and split["scaler_fit_from_training_inputs"] == reference["scaler_fit_from_training_inputs"]
                  and split["phys_support_sha256"] == reference["phys_support_sha256"]
                  and split["split_lock_sha256"] == reference["split_lock_sha256"]
                  and split["last_raw_speed_row_loaded"] == (27410 if validation_access else 23985)
                  and len(ranges["val"].indices()) == 3414, "donor and Pilot data receipts disagree")
    model = donor.make_model(config, roads, actual_device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    donor.require(all(torch.isfinite(t).all().item() for t in state.values()), "donor state is nonfinite")
    return model.eval(), actual_device, windows, ranges["val"].indices(), split, config, checkpoint_sha


def profile_matrix(reference, value, roads, directed):
    p = compare(reference, value, roads)
    off = value.copy()
    np.fill_diagonal(off, 0.0)
    first, second = directed
    p.update({
        "shape": list(value.shape), "nonzero": int(np.count_nonzero(value)),
        "row_sums": value.sum(1).tolist(), "column_sums": value.sum(0).tolist(),
        "diagonal": value.diagonal().tolist(),
        "off_mass_road_forward": float(off[first].sum() / off.sum()),
        "off_mass_road_backward": float(off[second].sum() / off.sum()),
        "singular_values": np.linalg.svd(value, compute_uv=False).tolist(),
    })
    return p


@torch.inference_mode()
def support_panel(model):
    a = native_adaptive_support(model)
    matrix = a.cpu().numpy().astype(np.float64)
    donor.require(np.all(np.isfinite(matrix)) and np.all(matrix > 0), "invalid donor support")
    _, roads = read_road_data(ROOT)
    directed = [g.detach().cpu().numpy() > 0 for g in model.supports]
    for road in directed:
        np.fill_diagonal(road, False)
    ref_square = (a @ a).cpu().numpy().astype(np.float64)
    original = profile_matrix(matrix, matrix, roads, directed)
    kernels = {"M": np.ones_like(matrix)}
    kernels.update({arm: permuted_rows(matrix, seed) for arm, seed in zip(RANDOM_ARMS, RANDOM_SEEDS)})
    tensors = {"A": a.cpu().numpy(), "A2": ref_square.astype(np.float32)}
    reports = {"A": {"fp32": original, "square_fp32": profile_matrix(ref_square, ref_square, roads, directed)}}
    for name, kernel in kernels.items():
        balanced, iterations = balance(kernel, matrix)
        candidate = torch.tensor(balanced, device=a.device, dtype=torch.float32)
        values = candidate.cpu().numpy().astype(np.float64)
        square = (candidate @ candidate).cpu().numpy().astype(np.float64)
        fp64 = compare(matrix, balanced, roads)
        fp32 = profile_matrix(matrix, values, roads, directed)
        sq = profile_matrix(ref_square, square, roads, directed)
        donor.require(np.isfinite(balanced).all() and np.isfinite(values).all() and np.isfinite(square).all()
                      and min(fp64["min"], fp32["min"], sq["min"]) > 0,
                      f"{name} positivity or finite gate failed")
        for audit, tolerance in ((fp64, 1e-10), (fp32, 1e-6)):
            donor.require(max(audit[key] for key in ("row_error", "column_error", "diagonal_error")) <= tolerance
                          and abs(audit["total"] - original["total"]) / original["total"] <= 1e-7,
                          f"{name} matching gate failed")
        donor.require(np.array_equal(values.diagonal(), matrix.diagonal())
                      and max(abs(v - 1) for v in sq["row_sum_range"]) <= 1e-6,
                      f"{name} diagonal or squared row normalization failed")
        entropy = abs(fp32["mean_off_row_entropy"] - original["mean_off_row_entropy"]) / np.log(len(values)-1)
        hhi = abs(fp32["median_off_row_hhi"] / original["median_off_row_hhi"] - 1)
        road = abs(fp32["off_mass_on_road_union"] - original["off_mass_on_road_union"])
        reports[name] = {
            "fp64_matching": fp64, "fp32": fp32, "square_fp32": sq, "iterations": iterations,
            "structure_gate": fp32["frobenius_off_relative"] >= .05 and fp32["mean_top5_overlap"] <= .90,
            "normalized_entropy_gap": float(entropy), "relative_median_hhi_gap": hhi,
            "road_union_gap": road,
            "similarity_gate": bool(entropy <= .03 and hhi <= .20 and road <= .02) if name != "M" else None,
        }
        tensors[name], tensors[name+"2"] = values.astype(np.float32), square.astype(np.float32)
    hashes = {name: hashlib.sha256(value.astype("<f4").tobytes()).hexdigest() for name, value in tensors.items()}
    return tensors, reports, hashes


def prepare(args):
    output = args.output.resolve()
    server = server_receipt(output)
    files = checked_hashes()
    files["gpu-preflight/run_gpu_preflight.py"] = donor.sha256_file(ROOT / "gpu-preflight/run_gpu_preflight.py")
    model, device, _, origins, split, config, checkpoint_sha = verified_model(
        args.donor_dir, args.device, args.cpu_threads)
    output.mkdir(parents=True, exist_ok=False)
    tensors, reports, hashes = support_panel(model)
    panel_path = output / "support_panel.npz"
    np.savez_compressed(panel_path, **tensors)
    structure = all(reports[arm]["structure_gate"] for arm in ("M", *RANDOM_ARMS))
    warnings = [arm for arm in RANDOM_ARMS if not reports[arm]["similarity_gate"]]
    parity = check_adapter(model, [p.clone() for p in model.supports], device, config["seed"])
    parity["checkpoint_role"] = "formal epoch-100 donor"
    result = {
        "status": "FAIL" if not structure else "WARN" if warnings else "PASS",
        "structure_gate": structure, "random_similarity_warnings": warnings, "no_real_forwards": True,
        "source_hashes": files, "plan_sha256": donor.sha256_file(PLAN),
        "code_sha256": {p.name: donor.sha256_file(p) for p in Path(__file__).parent.glob("*.py")},
        "checkpoint_sha256": checkpoint_sha, "split_lock_sha256": split["split_lock_sha256"],
        "origin_ids_sha256": donor.index_hash(origins), "validation_speed_prefix_sha256": split["raw_speed_prefix_sha256"],
        "validation_windows": len(origins), "panel_sha256": donor.sha256_file(panel_path), "matrix_sha256": hashes,
        "parity": parity, "matrix_diagnostics": reports, "server": server,
        "environment": donor.environment(device),
    }
    donor.write_json(output / "readiness.json", result)
    print(json.dumps({k: result[k] for k in ("status", "structure_gate", "random_similarity_warnings",
                                            "checkpoint_sha256", "validation_windows")}))
    donor.require(structure, "the preregistered structural gate failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-threads", type=int, default=4)
    prepare(parser.parse_args())
