"""Separate G2/G3 donor, A/M graph, refit and validation entry points."""
import argparse
import logging
from pathlib import Path
import shlex
import sys
from time import perf_counter
import uuid

import numpy as np
import torch

from protocol import ARMS, LOCKS, REFERENCE, ROOT, Group, attest, bound, fresh, read, require, sha, verify_locks, work_root, write

sys.path[:0] = [str(ROOT / name) for name in ("fixed-support-training", "refine-logs", "engineering-validation",
                                             "fixed-support-training/formal-metrla-seed20261218")]
import train_refit as refit
import validate_refit as validate
import audit_completed_refit as audit
from preflight_strength_audit import balance, compare
from support_adapter import FrozenSupportAdapter, native_adaptive_support

audit.refit = refit  # The standalone auditor binds this backend only in its CLI.
donor = refit.donor
GRAPH_NAMES = ("A", "A2", "M", "M2")
DONOR_WEIGHT = "donor_epoch_100.pth"
REFIT_WEIGHT = "refit_epoch_100.pth"
SECOND_ORDER_ACCEPTANCE = "second-order-acceptance-v1.0"
SECOND_ORDER_TOLERANCE = 1e-6
LOGGER = logging.getLogger(__name__)
G2_BRIDGE_VERSION = "g2-producer-consumer-bridge-v1"
G2_BRIDGE_REGISTRATION = "G2_PRODUCER_CONSUMER_VERSION_BRIDGE.json"
G2_PRODUCER_SHA = "04bb86897ca7cb3e2a59de104ae172d2db95d27f2ca027e75457e1c8cc1b984c"
G2_BINDING_FIX_SHA = "4fa77bb4f03cf98efe6adb8b184707a43f1f9369305a26bb159173c3e57d9f16"
G2_DONOR_SIGNATURE = "ded5d5cf0223c680da0b7f004437199db310d6ccd10fe74f4c761607eb88f95e"
G2_HISTORICAL_INPUTS = {
    "donor/donor_epoch_100.pth": "f2d221120753b105da0d7a3addc3cd0f67877dad65d768b2aaf2560b38d7f115",
    "donor/donor_manifest.json": "181e52e68e718985c38b1d4de1faf4912e0ff20760530eb23d68a436ae21b2e0",
    "donor/run_config.json": "492102543e72327b9d9a670a984faac3d8ad44d722f09076ab5edc402eb1199e",
    "donor/split_receipt.json": "404ca9eab9f2daf4370a5a15dd30339be8c1f0fde909361096e480a2c1dbcb9b",
    "donor/events.jsonl": "bdb2026baa87a56c24ef5402eeebe28fdde457b3c2be77363a06ba374182715f",
    "donor/stage_receipt.json": "bd6e3e60b98570260661057f5fcbab34501170d5c7e5bfd4c91eff01d38ed408",
    "graph/supports.npz": "2935589863cd88241dff0af31e1d2dc908a3c5579efbd7c174b01926e9713c8f",
    "graph/graph_receipt.json": "6ac7f9f52e4affe95dd3e0a648741846b366af00f0bbe94c7870a2999ba321ea",
    "graph/stage_receipt.json": "9e87edf6be62e26fa2a987b9941abb4a6ba2fca6a09ff419a6c855b0ecb3be6c",
    "graph/graph_audit.json": "4b5a431306c73a79c9b5fc615db0e8ef5f2e3f4c603bb6995f2f44ff2e1f6509",
}


def runner_sha():
    return sha(Path(__file__))


def reference():
    return read(ROOT / REFERENCE)


def verify_g2_bridge_version(group, producer, consumer, allowed):
    require(allowed and group == Group("G2", 20261219, 20261220) and producer == G2_PRODUCER_SHA,
            "unregistered producer or group for G2 version bridge")
    path = Path(__file__).resolve().with_name(G2_BRIDGE_REGISTRATION)
    registered = read(bound(path, path))
    require(registered == {"bridge_version": G2_BRIDGE_VERSION, "group": group.receipt(),
            "producer_runner_sha256": producer, "binding_fix_runner_sha256": G2_BINDING_FIX_SHA,
            "consumer_runner_sha256": consumer}, "G2 bridge consumer does not match release registration")
    return {"version": G2_BRIDGE_VERSION, "registration_sha256": sha(path),
            "historical_artifact_sha256": dict(G2_HISTORICAL_INPUTS)}


def attest_g2_history(group_root, stage):
    for name, digest in G2_HISTORICAL_INPUTS.items():
        if name.startswith(stage + "/"):
            path = group_root / name
            attest(bound(path, path), digest)


def training_inputs(config):
    windows, ranges, roads, receipt = donor.load_locked_inputs(config, "formal")
    origins = ranges["train"].indices()
    require(receipt == reference() and len(origins) == 23963, "training prefix, scaler or roads differ from lock")
    require(config["epochs"] == 100 and config["selection"] == {"strategy": "fixed_epoch", "epoch": 100,
            "early_stopping": False, "formal_validation": "held_out"} and config["batch_size"] == 64,
            "training allocation differs")
    return windows, origins, roads, receipt


def build_donor(args, group, output, device):
    config = group.donor_config
    windows, origins, roads, receipt = training_inputs(config)
    model = donor.make_model(config, roads, device)
    optimizer = donor.make_optimizer(config, model)
    shuffle = np.random.RandomState(group.donor_seed)
    order = refit.initial_order(origins, config["batch_size"])
    require(len(order) == 24000, "wrong number of padded training origins")
    output.mkdir(parents=True)
    execution = {"group": group.receipt(), "mode": "formal", "configuration": config, "source_sha256": LOCKS,
                 "runner_sha256": runner_sha(), "environment": donor.environment(device)}
    bound_config, signature = donor.run_identity(execution, output / "run_config.json", False)
    write(output / "run_config.json", bound_config | {"run_signature": signature, "command": shlex.join(sys.argv)})
    write(output / "split_receipt.json", receipt)
    with (output / "events.jsonl").open("x") as stream:
        events = donor.Events(stream, uuid.uuid4().hex)
        events.emit("multiseed_donor_start", group=group.receipt())
        donor.run_formal(model, optimizer, shuffle, order, windows, config, device, signature, output, events, False)


def load_donor(args, group, group_root, *, allow_g2_bridge=False):
    path = bound(args.donor_checkpoint, group_root / "donor" / DONOR_WEIGHT)
    attest(path, args.donor_sha256)
    manifest = read(path.with_name("donor_manifest.json"))
    require(manifest["status"] == "complete" and manifest["epoch"] == 100 and manifest["checkpoint"] == path.name
            and manifest["checkpoint_sha256"] == args.donor_sha256 and manifest["selection_uses_validation"] is False,
            "donor was not selected at the fixed final epoch")
    for name in ("run_config", "split_receipt", "training_log"):
        filename = "events.jsonl" if name == "training_log" else f"{name}.json"
        attest(path.with_name(filename), manifest[f"{name}_sha256"])
    record = read(path.with_name("run_config.json"))
    require(record["mode"] == "formal" and record["group"] == group.receipt() and record["configuration"] == group.donor_config
            and record["source_sha256"] == LOCKS
            and record["run_signature"] == manifest["run_signature"], "wrong donor group, seed, configuration or source")
    producer, consumer = record["runner_sha256"], runner_sha()
    if producer != consumer:
        verify_g2_bridge_version(group, producer, consumer, allow_g2_bridge)
        attest_g2_history(group_root, "donor")
        stage = read(group_root / "donor/stage_receipt.json")
        require(record["run_signature"] == G2_DONOR_SIGNATURE and stage["status"] == "complete"
                and stage["stage"] == "donor" and stage["group"] == group.receipt()
                and stage["entry_sha256"] == producer, "registered G2 donor provenance differs")
    require(read(path.with_name("split_receipt.json")) == reference(), "donor used a different split")
    donor.verify_commits(path.with_name("events.jsonl"), manifest["committed_epochs"], 100, 375)
    return path, manifest, record


def physical_roads():
    attest(donor.ROAD_PATH, reference()["road_graph_sha256"])
    ids, _, roads = donor.load_adj(donor.ROAD_PATH, "doubletransition")
    require(list(ids) == reference()["sensor_ids"] and len(roads) == 2
            and [refit.matrix_hash(road) for road in roads] == reference()["phys_support_sha256"],
            "physical graph or sensor order differs from lock")
    return tuple(np.asarray(road, dtype=np.float32) for road in roads)


def second_order_diagnostics(arm, first_fp32, square_fp32, device):
    require(not torch.is_autocast_enabled(device.type), "second-order support audit requires FP32 without autocast")
    deployed = torch.as_tensor(first_fp32, device=device)
    first, square = first_fp32.astype(np.float64), square_fp32.astype(np.float64)
    reference = first @ first
    delta = square - reference
    error = float(np.max(np.abs(delta)))
    require(error <= SECOND_ORDER_TOLERANCE,
            f"{arm}2 second-order support FP64 reference error {error:.17g} exceeds {SECOND_ORDER_TOLERANCE:g}")
    require(np.array_equal(square_fp32, (deployed @ deployed).cpu().numpy()),
            f"{arm}2 second-order support is not the direct PyTorch FP32 square")
    row_sums = square.sum(axis=1)
    deviations = np.abs(row_sums - 1.)
    row = int(np.argmax(deviations))
    max_deviation = float(deviations[row])
    row_warning = max_deviation > SECOND_ORDER_TOLERANCE
    require(arm == "A" or not row_warning,
            f"{arm}2 second-order support row {row} deviation {max_deviation:.17g} exceeds {SECOND_ORDER_TOLERANCE:g}")
    first_row_sums = first.sum(axis=1)
    ref_row_sum = float(reference[row].sum())
    rounding = float(delta[row].sum())
    if row_warning:
        # For the worst row, (S^2)1 - 1 = (S1 - 1) + S(S1 - 1), plus FP32 product rounding.
        inherited = first_row_sums - 1.
        explained = inherited[row] + first[row] @ inherited + rounding
        require(abs((row_sums[row] - 1.) - explained) <= 8 * len(first) * np.finfo(np.float64).eps,
                f"{arm}2 unexplained second-order support row deviation at row {row}")
    return {"square_max_abs_error": error, "direct_fp32_square_exact": True,
            "row_sum_status": "WARNING" if row_warning else "PASS", "row_sum_max_abs_error": max_deviation,
            "row_index_zero_based": row, "first_order_row_sum": float(first_row_sums[row]),
            "fp32_square_row_sum": float(row_sums[row]), "fp64_reference_square_row_sum": ref_row_sum,
            "fp32_rounding_signed_row_error": rounding}


@torch.inference_mode()
def graph_diagnostics(arrays, roads, max_entropy64, device=torch.device("cpu")):
    n = len(roads[0])
    require(tuple(arrays) == GRAPH_NAMES, "graph archive must contain A/M and their squares only")
    require(all(a.shape == (n, n) and a.dtype == np.float32 and np.isfinite(a).all() and (a > 0).all()
                for a in arrays.values()), "nonpositive, nonfinite or non-FP32 support")
    a, m = (arrays[role].astype(np.float64) for role in ("A", "M"))
    road_mask = ((roads[0] > 0) | (roads[1] > 0)) & ~np.eye(n, dtype=bool)
    reports = {"M_fp64": compare(a, max_entropy64, road_mask), "M_fp32": compare(a, m, road_mask)}
    for key, tol in (("M_fp64", 1e-10), ("M_fp32", 1e-6)):
        report = reports[key]
        require(max(report[k] for k in ("row_error", "column_error", "diagonal_error")) <= tol
                and abs(report["total"] - a.sum()) / a.sum() <= 1e-7, "graph strength or total does not match A")
    require(np.array_equal(a.diagonal(), m.diagonal()) and np.array_equal(m, max_entropy64.astype(np.float32)),
            "diagonal or maximum-entropy support differs")
    require(reports["M_fp32"]["frobenius_off_relative"] >= .05
            and reports["M_fp32"]["mean_top5_overlap"] <= .90, "alternative graph structure gate failed")
    require(np.max(np.abs(a.sum(1) - 1)) <= 1e-6, "A is not row stochastic")
    a2 = arrays["A2"].astype(np.float64)
    for arm in ARMS:
        key = arm + "2"
        audit = second_order_diagnostics(arm, arrays[arm], arrays[key], device)
        reports[key] = compare(a2, arrays[key].astype(np.float64), road_mask) | audit
    if reports["A2"]["row_sum_status"] == "WARNING":
        metrics = reports["A2"]
        LOGGER.warning("A2 row-sum deviation %.17g exceeds %.1g at zero-based row %d; first-order row sum %.17g; "
                       "FP64 reference square row sum %.17g; signed FP32 rounding error %.17g",
                       metrics["row_sum_max_abs_error"], SECOND_ORDER_TOLERANCE, metrics["row_index_zero_based"],
                       metrics["first_order_row_sum"], metrics["fp64_reference_square_row_sum"],
                       metrics["fp32_rounding_signed_row_error"])
    return reports


@torch.inference_mode()
def am_graphs(model, roads):
    a = native_adaptive_support(model)
    reference_a = a.cpu().numpy().astype(np.float64)
    m, iterations = balance(np.ones_like(reference_a), reference_a)
    b = torch.as_tensor(m, device=a.device, dtype=torch.float32)
    arrays = {"A": a.cpu().numpy(), "A2": (a @ a).cpu().numpy(), "M": b.cpu().numpy(), "M2": (b @ b).cpu().numpy()}
    return arrays, graph_diagnostics(arrays, roads, m, a.device) | {"IPF_iterations": iterations}


def build_graph(args, group, group_root, output, device):
    checkpoint, manifest, record = load_donor(args, group, group_root)
    roads = physical_roads()
    model = donor.make_model(group.donor_config, roads, device).eval()
    state = audit.load_checkpoint(checkpoint)
    require(all_finite_state(state), "donor state is not finite FP32")
    model.load_state_dict(state, strict=True)
    arrays, diagnostics = am_graphs(model, roads)
    first, second = (torch.as_tensor(arrays[name], device=device) for name in ("A", "A2"))
    adapter = FrozenSupportAdapter(model, first, second)
    random = torch.Generator(device=device).manual_seed(2026121712)
    with torch.inference_mode():
        for size in (1, 3):
            x = torch.randn(size, 2, 207, 13, generator=random, device=device)
            torch.testing.assert_close(model(x), adapter(x), rtol=1e-5, atol=1e-6)
    output.mkdir(parents=True)
    panel = output / "supports.npz"
    np.savez_compressed(panel, **arrays)
    write(output / "graph_receipt.json", {"status": "PASS", "group": group.receipt(), "donor_sha256": sha(checkpoint),
          "donor_manifest_sha256": sha(checkpoint.with_name("donor_manifest.json")), "donor_run_signature": record["run_signature"],
          "runner_sha256": runner_sha(), "panel_sha256": sha(panel), "matrix_sha256": {k: refit.matrix_hash(a) for k, a in arrays.items()},
          "second_order_acceptance": SECOND_ORDER_ACCEPTANCE, "square_device_type": device.type,
          "physical_graph_sha256": reference()["phys_support_sha256"], "diagnostics": diagnostics, "p0_synthetic_sizes": [1, 3]})


def load_graph(args, group, group_root, roads, checkpoint, run_record, device, *, allow_g2_bridge=False):
    panel = bound(args.graph_path, group_root / "graph/supports.npz")
    attest(panel, args.graph_sha256)
    g = read(panel.with_name("graph_receipt.json"))
    require(g["status"] == "PASS" and g["group"] == group.receipt()
            and g.get("second_order_acceptance") == SECOND_ORDER_ACCEPTANCE and g.get("square_device_type") == device.type
            and g["panel_sha256"] == args.graph_sha256 and g["donor_sha256"] == args.donor_sha256
            and g["donor_manifest_sha256"] == sha(checkpoint.with_name("donor_manifest.json"))
            and g["donor_run_signature"] == run_record["run_signature"]
            and g["physical_graph_sha256"] == reference()["phys_support_sha256"], "graph receipt does not match donor or group")
    producer, consumer = g["runner_sha256"], runner_sha()
    donor_producer = run_record.get("runner_sha256", consumer)
    require(donor_producer == producer, "donor and graph producers differ")
    legacy_provenance = {"group": group.receipt(), "donor_sha256": args.donor_sha256, "graph_sha256": args.graph_sha256,
                         "graph_receipt_sha256": sha(panel.with_name("graph_receipt.json")), "runner_sha256": producer}
    bridge = None
    if producer != consumer:
        bridge = verify_g2_bridge_version(group, producer, consumer, allow_g2_bridge)
        attest_g2_history(group_root, "donor")
        attest_g2_history(group_root, "graph")
        require(checkpoint == group_root / "donor" / DONOR_WEIGHT
                and run_record == read(group_root / "donor/run_config.json")
                and run_record["run_signature"] == G2_DONOR_SIGNATURE, "registered G2 donor provenance differs")
        stage = read(panel.with_name("stage_receipt.json"))
        audit_receipt = read(panel.with_name("graph_audit.json"))
        recorded_donor = {Path(name).name: digest for name, digest in G2_HISTORICAL_INPUTS.items() if name.startswith("donor/")}
        recorded_graph = {name: {"sha256": G2_HISTORICAL_INPUTS[f"graph/{name}"],
                                 "bytes": panel.with_name(name).stat().st_size}
                          for name in ("supports.npz", "graph_receipt.json", "stage_receipt.json")}
        require(stage["status"] == "complete" and stage["stage"] == "graph" and stage["group"] == group.receipt()
                and stage["entry_sha256"] == producer and audit_receipt["audit_status"] == "PASS"
                and audit_receipt["group"] == group.receipt() and audit_receipt["checkpoint"] == str(checkpoint)
                and audit_receipt["output"] == str(panel.parent) and audit_receipt["donor_run_signature"] == G2_DONOR_SIGNATURE
                and audit_receipt["source_sha256"] == LOCKS and audit_receipt["graph_receipt"] == g
                and audit_receipt["donor_inputs"] == recorded_donor and audit_receipt["files"] == recorded_graph
                and audit_receipt["stage_receipt"] == stage and audit_receipt["reloaded_archive_provenance"] == legacy_provenance,
                "registered G2 graph audit provenance differs")
    with np.load(panel, allow_pickle=False) as archive:
        require(tuple(archive.files) == GRAPH_NAMES, "only A/M supported")
        matrices = {name: archive[name] for name in GRAPH_NAMES}
    require(g["matrix_sha256"] == {k: refit.matrix_hash(a) for k, a in matrices.items()}, "matrix SHA-256 differs")
    a = matrices["A"].astype(np.float64)
    entropy, _ = balance(np.ones_like(a), a)
    graph_diagnostics(matrices, roads, entropy, device)
    provenance = legacy_provenance | {"runner_sha256": consumer,
                 "producer_consumer": {"producer_runner_sha256": producer, "consumer_runner_sha256": consumer, "bridge": bridge}}
    return matrices, provenance


def batch_replay(origins, config):
    order = refit.initial_order(origins, config["batch_size"])
    shuffle = np.random.RandomState(config["seed"])
    hashes = []
    for _ in range(config["epochs"]):
        order = order[shuffle.permutation(len(order))]
        hashes.append(donor.index_hash(order))
    name, values, cursor, gaussian, variance = shuffle.get_state()
    return hashes, order, (name, values.tolist(), cursor, gaussian, variance)


def training_pair_audit(output, group, specification, receipt, matrices, initial, origins, pair):
    order_hashes, order, shuffle = batch_replay(origins, specification["configuration"])
    audits, paired_rng, paired_counts = {}, [], []
    require(pair["group"] == group.receipt(), "refit audit group differs")
    for arm in ARMS:
        require(pair["arms"][arm]["epoch_orders"] == order_hashes, "batch order differs from deterministic replay")
        log = output / arm / "events.jsonl"
        _, _, events, counts = audit.audit_log(log, arm, order_hashes)
        result, rng = audit.audit_checkpoint(output / arm, arm, pair, specification, receipt, matrices, initial, order, shuffle, events)
        audits[arm] = result | {"events_sha256": sha(log)}
        paired_rng.append(rng)
        paired_counts.append(counts)
    require(audit.same(*paired_rng) and paired_counts[0] == paired_counts[1], "A/M RNG or valid-label counts diverged")
    require(pair["arms"]["A"]["trainable_shapes"] == pair["arms"]["M"]["trainable_shapes"], "A/M parameter layouts differ")
    return {"status": "PASS", "group": group.receipt(), "arms": audits, "shared_batch_order": True,
            "initial_tensors_and_final_rng_verified": True}


def build_refit(args, group, group_root, output, device):
    checkpoint, _, record = load_donor(args, group, group_root, allow_g2_bridge=True)
    config = group.refit_config
    roads = physical_roads()
    matrices, provenance = load_graph(args, group, group_root, roads, checkpoint, record, device, allow_g2_bridge=True)
    windows, origins, loaded_roads, receipt = training_inputs(config)
    require(all(np.array_equal(expected, actual) for expected, actual in zip(roads, loaded_roads)),
            "training and archived physical graphs differ")
    output.mkdir(parents=True)
    specification, initial = refit.register_pair(output, config, roads, matrices, provenance, receipt, device)
    pair = {"status": "complete", "group": group.receipt(), "epoch": 100, "selected_using_validation": False,
            "producer_consumer": provenance["producer_consumer"],
            "arms": {arm: refit.train_arm(output / arm, arm, specification, initial, config, roads, matrices,
                                          windows, origins, device, False) for arm in ARMS}}
    accepted = training_pair_audit(output, group, specification, receipt, matrices, initial, origins, pair)
    write(output / "pair_manifest.json", pair)
    write(output / "acceptance.json", accepted | {"producer_consumer": provenance["producer_consumer"],
                                                 "pair_manifest_sha256": sha(output / "pair_manifest.json"),
                                                 "run_config_sha256": sha(output / "run_config.json")})


def all_finite_state(state):
    return all(isinstance(v, torch.Tensor) and bool(torch.isfinite(v).all())
               and (not v.is_floating_point() or v.dtype == torch.float32) for v in state.values())


def load_fixed_checkpoint(path, expected_path, digest, config, roads, matrices, arm, shapes, device):
    attest(bound(path, expected_path), digest)
    state = audit.load_checkpoint(path)
    require(all_finite_state(state), "refit must be a finite FP32 final state")
    first, second = matrices[arm], matrices[arm+"2"]
    model = refit.FixedSupportGraphWaveNet(config, roads, first, second)
    model.load_state_dict(state, strict=True)
    require(refit.trainable_signature(model) == shapes, "wrong checkpoint parameter layout")
    model.to(device).requires_grad_(False).eval()
    refit.verify_graphs(model, roads, first, second)
    return model


def load_refit_pair(args, group, group_root, matrices, roads, provenance, device):
    directory = group_root / "refit"
    acceptance = read(directory / "acceptance.json")
    require(acceptance["status"] == "PASS" and acceptance["group"] == group.receipt(), "accepted pair group differs")
    pair = read(attest(directory / "pair_manifest.json", acceptance["pair_manifest_sha256"]))
    spec = read(attest(directory / "run_config.json", acceptance["run_config_sha256"]))
    require(pair["status"] == "complete" and pair["epoch"] == 100 and pair["group"] == group.receipt()
            and pair["selected_using_validation"] is False and tuple(pair["arms"]) == ARMS
            and spec["mode"] == refit.MODE and spec["arms"] == list(ARMS)
            and spec["configuration"] == group.refit_config and spec["sources"] == provenance
            and read(directory / "split_receipt.json") == reference(), "wrong accepted fixed support pair or upstream hashes")
    require(pair.get("producer_consumer") == acceptance.get("producer_consumer") == provenance["producer_consumer"],
            "paired checkpoint producer/consumer provenance differs")
    attest(directory / "initial_backbone.pt", spec["initial_sha256"])
    models = {}
    for arm in ARMS:
        digest, path = getattr(args, f"{arm.lower()}_sha256"), getattr(args, f"{arm.lower()}_checkpoint")
        info = pair["arms"][arm]
        require(info["checkpoint_sha256"] == acceptance["arms"][arm]["checkpoint_sha256"] == digest
                and info["updates"] == 37500, f"wrong final {arm} checkpoint for this group")
        models[arm] = load_fixed_checkpoint(path, directory / arm / REFIT_WEIGHT, digest, group.refit_config,
                                            roads, matrices, arm, info["trainable_shapes"], device)
    return models, acceptance


def run_validation(args, group, group_root, output, device):
    checkpoint, _, record = load_donor(args, group, group_root, allow_g2_bridge=True)
    roads = physical_roads()
    matrices, provenance = load_graph(args, group, group_root, roads, checkpoint, record, device, allow_g2_bridge=True)
    models, acceptance = load_refit_pair(args, group, group_root, matrices, roads, provenance, device)
    windows, origins, timestamps, split = validate.validation_inputs(group.refit_config, reference())
    require(split["allowed_speed_splits"] == ["train", "val"] and split["last_raw_speed_row_loaded"] == 27410
            and split["test_speed_and_archives_accessed"] is False, "validation cannot cross the authorized speed boundary")
    output.mkdir(parents=True)
    result = validate.run_pair(models, windows, origins, timestamps, output, device)
    write(output / "validation_report.json", result | {"status": "complete", "mode": "validation_only",
          "group": group.receipt(), "arms_selected": list(ARMS), "split_receipt": split, "environment": donor.environment(device),
          "provenance": provenance | {"pair_manifest_sha256": acceptance["pair_manifest_sha256"],
                                       "refit_acceptance_sha256": sha(group_root / "refit/acceptance.json"),
                                       "matrix_sha256": {key: refit.matrix_hash(value) for key, value in matrices.items()},
                                       "refit_checkpoint_sha256": {arm: acceptance["arms"][arm]["checkpoint_sha256"] for arm in ARMS}},
          "artifact_sha256": {file.name: sha(file) for file in sorted(output.iterdir())}})


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-root", type=Path, required=True)
    p.add_argument("--group-id", choices=("G2", "G3"), required=True)
    p.add_argument("--donor-seed", type=int, required=True)
    p.add_argument("--refit-seed", type=int, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--cpu-threads", type=int, default=4)
    phases = p.add_subparsers(dest="action", required=True)
    for action in ("donor", "graph", "refit", "validation"):
        stage = phases.add_parser(action)
        stage.add_argument("--output", type=Path, required=True)
        if action != "donor":
            stage.add_argument("--donor-checkpoint", type=Path, required=True)
            stage.add_argument("--donor-sha256", required=True)
        if action in ("refit", "validation"):
            stage.add_argument("--graph-path", type=Path, required=True)
            stage.add_argument("--graph-sha256", required=True)
        if action == "validation":
            for arm in ("a", "m"):
                stage.add_argument(f"--{arm}-checkpoint", type=Path, required=True)
                stage.add_argument(f"--{arm}-sha256", required=True)
    return p


def execute(args):
    verify_locks()
    group = Group(args.group_id, args.donor_seed, args.refit_seed)
    group_root = work_root(args.work_root) / group.group_id
    output = fresh(args.output, group_root / args.action)
    require(args.cpu_threads > 0, "cpu threads must be positive")
    seed = group.donor_seed if args.action in ("donor", "graph") else group.refit_seed
    device = donor.configure_device(args.device, args.cpu_threads, seed)
    start = perf_counter()
    if args.action == "donor":
        build_donor(args, group, output, device)
    else:
        {"graph": build_graph, "refit": build_refit, "validation": run_validation}[args.action](args, group, group_root, output, device)
    write(output / "stage_receipt.json", {"status": "complete", "group": group.receipt(), "stage": args.action,
                                         "argv": sys.argv, "elapsed_seconds": perf_counter() - start, "entry_sha256": runner_sha()})


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    execute(parser().parse_args())
