"""Orchestrate new formal stages using the frozen numerical and training backend."""
import uuid

import numpy as np
import torch
from protocol import ARMS, Group
from support_adapter import FrozenSupportAdapter
import train_donor as donor
import train_refit as refit
import validate_refit as validate

from . import pair_checks
from .contracts import (GROUPS, PROFILE, checked_file, inherited, read, require, seal, sha, write)
from .graph_checks import GRAPH_NAMES, make_panel


def finite_state(path):
    state = pair_checks.load_checkpoint(path)
    require(all(isinstance(value, torch.Tensor) and torch.isfinite(value).all().item()
                and (not value.is_floating_point() or value.dtype == torch.float32)
                for value in state.values()), "expected a finite FP32 model state")
    return state


def verify_split(config):
    windows, splits, roads, receipt = donor.load_locked_inputs(config, "formal")
    origins = splits["train"].indices()
    require(receipt["allowed_speed_splits"] == ["train"] and len(origins) == 23963
            and receipt["last_raw_speed_row_loaded"] == 23985 and not receipt["test_speed_and_archives_accessed"],
            "training loader did not reproduce the locked training prefix")
    return windows, origins, roads, receipt


def verify_roads(config, reference):
    checked_file(donor.ROAD_PATH, reference["road_graph_sha256"])
    ids, _, roads = donor.load_adj(donor.ROAD_PATH, config["graph"]["adjacency"])
    require(list(ids) == reference["sensor_ids"] and len(roads) == 2
            and [refit.matrix_hash(road) for road in roads] == reference["phys_support_sha256"],
            "sensor order or normalized road support differs")
    return roads


def train_donor(output, group, device, core_sha):
    config = group.donor_config
    windows, origins, roads, receipt = verify_split(config)
    model = donor.make_model(config, roads, device)
    require(model.receptive_field == 13 and model.supports_len == 3 and len(model.gconv) == 8
            and all(layer.order == config["graph"]["diffusion_order"] for layer in model.gconv),
            "Graph WaveNet architecture differs from the lock")
    optimizer = donor.make_optimizer(config, model)
    shuffle = np.random.RandomState(config["seed"])
    order = refit.initial_order(origins, config["batch_size"])
    config_path = output / "run_config.json"
    record, signature = donor.run_identity(
        {"mode": "formal", "profile": PROFILE, "group": group.receipt(), "core_sha256": core_sha,
         "configuration": config, "environment": donor.environment(device)}, config_path, False)
    output.mkdir(parents=True)
    write(config_path, record | {"run_signature": signature})
    write(output / "split_receipt.json", receipt)
    with (output / "events.jsonl").open("x", encoding="utf-8") as log:
        events = donor.Events(log, uuid.uuid4().hex)
        events.emit("independent_donor_start", group=group.receipt())
        donor.run_formal(model, optimizer, shuffle, order, windows, config, device, signature, output, events, False)


def accepted_donor(directory, group):
    run = read(directory / "run_config.json")
    donor_manifest = read(directory / "donor_manifest.json")
    checkpoint = directory / "donor_epoch_100.pth"
    require(run["profile"] == PROFILE and run["configuration"] == group.donor_config
            and run["group"] == group.receipt() and run["mode"] == "formal"
            and donor_manifest["status"] == "complete" and donor_manifest["epoch"] == 100
            and donor_manifest["checkpoint"] == checkpoint.name and not donor_manifest["selection_uses_validation"]
            and donor_manifest["run_signature"] == run["run_signature"], "wrong independent donor")
    for name, key in (("run_config.json", "run_config_sha256"), ("split_receipt.json", "split_receipt_sha256"),
                      ("events.jsonl", "training_log_sha256"), (checkpoint.name, "checkpoint_sha256")):
        checked_file(directory / name, donor_manifest[key])
    donor.verify_commits(directory / "events.jsonl", donor_manifest["committed_epochs"], 100, 375)
    return checkpoint, read(directory / "split_receipt.json")


def build_graph(output, group, device, checkpoint, roads):
    model = donor.make_model(group.donor_config, roads, device).eval()
    model.load_state_dict(finite_state(checkpoint), strict=True)
    matrices, diagnostics = make_panel(model, roads, group.group_id)
    first, second = (torch.as_tensor(matrices[key], device=device) for key in ("A", "A2"))
    adapter = FrozenSupportAdapter(model, first, second)
    random = torch.Generator(device=device).manual_seed(2026121712)
    with torch.inference_mode():
        for size in (1, 3):
            sample = torch.randn(size, 2, 207, 13, generator=random, device=device)
            torch.testing.assert_close(model(sample), adapter(sample), rtol=1e-5, atol=1e-6)
    output.mkdir(parents=True)
    np.savez_compressed(output / "supports.npz", **matrices)
    write(output / "graph_receipt.json", {"profile": PROFILE, "group": group.receipt(),
          "donor_sha256": sha(checkpoint), "panel_sha256": sha(output / "supports.npz"),
          "matrix_sha256": {key: refit.matrix_hash(value) for key, value in matrices.items()},
          "square_device_type": device.type, "physical_graph_sha256": [refit.matrix_hash(road) for road in roads],
          "diagnostics": diagnostics})


def accepted_graph(directory, group, checkpoint, roads, device):
    receipt = read(directory / "graph_receipt.json")
    panel = checked_file(directory / "supports.npz", receipt["panel_sha256"])
    require(receipt["profile"] == PROFILE and receipt["group"] == group.receipt()
            and receipt["donor_sha256"] == sha(checkpoint) and receipt["square_device_type"] == device.type
            and receipt["physical_graph_sha256"] == [refit.matrix_hash(g) for g in roads],
            "independent graph receipt or physical supports differ")
    with np.load(panel, allow_pickle=False) as arrays:
        require(tuple(arrays.files) == GRAPH_NAMES, "expected exactly four model supports")
        matrices = {key: arrays[key] for key in GRAPH_NAMES}
    for key, value in matrices.items():
        require(value.dtype == np.float32 and value.shape == (207, 207) and np.isfinite(value).all()
                and (value > 0).all() and refit.matrix_hash(value) == receipt["matrix_sha256"][key],
                f"invalid independent graph matrix: {key}")
    for arm in ARMS:
        value = torch.as_tensor(matrices[arm], device=device)
        require(np.array_equal((value @ value).cpu().numpy(), matrices[arm + "2"]), "direct FP32 square differs")
    return matrices, receipt


def pair_audit(output, config, reference, origins, matrices, specification, initial, pair):
    order = refit.initial_order(origins, config["batch_size"])
    shuffle = np.random.RandomState(config["seed"])
    orders = []
    for _ in range(config["epochs"]):
        order = order[shuffle.permutation(len(order))]
        orders.append(donor.index_hash(order))
    name, values, cursor, gaussian, variance = shuffle.get_state()
    shuffle_state = (name, values.tolist(), cursor, gaussian, variance)
    audits, rngs, counts = {}, [], []
    for arm in ARMS:
        require(pair["arms"][arm]["epoch_orders"] == orders, "batch order differs from replay")
        log = output / arm / "events.jsonl"
        _, _, events, valid = pair_checks.audit_log(log, arm, orders)
        summary, rng = pair_checks.audit_checkpoint(output / arm, arm, pair, specification,
                                                    reference, matrices, initial, order, shuffle_state, events)
        audits[arm] = summary | {"events_sha256": sha(log)}
        rngs.append(rng)
        counts.append(valid)
    require(pair_checks.same(*rngs) and counts[0] == counts[1]
            and pair["arms"]["A"]["trainable_shapes"] == pair["arms"]["M"]["trainable_shapes"],
            "paired initialization, RNG or matched training layouts differ")
    return audits


def train_refits(output, group, device, matrices, graph_source, reference):
    config = group.refit_config
    windows, origins, roads, split = verify_split(config)
    require(split == reference, "refit training receipt differs from donor")
    provenance = {"profile": PROFILE, "group": group.receipt(), "donor_sha256": graph_source["donor_sha256"],
                  "graph_sha256": graph_source["panel_sha256"], "matrix_sha256": graph_source["matrix_sha256"]}
    output.mkdir(parents=True)
    spec, initial = refit.register_pair(output, config, roads, matrices, provenance, split, device)
    arms = {arm: refit.train_arm(output / arm, arm, spec, initial, config, roads, matrices, windows,
                                origins, device, False) for arm in ARMS}
    pair = {"profile": PROFILE, "status": "complete", "group": group.receipt(),
            "epoch": 100, "selected_using_validation": False, "arms": arms}
    audits = pair_audit(output, config, split, origins, matrices, spec, initial, pair)
    for arm in ARMS:
        arms[arm]["checkpoint"] = f"{arm}/refit_epoch_100.pth"
    write(output / "pair_manifest.json", pair)
    write(output / "acceptance.json", {"profile": PROFILE, "status": "PASS", "group": group.receipt(),
          "arms": audits, "shared_batch_order": True, "initial_tensors_and_final_rng_verified": True,
          "pair_manifest_sha256": sha(output / "pair_manifest.json"),
          "run_config_sha256": sha(output / "run_config.json")})


def validate_refits(output, group, device, directory, roads, matrices, graph_source, reference):
    pair = read(directory / "pair_manifest.json")
    acceptance = read(directory / "acceptance.json")
    config = group.refit_config
    specification = read(directory / "run_config.json")
    require(pair["status"] == "complete" and pair["epoch"] == 100 and not pair["selected_using_validation"]
            and pair["group"] == acceptance["group"] == group.receipt() and acceptance["status"] == "PASS"
            and acceptance["shared_batch_order"] and acceptance["initial_tensors_and_final_rng_verified"]
            and pair["profile"] == acceptance["profile"] == PROFILE
            and tuple(pair["arms"]) == tuple(acceptance["arms"]) == ARMS
            and acceptance["pair_manifest_sha256"] == sha(directory / "pair_manifest.json")
            and acceptance["run_config_sha256"] == sha(directory / "run_config.json")
            and specification["mode"] == refit.MODE and specification["configuration"] == config
            and specification["sources"] == {"profile": PROFILE, "group": group.receipt(),
                    "donor_sha256": graph_source["donor_sha256"], "graph_sha256": graph_source["panel_sha256"],
                    "matrix_sha256": graph_source["matrix_sha256"]}
            and read(directory / "split_receipt.json") == reference, "wrong final independent pair")
    models = {}
    for arm in ARMS:
        info = pair["arms"][arm]
        relative = f"{arm}/refit_epoch_100.pth"
        require(info["checkpoint"] == relative and info["updates"] == 37500
                and info["checkpoint_sha256"] == acceptance["arms"][arm]["checkpoint_sha256"],
                "wrong final checkpoint identity")
        checkpoint = checked_file(directory / relative, info["checkpoint_sha256"])
        model = refit.FixedSupportGraphWaveNet(config, roads, matrices[arm], matrices[arm + "2"])
        model.load_state_dict(finite_state(checkpoint), strict=True)
        require(refit.trainable_signature(model) == info["trainable_shapes"], "incorrect trainable layout")
        model.to(device).requires_grad_(False).eval()
        refit.verify_graphs(model, roads, matrices[arm], matrices[arm + "2"])
        models[arm] = model
    windows, origins, timestamps, split = validate.validation_inputs(config, reference)
    output.mkdir(parents=True)
    result = validate.run_pair(models, windows, origins, timestamps, output, device)
    write(output / "validation_report.json", result | {"profile": PROFILE, "group": group.receipt(),
          "status": "complete", "mode": "validation_only", "split_receipt": split,
          "environment": donor.environment(device), "graph_sha256": graph_source["panel_sha256"],
          "pair_manifest_sha256": acceptance["pair_manifest_sha256"],
          "refit_checkpoint_sha256": {arm: pair["arms"][arm]["checkpoint_sha256"] for arm in ARMS}})


def execute(args, group_dir, output, raw, road, core_sha):
    group = Group(args.group, *GROUPS[args.group])
    donor.ROAD_PATH = road
    if raw is not None:
        donor.RAW_PATH = raw
    seed = group.donor_seed if args.stage in ("donor", "graph") else group.refit_seed
    device = donor.configure_device(args.device, 4, seed)
    if args.stage == "donor":
        train_donor(output, group, device, core_sha)
    else:
        directory = inherited(group_dir, "donor", args.group, core_sha)
        checkpoint, reference = accepted_donor(directory, group)
        roads = verify_roads(group.donor_config, reference)
        if args.stage == "graph":
            build_graph(output, group, device, checkpoint, roads)
        else:
            graph = inherited(group_dir, "graph", args.group, core_sha)
            matrices, receipt = accepted_graph(graph, group, checkpoint, roads, device)
            if args.stage == "refit":
                train_refits(output, group, device, matrices, receipt, reference)
            else:
                directory = inherited(group_dir, "refit", args.group, core_sha)
                validate_refits(output, group, device, directory, roads, matrices, receipt, reference)
    seal(output, args.stage, args.group, core_sha)
