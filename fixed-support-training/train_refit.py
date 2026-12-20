"""Train the registered METR-LA A/M pair using fixed adaptive diffusion buffers."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
from time import perf_counter
import uuid

from filelock import FileLock
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "baseline-reconstruction"))

import train_donor as donor

SEED = 20261218
ARMS = ("A", "M")
PLAN = ROOT / "refine-logs/EXPERIMENT_PLAN.md"
MODE = "am_fixed_refit"


class FixedOrders(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.nconv, self.mlp, self.dropout = layer.nconv, layer.mlp, layer.dropout

    def forward(self, x, supports):
        road_forward, road_backward, (first, second) = supports
        features = [x]
        for road in (road_forward, road_backward):
            hop = self.nconv(x, road)
            features.extend((hop, self.nconv(hop, road)))
        features.extend((self.nconv(x, first), self.nconv(x, second)))
        return F.dropout(self.mlp(torch.cat(features, dim=1)), self.dropout, training=self.training)


class FixedSupportGraphWaveNet(donor.gwnet):
    def __init__(self, config, roads, first, second):
        options = {**config["model"], "addaptadj": False}
        # Three logical supports preserve the original 7-channel-group GCN width.
        super().__init__(torch.device("cpu"), supports=(None, None, None), **options)
        for name, value in zip(("road_forward", "road_backward", "adaptive_first", "adaptive_second"),
                               (*roads, first, second)):
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32).detach().clone())
        for index, layer in enumerate(self.gconv):
            self.gconv[index] = FixedOrders(layer)
        # These parameters are unreachable from the readout with graph supports.
        self.residual_convs.requires_grad_(False)
        self.gconv[-1].requires_grad_(False)
        self.bn[-1].requires_grad_(False)

    def forward(self, inputs):
        self.supports = (self.road_forward, self.road_backward, (self.adaptive_first, self.adaptive_second))
        return super().forward(inputs)


def load_json(path):
    return json.loads(path.read_text())


def matrix_hash(matrix):
    return hashlib.sha256(np.asarray(matrix, dtype="<f4").tobytes()).hexdigest()


def load_assets(panel, readiness_path, donor_dir):
    readiness = load_json(readiness_path)
    manifest_path = donor_dir / "donor_manifest.json"
    manifest = load_json(manifest_path)
    donor.require(readiness["status"] == "PASS" and readiness["structure_gate"], "panel failed acceptance")
    donor.require(manifest["status"] == "complete" and manifest["epoch"] == 100
                  and manifest["checkpoint"] == "donor_epoch_100.pth" and not manifest["selection_uses_validation"],
                  "expected the accepted epoch-100 donor")
    checkpoint = donor_dir / manifest["checkpoint"]
    donor.require(donor.sha256_file(checkpoint) == manifest["checkpoint_sha256"] == readiness["checkpoint_sha256"],
                  "accepted donor checkpoint digest differs")
    for filename, key in (("split_receipt.json", "split_receipt_sha256"), ("run_config.json", "run_config_sha256")):
        donor.require(donor.sha256_file(donor_dir / filename) == manifest[key], f"donor {filename} digest differs")
    donor.require(donor.sha256_file(PLAN) == readiness["plan_sha256"]
                  and donor.sha256_file(panel) == readiness["panel_sha256"], "plan or panel digest differs")
    for name in ("model.py", "baseline-reconstruction/train_donor.py", "baseline-reconstruction/DONOR_PROTOCOL.json",
                 "engineering-validation/SPLIT_LOCK.json", "engineering-validation/split_protocol.py", "util.py"):
        donor.require(donor.sha256_file(ROOT / name) == readiness["source_hashes"][name], f"locked source differs: {name}")
    config = load_json(donor.CONFIG_PATH)
    donor.require(load_json(donor_dir / "run_config.json")["configuration"] == config,
                  "accepted donor training configuration differs")
    config["seed"] = SEED
    config["protocol"] = "gwn-metrla-target-disjoint-am-fixed-refit-v1"
    config["model"]["addaptadj"] = False
    config["graph"]["adaptive_init"] = "archived_fixed_pair"
    del config["graph"]["adaptive_embedding_dim"]
    config["checkpoint"] = {"formal_selection": "refit_epoch_100.pth", "restart": "latest.resume.pt per epoch"}
    config["metrics"]["validation_scope"] = "held out during refit"
    matrices, hashes = {}, {}
    with np.load(panel, allow_pickle=False) as archive:
        for name in ("A", "A2", "M", "M2"):
            value = archive[name]
            digest = matrix_hash(value)
            donor.require(value.shape == (207, 207) and value.dtype == np.float32 and np.isfinite(value).all()
                          and (value >= 0).all() and digest == readiness["matrix_sha256"][name],
                          f"matrix fails archived constraints: {name}")
            matrices[name], hashes[name] = value, digest
    split = load_json(donor_dir / "split_receipt.json")
    donor.require(split["allowed_speed_splits"] == ["train"] and split["last_raw_speed_row_loaded"] == 23985
                  and not split["test_speed_and_archives_accessed"], "donor data scope differs")
    provenance = {"checkpoint_sha256": readiness["checkpoint_sha256"], "matrix_sha256": hashes,
                  "panel_sha256": readiness["panel_sha256"], "readiness_sha256": donor.sha256_file(readiness_path),
                  "donor_manifest_sha256": donor.sha256_file(manifest_path), "plan_sha256": readiness["plan_sha256"]}
    return config, matrices, split, provenance


def verify_graphs(model, roads, first, second):
    for name, value in zip(("road_forward", "road_backward", "adaptive_first", "adaptive_second"),
                           (*roads, first, second)):
        actual = model.get_buffer(name)
        expected = torch.as_tensor(value, dtype=torch.float32, device=actual.device)
        donor.require(not actual.requires_grad and actual.grad is None and torch.equal(actual, expected),
                      f"fixed graph changed or acquired a gradient: {name}")


def trainable_signature(model):
    return {name: list(value.shape) for name, value in model.named_parameters() if value.requires_grad}


def make_optimizer(config, model):
    settings = dict(config["optimizer"])
    donor.require(settings.pop("name") == "Adam", "expected the locked Adam optimizer")
    return torch.optim.Adam((value for value in model.parameters() if value.requires_grad), **settings)


GRAPH_STATE = ("road_forward", "road_backward", "adaptive_first", "adaptive_second")


def save_initialization(path, config, roads, matrices):
    model = FixedSupportGraphWaveNet(config, roads, matrices["A"], matrices["A2"])
    donor.save_checkpoint(path, {name: value for name, value in model.state_dict().items()
                                 if name not in GRAPH_STATE})


def make_arm(config, roads, first, second, initial, device):
    model = FixedSupportGraphWaveNet(config, roads, first, second)
    buffers = {name: model.get_buffer(name) for name in GRAPH_STATE}
    donor.require(not set(initial).intersection(buffers), "shared initialization must exclude graph buffers")
    model.load_state_dict({**initial, **buffers}, strict=True)
    donor.require(all(torch.equal(model.state_dict()[name], value) for name, value in initial.items()),
                  "arm does not match shared initialization")
    model.to(device)
    verify_graphs(model, roads, first, second)
    return model, make_optimizer(config, model)


def start_shuffle(config):
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return np.random.RandomState(seed)


def initial_order(indices, batch_size):
    return np.pad(indices, (0, (-len(indices)) % batch_size), mode="edge")


def train_and_commit(model, optimizer, shuffle, order, windows, config, device, epoch,
                     events, latest, signature, commits):
    order = order[shuffle.permutation(len(order))]
    metrics = donor.train_epoch(model, optimizer, windows, order, config, device, epoch, events, limit=None)
    donor.require(metrics["batches"] == len(order) // config["batch_size"], "epoch has missing updates")
    events.emit("formal_epoch_prepared", durable=True, epoch=epoch, updates=metrics["batches"],
                order_sha256=donor.index_hash(order), train_seconds=metrics["seconds"],
                train_masked_mae_mph=metrics["masked_mae_mph"])
    commits.append({"epoch": epoch, "attempt": events.attempt})
    donor.save_checkpoint(latest, donor.pack_checkpoint(model, optimizer, shuffle, order, epoch, device,
                                                        signature, MODE, commits))
    return order, metrics


def train_arm(directory, arm, specification, initial, config, roads, matrices, windows, indices, device, resume):
    first, second = matrices[arm], matrices[arm + "2"]
    model, optimizer = make_arm(config, roads, first, second, initial, device)
    shuffle = start_shuffle(config)
    order = initial_order(indices, config["batch_size"])
    batches = len(order) // config["batch_size"]
    signature = hashlib.sha256(donor.json_text({"run": specification, "arm": arm}).encode()).hexdigest()
    directory.mkdir(exist_ok=resume)
    latest, log = directory / "latest.resume.pt", directory / "events.jsonl"
    epoch, commits = 0, []
    if latest.exists():
        donor.require(resume, "resume is required for an existing arm")
        epoch, order, commits = donor.restore_checkpoint(latest, model, optimizer, shuffle, device, signature, MODE)
        donor.require(0 <= epoch <= config["epochs"], "invalid refit checkpoint epoch")
        verify_graphs(model, roads, first, second)
        if epoch:
            donor.verify_commits(log, commits, epoch, batches)
    else:
        donor.save_checkpoint(latest, donor.pack_checkpoint(model, optimizer, shuffle, order, 0, device,
                                                            signature, MODE))
    with log.open("a", encoding="utf-8") as stream:
        if stream.tell():
            with log.open("rb") as previous:
                previous.seek(-1, 2)
                if previous.read(1) != b"\n":
                    stream.write("\n")
        events = donor.Events(stream, uuid.uuid4().hex)
        events.emit("refit_arm_start", arm=arm, last_committed_epoch=epoch)
        for step in range(epoch + 1, config["epochs"] + 1):
            started = donor.batch_clock(device)
            order, metrics = train_and_commit(model, optimizer, shuffle, order, windows, config, device, step,
                                               events, latest, signature, commits)
            verify_graphs(model, roads, first, second)
            events.emit("refit_epoch_complete", epoch=step, updates=metrics["batches"],
                        wall_seconds=donor.batch_clock(device) - started)
        donor.verify_commits(log, commits, config["epochs"], batches)
        parameters = [value for value in model.parameters() if value.requires_grad]
        expected_steps = config["epochs"] * batches
        donor.require(all(int(optimizer.state[value]["step"]) == expected_steps for value in parameters),
                      "optimizer step count differs from the locked allocation")
        checkpoint = directory / config["checkpoint"]["formal_selection"]
        donor.save_checkpoint(checkpoint, model.state_dict())
        exported = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(exported, strict=True)
        verify_graphs(model, roads, first, second)
        events.emit("refit_export_complete", epoch=config["epochs"], file=checkpoint.name, durable=True)
    committed = {(row["epoch"], row["attempt"]) for row in commits}
    orders = []
    with log.open() as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # Interrupted, uncommitted append.
            if row["event"] == "formal_epoch_prepared" and (row["epoch"], row["attempt"]) in committed:
                orders.append(row["order_sha256"])
    return {"checkpoint_sha256": donor.sha256_file(checkpoint), "checkpoint": str(checkpoint),
            "trainable_shapes": trainable_signature(model), "updates": expected_steps, "epoch_orders": orders}


def register_pair(output, config, roads, matrices, provenance, receipt, device):
    initial_path = output / "initial_backbone.pt"
    config_path = output / "run_config.json"
    split_path = output / "split_receipt.json"
    registered = config_path.exists()
    if not registered:
        donor.require(not any((output / arm).exists() for arm in ARMS), "arm directory has no committed pair settings")
        start_shuffle(config)
        save_initialization(initial_path, config, roads, matrices)
    specification = {"mode": MODE, "configuration": config, "sources": provenance,
                     "entry_sha256": donor.sha256_file(Path(__file__)), "environment": donor.environment(device),
                     "initial_sha256": donor.sha256_file(initial_path), "arms": list(ARMS)}
    if registered:
        donor.require(load_json(config_path) == specification and load_json(split_path) == receipt,
                      "pair inputs, code, device or initialization changed on resume")
    else:
        donor.write_json(split_path, receipt)
        donor.write_json(config_path, specification)
    initial = torch.load(initial_path, map_location="cpu", weights_only=True)
    return specification, initial


def formal(args):
    started = perf_counter()
    config, matrices, reference, provenance = load_assets(args.panel, args.readiness, args.donor_dir)
    device = donor.configure_device(args.device, args.cpu_threads, SEED)
    windows, ranges, roads, receipt = donor.load_locked_inputs(config, "formal")
    donor.require(receipt == reference and receipt["allowed_speed_splits"] == ["train"],
                  "refit loader must reproduce the accepted donor's training-only receipt")
    indices = ranges["train"].indices()
    donor.require(len(indices) == 23963 and config["batch_size"] == 64 and config["epochs"] == 100
                  and config["selection"]["epoch"] == 100 and not config["selection"]["early_stopping"],
                  "refit training allocation differs from the locked setting")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.resume)
    with FileLock(str(output / "pair.lock"), timeout=0):
        specification, initial = register_pair(output, config, roads, matrices, provenance, receipt, device)
        results = {}
        for arm in ARMS:
            results[arm] = train_arm(output / arm, arm, specification, initial, config, roads, matrices,
                                     windows, indices, device, args.resume)
        for key in ("trainable_shapes", "updates", "epoch_orders"):
            donor.require(results["A"][key] == results["M"][key], f"pair mismatch: {key}")
        donor.write_json(output / "pair_manifest.json", {"status": "complete", "epoch": 100,
                         "selection_uses_validation": False, "formal_test_access": False, "arms": results,
                         "elapsed_seconds": perf_counter() - started})


def asset_arguments(parser):
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--donor-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("formal",), required=True)
    asset_arguments(parser)
    parser.add_argument("--resume", action="store_true")
    formal(parser.parse_args())


if __name__ == "__main__":
    main()
