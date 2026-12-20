"""Deployment-independent subset of the original paired completion audit."""
from datetime import datetime
import hashlib
import json
import math
from zipfile import ZipFile

import numpy as np
import torch
import train_refit as refit

GRAPH_KEYS = ("road_forward", "road_backward", "adaptive_first", "adaptive_second")


def require(ok, message):
    if not ok:
        raise ValueError(message)

def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]

def sha(path):
    return refit.donor.sha256_file(path)

def same(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
    return left == right

def audit_log(path, arm, digests):
    events = rows(path)
    expected_events = ["refit_arm_start"] + (["train_batch"] * 375 +
                      ["formal_epoch_prepared", "refit_epoch_complete"]) * 100 + ["refit_export_complete"]
    require([row["event"] for row in events] == expected_events, f"missing, extra, or reordered events: {arm}")
    timestamps = [datetime.fromisoformat(row["timestamp"]) for row in events]
    require(timestamps == sorted(timestamps), f"nonmonotonic event time: {arm}")
    prepared = [row for row in events if row["event"] == "formal_epoch_prepared"]
    complete = [row for row in events if row["event"] == "refit_epoch_complete"]
    batches = [row for row in events if row["event"] == "train_batch"]
    starts = [row for row in events if row["event"] == "refit_arm_start"]
    exports = [row for row in events if row["event"] == "refit_export_complete"]
    require(len(starts) == len(exports) == 1 and starts[0]["last_committed_epoch"] == 0 and starts[0]["arm"] == arm
            and exports[0]["epoch"] == 100 and exports[0]["file"] == "refit_epoch_100.pth",
            f"arm {arm} start or export differs")
    require({row["attempt"] for row in events} == {starts[0]["attempt"]}, f"multiple attempts in arm {arm}")
    require(len(batches) == 37500 and len(complete) == len(prepared) == 100, f"missing arm {arm} updates")
    result = []
    epoch_labels = []
    for i, (prep, done) in enumerate(zip(prepared, complete), start=1):
        require(prep["epoch"] == done["epoch"] == i and prep["updates"] == done["updates"] == 375
                and prep["order_sha256"] == digests[i-1], f"arm {arm} order or epoch differs at {i}")
        group = batches[(i-1)*375:i*375]
        for j, batch in enumerate(group, start=1):
            require(batch["epoch"] == i and batch["batch"] == j and batch["samples"] == 64 and batch["lr"] == 0.001
                    and type(batch["valid_targets"]) is int and 0 < batch["valid_targets"] <= 64 * 12 * 207
                    and all(0 <= batch[key] < math.inf for key in ("seconds", "mae_mph", "gradient_norm_before_clip")),
                    f"arm {arm} bad event at epoch {i}, batch {j}")
        labels = sum(b["valid_targets"] for b in group)
        epoch_labels.append(labels)
        weighted = sum(b["valid_targets"] * b["mae_mph"] for b in group) / labels
        require(math.isclose(weighted, prep["train_masked_mae_mph"], rel_tol=0, abs_tol=1e-10)
                and 0 < sum(row["seconds"] for row in group) <= prep["train_seconds"] <= done["wall_seconds"]
                and math.isfinite(done["wall_seconds"]), f"arm {arm} invalid epoch summary")
        result.append({"arm": arm, "epoch": i, "updates": 375, "cumulative_updates": 375*i,
                       "train_masked_mae_mph": weighted, "epoch_wall_seconds": done["wall_seconds"],
                       "order_sha256": prep["order_sha256"]})
    wall = (datetime.fromisoformat(exports[0]["timestamp"]) - datetime.fromisoformat(starts[0]["timestamp"])).total_seconds()
    require(len(set(epoch_labels)) == 1, f"arm {arm} target count changes between training epochs")
    return result, wall, [row for row in events if row["event"] != "train_batch"], [row["valid_targets"] for row in batches]

def load_checkpoint(path):
    with ZipFile(path) as archive:
        require(archive.testzip() is None, f"CRC mismatch: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)

def audit_checkpoint(directory, arm, pair, specification, split, matrices, initial, order, shuffle, events):
    selected = directory / "refit_epoch_100.pth"
    path = directory / "latest.resume.pt"
    contents, final = load_checkpoint(path), load_checkpoint(selected)
    source = pair["arms"][arm]
    configuration = specification["configuration"]
    signature = hashlib.sha256(refit.donor.json_text({"run": specification, "arm": arm}).encode()).hexdigest()
    require(sha(selected) == source["checkpoint_sha256"] and contents["epoch"] == 100
            and source["checkpoint"] == str(selected) and contents["run_signature"] == signature
            and contents["mode"] == refit.MODE and source["updates"] == 37500, f"unverified export: {arm}")
    ledger = [{"epoch": row["epoch"], "attempt": row["attempt"]} for row in events if row["event"] == "refit_epoch_complete"]
    require(same(final, contents["model"]) and np.array_equal(contents["origin_order"].numpy(), order)
            and contents["committed_epochs"] == ledger and same(contents["rng"]["shuffle_numpy"], shuffle),
            f"final state differs: {arm}")
    require(all(bool(torch.isfinite(tensor).all()) for tensor in final.values()), f"nonfinite export: {arm}")
    roads = tuple(final[key] for key in GRAPH_KEYS[:2])
    require([refit.matrix_hash(road) for road in roads] == split["phys_support_sha256"], "road graph changed")
    first, second = matrices[arm], matrices[arm+"2"]
    torch.manual_seed(configuration["seed"])
    reconstructed = refit.FixedSupportGraphWaveNet(configuration, roads, first, second).state_dict()
    require(same(initial, {key: value for key, value in reconstructed.items() if key not in GRAPH_KEYS}),
            "saved initial tensors do not match the seed")
    model, optimizer = refit.make_arm(configuration, roads, first, second, initial, torch.device("cpu"))
    model.load_state_dict(final, strict=True)
    expected_groups = optimizer.state_dict()["param_groups"]
    require(contents["optimizer"]["param_groups"] == expected_groups, "Adam settings or parameter ordering differ")
    optimizer.load_state_dict(contents["optimizer"])
    refit.verify_graphs(model, roads, first, second)
    trainable = refit.trainable_signature(model)
    require(trainable == source["trainable_shapes"] and len(trainable) == 82
            and sum(math.prod(shape) for shape in trainable.values()) == 289548, "trainable signature differs")
    require(all(torch.equal(value, initial[name]) for name, value in model.named_parameters() if not value.requires_grad),
            "frozen parameter was changed")
    trained = [value for value in model.parameters() if value.requires_grad]
    require(set(optimizer.state) == set(trained), "missing or unexpected Adam parameter state")
    for weight, state in optimizer.state.items():
        require(set(state) == {"step", "exp_avg", "exp_avg_sq"} and state["step"].item() == 37500,
                "optimizer update count or state fields differ")
        require(all(state[key].shape == weight.shape and state[key].dtype == weight.dtype
                    and bool(torch.isfinite(state[key]).all()) for key in ("exp_avg", "exp_avg_sq")), "invalid Adam moment")
        require(bool((state["exp_avg_sq"] >= 0).all()), "negative Adam squared moment")
    return {"checkpoint_sha256": sha(selected), "checkpoint_bytes": selected.stat().st_size,
            "resume_sha256": sha(path), "trainable_parameter_count": 289548, "trainable_tensors": 82}, contents["rng"]
