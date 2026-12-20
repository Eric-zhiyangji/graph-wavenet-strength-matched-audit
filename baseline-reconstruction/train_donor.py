"""Train the locked METR-LA Graph WaveNet donor or run a bounded CPU preflight."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import shlex
import statistics
import sys
from time import perf_counter
import uuid

from filelock import FileLock
import h5py
import numpy as np
import scipy
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENGINEERING = ROOT / "engineering-validation"
sys.path[:0] = [str(ROOT), str(ENGINEERING)]

from model import gwnet
from split_protocol import (
    INPUT_OFFSETS, STEP_NS, STEPS_PER_DAY, TARGET_OFFSETS, fit_train_scaler,
    get_split_ranges, index_hash, require, sha256_file,
)
from util import StandardScaler, load_adj, masked_mae

CONFIG_PATH = HERE / "DONOR_PROTOCOL.json"
LOCK_PATH = ENGINEERING / "SPLIT_LOCK.json"
RAW_PATH = ROOT / "data/metr-la.h5"
ROAD_PATH = ROOT / "data/sensor_graph/adj_mx.pkl"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_text(payload):
    return json.dumps(payload, indent=2, allow_nan=False) + "\n"


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json_text(payload), encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def load_locked_inputs(config, scope):
    """Read only the speed rows needed for this operation and verify the split lock."""
    require(sha256_file(LOCK_PATH) == config["split_lock_sha256"], "split lock hash mismatch")
    lock = json.loads(LOCK_PATH.read_text())
    require(sha256_file(ROAD_PATH) == lock["road_graph_sha256"], "road graph hash mismatch")
    require(sha256_file(ENGINEERING / "split_protocol.py") == lock["protocol_code_sha256"],
            "split implementation hash mismatch")
    graph_ids, _, graphs = load_adj(ROAD_PATH, config["graph"]["adjacency"])
    prefix = config["raw_speed_prefix_float64_le"][scope]
    with h5py.File(RAW_PATH, "r") as archive:
        axis = archive["df/axis1"][:]
        sensor_ids = [label.decode("ascii") for label in archive["df/axis0"][:]]
        require(sensor_ids == list(graph_ids), "road/HDF sensor order mismatch")
        require(len(set(sensor_ids)) == config["model"]["num_nodes"], "unexpected sensor count")
        require(axis.shape == (34_272,) and np.issubdtype(axis.dtype, np.integer)
                and np.all(np.diff(axis) == STEP_NS), "invalid METR-LA timeline")
        require(index_hash(axis) == lock["raw_time_axis_sha256"], "raw time-axis hash mismatch")
        sensor_hash = hashlib.sha256("\n".join(sensor_ids).encode("ascii")).hexdigest()
        require(sensor_hash == lock["sensor_order_sha256"], "sensor order hash mismatch")
        require(lock["input_offsets"] == INPUT_OFFSETS.tolist()
                and lock["target_offsets"] == TARGET_OFFSETS.tolist(), "offset mismatch")
        _, ranges = get_split_ranges(len(axis))
        target_sets = {}
        for name, group in ranges.items():
            indices = group.indices()
            targets = group.targets()
            unique_times = np.unique(axis[targets])
            expected = lock["splits"][name]
            require((group.first, group.stop, len(indices)) ==
                    (expected["origin_start_inclusive"], expected["origin_stop_exclusive"], expected["windows"]),
                    f"{name} origin range mismatch")
            require(int(targets.min()) == expected["first_target_index"]
                    and int(targets.max()) == expected["last_target_index"], f"{name} target range mismatch")
            require(index_hash(indices) == expected["origin_ids_sha256"]
                    and index_hash(axis[indices]) == expected["origin_unix_nanoseconds_sha256"]
                    and index_hash(unique_times) == expected["target_unix_nanoseconds_sha256"],
                    f"{name} index hash mismatch")
            require((indices[:, None] + INPUT_OFFSETS >= 0).all()
                    and np.all(axis[indices[:, None] + INPUT_OFFSETS] <= axis[indices, None]),
                    f"{name} has input after origin or before the source series")
            target_sets[name] = unique_times
        require(target_sets["train"][-1] < target_sets["val"][0]
                and target_sets["val"][-1] < target_sets["test_boundary"][0], "target timestamps overlap")
        last_split = "train" if scope == "formal" else "val"
        stop = int(ranges[last_split].targets().max()) + 1
        require(stop == prefix["stop_exclusive"] and stop <= int(ranges["test_boundary"].targets().min()),
                "speed slice exceeds the locked evaluation scope")
        speed = archive["df/block0_values"][:stop, :]
    seen_hash = hashlib.sha256(np.asarray(speed, dtype="<f8").tobytes()).hexdigest()
    require(seen_hash == prefix["sha256"], "authorized raw speed prefix hash mismatch")
    require(np.isfinite(speed).all(), "raw speed slice contains nonfinite values")
    fitted = fit_train_scaler(speed, ranges["train"])
    expected = lock["scaler_train_inputs_only"]
    for key, value in fitted.items():
        same = math.isclose(value, expected[key], rel_tol=0, abs_tol=1e-10) if isinstance(value, float) else value == expected[key]
        require(same, f"recomputed training scaler differs at {key}")
    scaler = StandardScaler(mean=fitted["mean"], std=fitted["std_population"])
    receipt = {
        "split_lock_sha256": config["split_lock_sha256"], "road_graph_sha256": lock["road_graph_sha256"],
        "sensor_order_sha256": sensor_hash, "sensor_ids": sensor_ids,
        "raw_time_axis_sha256": lock["raw_time_axis_sha256"],
        "raw_source_sha256_declared_by_engineering_lock": lock["raw_sha256"],
        "raw_speed_prefix_sha256": seen_hash, "last_raw_speed_row_loaded": stop - 1,
        "split_lock": lock, "scaler_fit_from_training_inputs": fitted,
        "phys_support_sha256": [hashlib.sha256(np.asarray(g, dtype="<f4").tobytes()).hexdigest() for g in graphs],
        "allowed_speed_splits": ["train"] if scope == "formal" else ["train", "val"],
        "test_speed_and_archives_accessed": False,
    }
    return WindowReader(axis[:stop], speed, scaler), ranges, graphs, receipt


class WindowReader:
    def __init__(self, axis, speed, scaler):
        self.speed = speed.astype(np.float32)
        self.normalized = scaler.transform(speed).astype(np.float32)
        self.clocks = (np.remainder(axis, STEPS_PER_DAY * STEP_NS) / (STEPS_PER_DAY * STEP_NS)).astype(np.float32)
        self.scaler = scaler

    def batch(self, origins, device):
        inputs = origins[:, None] + INPUT_OFFSETS
        targets = origins[:, None] + TARGET_OFFSETS
        require(int(inputs.min()) >= 0 and int(targets.max()) < len(self.speed), "batch exceeds loaded speeds")
        xs = np.empty((len(origins), 2, self.speed.shape[1], len(INPUT_OFFSETS)), dtype=np.float32)
        xs[:, 0] = self.normalized[inputs].transpose(0, 2, 1)
        xs[:, 1] = self.clocks[inputs][:, None, :]
        ys = self.speed[targets][..., None]
        return torch.from_numpy(xs).to(device), torch.from_numpy(ys).to(device)


class Events:
    def __init__(self, stream, attempt):
        self.stream = stream
        self.attempt = attempt

    def emit(self, event, *, durable=False, **fields):
        record = {"event": event, "attempt": self.attempt, "timestamp": utc_now(), **fields}
        print(json.dumps(record, allow_nan=False), file=self.stream, flush=True)
        if durable:
            os.fsync(self.stream.fileno())
        if event not in ("train_batch", "validation_batch"):
            print(json.dumps(record, allow_nan=False), flush=True)


def configure_device(device_string, threads, seed):
    device = torch.device(device_string)
    require(device.type in ("cpu", "cuda") and (device.type != "cpu" or device.index is None),
            "choose cpu, cuda or cuda:<visible index>")
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        require(os.environ["CUBLAS_WORKSPACE_CONFIG"] in (":4096:8", ":16:8"),
                "set CUBLAS_WORKSPACE_CONFIG to :4096:8 or :16:8 for deterministic CUDA")
        require(torch.cuda.is_available(), "CUDA requested but no compatible CUDA runtime/device is available")
        device = torch.device("cuda", device.index if device.index is not None else 0)
        torch.cuda.set_device(device)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return device


def environment(device):
    properties = None
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        properties = {"name": p.name, "capability": [p.major, p.minor], "memory_bytes": p.total_memory}
    return {
        "python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "torch": str(torch.__version__), "numpy": np.__version__,
        "h5py": h5py.__version__, "hdf5": h5py.version.hdf5_version, "scipy": scipy.__version__,
        "cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "device": str(device),
        "cuda_device": properties, "torch_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
    }


def make_model(config, graphs, device):
    physical = [torch.tensor(np.asarray(g), dtype=torch.float32) for g in graphs]
    model = gwnet(torch.device("cpu"), supports=physical, aptinit=None, **config["model"]).to(device)
    model.supports = [g.to(device) for g in physical]  # Legacy supports are not registered buffers.
    return model


def make_optimizer(config, model):
    options = dict(config["optimizer"])
    require(options.pop("name") == "Adam", "registered optimizer must be Adam")
    return torch.optim.Adam(model.parameters(), **options)


def predicted_speed(model, inputs, scaler):
    # The loader already lays out targets in the native [B, H, N, 1] order.
    return scaler.inverse_transform(model(F.pad(inputs, (1, 0, 0, 0))))


def batch_clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def train_epoch(model, optimizer, windows, order, config, device, epoch, events, limit):
    model.train()
    batch_size = config["batch_size"]
    elapsed = []
    count = 0
    numerator = 0.0
    started = batch_clock(device)
    for batch, start in enumerate(range(0, len(order), batch_size), 1):
        if limit is not None and batch > limit:
            break
        before = batch_clock(device)
        xs, ys = windows.batch(order[start:start + batch_size], device)
        optimizer.zero_grad(set_to_none=True)
        prediction = predicted_speed(model, xs, windows.scaler)
        require(prediction.shape == ys.shape and bool(torch.isfinite(prediction).all()),
                f"invalid training prediction in batch {batch}")
        valid = int(torch.count_nonzero(ys))
        require(valid > 0, "optimization batch has no eligible targets")
        loss = masked_mae(prediction, ys, 0.0)
        require(bool(torch.isfinite(loss)), "nonfinite training loss")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config["grad_clip_norm"], error_if_nonfinite=True
        )
        optimizer.step()
        seconds = batch_clock(device) - before
        elapsed.append(seconds)
        loss_value = float(loss.detach())
        count += valid
        numerator += loss_value * valid
        events.emit("train_batch", epoch=epoch, batch=batch, samples=len(xs), seconds=seconds,
                    valid_targets=valid, mae_mph=loss_value, gradient_norm_before_clip=float(grad_norm),
                    lr=optimizer.param_groups[0]["lr"])
    require(all(bool(torch.isfinite(value).all()) for value in model.state_dict().values()),
            "nonfinite parameter or buffer after epoch")
    return {"seconds": batch_clock(device) - started, "batch_seconds": elapsed,
            "batches": len(elapsed), "valid_targets": count, "masked_mae_mph": numerator / count}


@torch.inference_mode()
def smoke_validate(model, windows, origins, config, device, events):
    model.eval()
    batch_size = config["batch_size"]
    indices = origins.indices()
    n_full = config["smoke"]["validation_full_batches"]
    selected = [indices[i * batch_size:(i + 1) * batch_size] for i in range(n_full)]
    remainder = len(indices) % batch_size
    if config["smoke"]["validation_include_tail"] and remainder:
        selected.append(indices[-remainder:])
    total = np.zeros((4, config["model"]["out_dim"]), dtype=np.float64)
    times = []
    started = batch_clock(device)
    for batch, origins_at_step in enumerate(selected, 1):
        before = batch_clock(device)
        xs, ys = windows.batch(origins_at_step, device)
        prediction = predicted_speed(model, xs, windows.scaler)
        require(prediction.shape == ys.shape and not prediction.requires_grad and
                bool(torch.isfinite(prediction).all()), "invalid smoke validation tensor")
        mask = (ys != 0) & torch.isfinite(ys)
        residual = (prediction - ys).abs()
        terms = (mask, torch.where(mask, residual, 0.0), torch.where(mask, residual.square(), 0.0),
                 torch.where(mask, residual / torch.where(mask, ys.abs(), 1.0), 0.0))
        total += np.stack([t.sum(dim=(0, 2, 3), dtype=torch.float64).cpu().numpy() for t in terms])
        seconds = batch_clock(device) - before
        times.append(seconds)
        events.emit("validation_batch", batch=batch, samples=len(xs), seconds=seconds,
                    first_origin=int(origins_at_step[0]), last_origin=int(origins_at_step[-1]))
    require((total[0] > 0).all(), "a smoke horizon has no eligible labels")
    def metrics(values):
        return {"mae_mph": (values[1] / values[0]).tolist(),
                "rmse_mph": np.sqrt(values[2] / values[0]).tolist(),
                "mape_percent": (100 * values[3] / values[0]).tolist()}
    summary = {"seconds": batch_clock(device) - started, "batch_seconds": times,
               "samples_per_batch": [len(ids) for ids in selected],
               "overall": metrics(total.sum(axis=1)), "by_horizon": metrics(total),
               "eligible_targets": int(total[0].sum())}
    return summary, xs, prediction


def pack_checkpoint(model, optimizer, shuffle, order, epoch, device, signature, mode, commits=()):
    name, values, cursor, gaussian, variance = shuffle.get_state()
    return {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
        "run_signature": signature, "mode": mode, "origin_order": torch.from_numpy(order.copy()),
        "committed_epochs": list(commits),
        "rng": {"python": random.getstate(), "shuffle_numpy": (name, values.tolist(), cursor, gaussian, variance),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None},
    }


def restore_checkpoint(path, model, optimizer, shuffle, device, signature, mode):
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["run_signature"] == signature and state["mode"] == mode, "checkpoint does not belong to this run")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    rng = state["rng"]
    random.setstate(rng["python"])
    name, values, cursor, gaussian, variance = rng["shuffle_numpy"]
    shuffle.set_state((name, np.asarray(values, dtype=np.uint32), cursor, gaussian, variance))
    torch.set_rng_state(rng["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], device)
    return int(state["epoch"]), state["origin_order"].numpy().copy(), state["committed_epochs"]


def run_smoke(model, optimizer, shuffle, order, windows, ranges, graphs, config, device, signature, output, events):
    started = batch_clock(device)
    before_weight = model.start_conv.weight.detach().clone()
    before_embedding = model.nodevec1.detach().clone()
    training = train_epoch(model, optimizer, windows, order, config, device, 1, events,
                           limit=config["smoke"]["train_batches"])
    require(not torch.equal(before_weight, model.start_conv.weight)
            and not torch.equal(before_embedding, model.nodevec1), "smoke updates did not change backbone and graph weights")
    validation, sample, expected = smoke_validate(model, windows, ranges["val"], config, device, events)
    checkpoint = output / "smoke.checkpoint.pt"
    checkpoint_started = perf_counter()
    save_checkpoint(checkpoint, pack_checkpoint(model, optimizer, shuffle, order, 1, device, signature, "smoke"))
    save_seconds = perf_counter() - checkpoint_started
    reload_started = perf_counter()
    new_model = make_model(config, graphs, device).eval()
    new_optimizer = make_optimizer(config, new_model)
    new_shuffle = np.random.RandomState(0)
    epoch, restored, commits = restore_checkpoint(checkpoint, new_model, new_optimizer, new_shuffle,
                                                   device, signature, "smoke")
    require(epoch == 1 and np.array_equal(restored, order), "smoke checkpoint order/epoch mismatch")
    require(not commits, "smoke checkpoint unexpectedly has formal epoch commits")
    step_counts = {int(state["step"]) for state in new_optimizer.state.values()}
    require(step_counts == {training["batches"]}, "smoke optimizer update count mismatch")
    with torch.inference_mode():
        reloaded = predicted_speed(new_model, sample, windows.scaler)
    torch.testing.assert_close(reloaded, expected, rtol=0, atol=0)
    reload_seconds = batch_clock(device) - reload_started
    warmup = config["smoke"]["warmup_batches_per_phase"]
    trained = training["batch_seconds"][warmup:]
    full_val = [t for t, n in zip(validation["batch_seconds"][warmup:], validation["samples_per_batch"][warmup:])
                if n == config["batch_size"]]
    steps = len(order) // config["batch_size"]
    n_val_full, tail = divmod(len(ranges["val"].indices()), config["batch_size"])
    val_tail = validation["batch_seconds"][-1] if tail else 0.0
    epoch_estimate = statistics.mean(trained) * steps + save_seconds
    estimate = {
        "train_batch_seconds_after_warmup": trained,
        "full_train_batches_per_epoch": steps, "formal_epochs": config["epochs"],
        "estimated_epoch_seconds_with_checkpoint": epoch_estimate,
        "estimated_100_epoch_hours": epoch_estimate * config["epochs"] / 3600,
        "min_max_batch_based_100_epoch_hours": [(t * steps + save_seconds) * config["epochs"] / 3600
                                                for t in (min(trained), max(trained))],
        "estimated_separate_full_validation_seconds": statistics.mean(full_val) * n_val_full + val_tail,
        "formal_validation_within_training": False,
    }
    result = {
        "status": "passed", "donor_eligible": False, "partial_epoch": 1, "train": training,
        "validation": validation, "partial_epoch_wall_seconds": batch_clock(device) - started,
        "smoke_checkpoint_save_seconds": save_seconds, "strict_reload_and_inference_seconds": reload_seconds,
        "checkpoint": checkpoint.name, "checkpoint_sha256": sha256_file(checkpoint), "optimizer_steps": list(step_counts),
        "max_reload_difference_mph": float((reloaded - expected).abs().max()),
        "backbone_and_adaptive_updated": True, "estimate": estimate,
    }
    write_json(output / "smoke_result.json", result)
    events.emit("smoke_complete", result="smoke_result.json", partial_epoch_wall_seconds=result["partial_epoch_wall_seconds"])


def verify_commits(log_path, commits, epochs, batches_per_epoch):
    """Use the checkpoint ledger to distinguish committed epochs from abandoned attempts."""
    require([e["epoch"] for e in commits] == list(range(1, epochs + 1)), "epoch commits are not contiguous")
    expected = {(item["epoch"], item["attempt"]) for item in commits}
    batches = {key: [] for key in expected}
    prepared = {}
    for line in log_path.read_text().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            # An interrupted, uncommitted attempt can leave a partial final line.
            continue
        key = (event.get("epoch"), event.get("attempt"))
        if key not in expected:
            continue
        if event["event"] == "train_batch":
            batches[key].append(event["batch"])
        elif event["event"] == "formal_epoch_prepared":
            require(key not in prepared, "duplicate formal epoch preparation")
            prepared[key] = event["updates"]
    required_batches = list(range(1, batches_per_epoch + 1))
    require(all(batches[key] == required_batches and prepared.get(key) == batches_per_epoch for key in expected),
            "committed checkpoint has absent or inconsistent per-batch log coverage")


def run_formal(model, optimizer, shuffle, order, windows, config, device, signature, output, events, resume):
    latest = output / "latest.resume.pt"
    start_epoch = 0
    commits = []
    batches_per_epoch = len(order) // config["batch_size"]
    if resume:
        start_epoch, order, commits = restore_checkpoint(latest, model, optimizer, shuffle, device, signature, "formal")
        require(0 <= start_epoch <= config["epochs"], "stored epoch exceeds protocol")
        verify_commits(output / "events.jsonl", commits, start_epoch, batches_per_epoch)
        events.emit("formal_resume", last_committed_epoch=start_epoch)
    else:
        save_checkpoint(latest, pack_checkpoint(model, optimizer, shuffle, order, 0, device, signature, "formal"))
    for epoch in range(start_epoch + 1, config["epochs"] + 1):
        started = batch_clock(device)
        order = order[shuffle.permutation(len(order))]
        totals = train_epoch(model, optimizer, windows, order, config, device, epoch, events, limit=None)
        require(totals["batches"] == batches_per_epoch, "epoch ended before all updates")
        events.emit("formal_epoch_prepared", durable=True, epoch=epoch, updates=totals["batches"],
                    train_seconds=totals["seconds"], train_masked_mae_mph=totals["masked_mae_mph"])
        commits.append({"epoch": epoch, "attempt": events.attempt})
        save_started = perf_counter()
        save_checkpoint(latest, pack_checkpoint(model, optimizer, shuffle, order, epoch,
                                                device, signature, "formal", commits))
        events.emit("formal_epoch_complete", epoch=epoch, updates=totals["batches"],
                    train_seconds=totals["seconds"], checkpoint_seconds=perf_counter() - save_started,
                    wall_seconds=batch_clock(device) - started, train_masked_mae_mph=totals["masked_mae_mph"])
    verify_commits(output / "events.jsonl", commits, config["epochs"], batches_per_epoch)
    require(int(optimizer.state[model.start_conv.weight]["step"]) == config["epochs"] * batches_per_epoch,
            "optimizer does not account for all registered donor updates")
    donor = output / f"donor_epoch_{config['selection']['epoch']}.pth"
    save_checkpoint(donor, model.state_dict())
    exported = torch.load(donor, map_location="cpu", weights_only=True)
    require(exported.keys() == model.state_dict().keys()
            and all(torch.equal(t, model.state_dict()[k].detach().cpu()) for k, t in exported.items()),
            "exported donor does not strictly match the selected epoch")
    events.emit("formal_donor_saved", epoch=config["selection"]["epoch"], file=donor.name)
    write_json(output / "donor_manifest.json", {
        "status": "complete", "checkpoint": donor.name, "checkpoint_sha256": sha256_file(donor),
        "epoch": config["selection"]["epoch"], "selection_uses_validation": False,
        "run_signature": signature, "run_config_sha256": sha256_file(output / "run_config.json"),
        "split_receipt_sha256": sha256_file(output / "split_receipt.json"),
        "training_log_sha256": sha256_file(output / "events.jsonl"),
        "environment_and_seed_record": "run_config.json", "split_and_scaler_record": "split_receipt.json",
        "initialization": "fresh random weights; no prior donor loaded", "committed_epochs": commits,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("check", "smoke", "formal"), required=True)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:<visible index>")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="resume a formal run in the same output directory")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    require(args.cpu_threads > 0, "CPU threads must be positive")
    require(args.mode != "smoke" or args.device == "cpu", "registered smoke uses CPU only")
    require(not args.resume or args.mode == "formal", "resume is for formal runs only")
    if args.resume:
        require(output.is_dir(), "formal run directory for resume does not exist")
    else:
        output.mkdir(parents=True, exist_ok=False)
    with FileLock(str(output / "run.lock"), timeout=0):
        require(not (output / "donor_manifest.json").exists(), "formal donor already completed")
        log = output / "events.jsonl"
        if log.exists() and log.stat().st_size:
            with log.open("rb") as previous:
                previous.seek(-1, 2)
                unterminated = previous.read(1) != b"\n"
        else:
            unterminated = False
        with log.open("a", encoding="utf-8") as stream:
            if unterminated:
                stream.write("\n")
            events = Events(stream, uuid.uuid4().hex)
            events.emit("run_start", mode=args.mode, command=shlex.join([sys.executable, *sys.argv]),
                        resume=args.resume, requested_device=args.device)
            try:
                run_locked(args, output, events)
            except (Exception, KeyboardInterrupt) as error:
                try:
                    events.emit("run_failed", mode=args.mode, resume=args.resume,
                                error_type=type(error).__name__, reason=str(error))
                except OSError:
                    pass  # Preserve the actual exception if storage itself failed.
                raise


def run_identity(execution, config_path, resume):
    existing = json.loads(config_path.read_text()) if resume else None
    run_id = existing["run_id"] if existing is not None else uuid.uuid4().hex
    bound = {**execution, "run_id": run_id}
    signature = hashlib.sha256(json.dumps(bound, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if existing is not None:
        require(existing["run_signature"] == signature, "run configuration/data/software differs from restart")
    return bound, signature


def run_locked(args, output, events):
    init = perf_counter()
    config = json.loads(CONFIG_PATH.read_text())
    require(config["epochs"] == config["selection"]["epoch"] == 100
            and config["selection"]["strategy"] == "fixed_epoch"
            and not config["selection"]["early_stopping"]
            and config["learning_rate_schedule"] == "constant", "unexpected registered donor selection")
    device = configure_device(args.device, args.cpu_threads, config["seed"])
    windows, ranges, graphs, receipt = load_locked_inputs(config, "smoke" if args.mode == "smoke" else "formal")
    code_files = (Path(__file__), ROOT / "model.py", ROOT / "util.py", ENGINEERING / "split_protocol.py")
    execution = {
        "mode": args.mode, "configuration": config, "protocol_sha256": sha256_file(CONFIG_PATH),
        "environment": environment(device), "code_sha256": {p.name: sha256_file(p) for p in code_files},
        "split": {k: receipt[k] for k in ("split_lock_sha256", "raw_speed_prefix_sha256", "scaler_fit_from_training_inputs")},
        "seed_targets": ["python", "numpy", "torch", "cuda_if_selected", "numpy_MT19937_train_shuffle"],
        "source": "fresh initialization, or same-run restart for formal mode",
    }
    config_path = output / "run_config.json"
    bound, signature = run_identity(execution, config_path, args.resume)
    if not args.resume:
        write_json(config_path, {
            **bound, "run_signature": signature, "created_at": utc_now(),
            "command": shlex.join([sys.executable, *sys.argv]),
        })
        write_json(output / "split_receipt.json", receipt)
    events.emit("run_inputs_ready", device=str(device), run_id=bound["run_id"],
                preparation_seconds=perf_counter() - init)
    model = make_model(config, graphs, device)
    require(model.receptive_field == 13 and model.supports_len == 3 and len(model.gconv) == 8
            and all(layer.order == config["graph"]["diffusion_order"] for layer in model.gconv),
            "legacy Graph WaveNet architecture differs from protocol")
    if args.mode == "check":
        events.emit("inputs_verified", last_raw_speed_index=receipt["last_raw_speed_row_loaded"],
                    training_batches=math.ceil(len(ranges["train"].indices()) / config["batch_size"]))
        return
    optimizer = make_optimizer(config, model)
    shuffle = np.random.RandomState(config["seed"])
    order = ranges["train"].indices()
    padding = (-len(order)) % config["batch_size"]
    order = np.pad(order, (0, padding), mode="edge")
    if args.mode == "smoke":
        run_smoke(model, optimizer, shuffle, order[shuffle.permutation(len(order))], windows, ranges,
                  graphs, config, device, signature, output, events)
    else:
        run_formal(model, optimizer, shuffle, order, windows, config, device, signature, output, events, args.resume)


if __name__ == "__main__":
    main()
