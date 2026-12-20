"""Bounded A/M engineering checks using synthetic batches and the accepted graph panel."""
import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

import train_refit as refit
from train_refit import donor


class SyntheticWindows:
    def __init__(self, count, scaler):
        generator = torch.Generator().manual_seed(117)
        self.inputs = torch.randn(count, 2, 207, 12, generator=generator)
        self.labels = 50 + 15 * torch.randn(count, 12, 207, 1, generator=generator)
        self.labels[:, :, ::11] = 0
        self.scaler = scaler

    def batch(self, origins, device):
        return self.inputs[origins].to(device), self.labels[origins].to(device)


def same_values(left, right):
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_values(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(same_values(a, b) for a, b in zip(left, right))
    return left == right


def verify_update(model, optimizer, initial, roads, first, second):
    refit.verify_graphs(model, roads, first, second)
    active = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    optimized = optimizer.param_groups[0]["params"]
    donor.require(list(map(id, active.values())) == list(map(id, optimized)), "optimizer parameter list differs")
    donor.require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in active.values()),
                  "trainable parameter missing a finite gradient")
    donor.require(bool(torch.count_nonzero(active["start_conv.weight"].grad))
                  and not torch.equal(active["start_conv.weight"].detach().cpu(), initial["start_conv.weight"]),
                  "no valid backbone gradient or update")
    donor.require(all(p.grad is None and torch.equal(p.detach().cpu(), initial[name])
                      for name, p in model.named_parameters() if not p.requires_grad), "frozen parameter changed")


def verify_rng(path, shuffle, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)["rng"]
    name, values, cursor, gaussian, variance = shuffle.get_state()
    restored = {"python": refit.random.getstate(), "shuffle_numpy": (name, values.tolist(), cursor, gaussian, variance),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
    donor.require(same_values(saved, restored), "restored Python, NumPy or Torch RNG differs")


@torch.no_grad()
def verify_native(initial, config, roads, matrices, model, inputs, device):
    native = donor.gwnet(torch.device("cpu"), supports=(*roads, matrices["A"]), **config["model"]).to(device)
    native.load_state_dict(initial, strict=True)
    native.supports = tuple(torch.as_tensor(value, device=device) for value in native.supports)
    native.eval()
    model.eval()
    expected, actual = native(inputs), model(inputs)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    return float((actual - expected).abs().max())


def verify_registration_and_exports(output, config, roads, matrices, sources, windows, order, device):
    output.mkdir()
    options = {**config, "epochs": 1, "checkpoint": {"formal_selection": "synthetic_epoch_1.pth"}}
    # Simulate interruption after writing an initial file, before pair registration.
    donor.save_checkpoint(output / "initial_backbone.pt", {})
    receipt = {"synthetic": True, "real_batches": 0}
    specification, initial = refit.register_pair(output, options, roads, matrices, sources, receipt, device)
    reopened, same_initial = refit.register_pair(output, options, roads, matrices, sources, receipt, device)
    donor.require(specification == reopened and same_values(initial, same_initial), "restart changed pair registration")
    results = {}
    for arm in refit.ARMS:
        results[arm] = refit.train_arm(output / arm, arm, specification, initial, options, roads, matrices,
                                       windows, order, device, resume=False)
    a = refit.train_arm(output / "A", "A", reopened, same_initial, options, roads, matrices,
                        windows, order, device, resume=True)
    donor.require(a == results["A"] and a["epoch_orders"] == results["M"]["epoch_orders"]
                  and a["updates"] == results["M"]["updates"] == 1, "synthetic export or resume differs")


def run(args):
    started = perf_counter()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config, matrices, split, sources = refit.load_assets(args.panel, args.readiness, args.donor_dir)
    device = donor.configure_device(args.device, args.cpu_threads, refit.SEED)
    donor.require(not args.check_train_loader or device.type == "cpu", "real loader check is CPU-only")
    donor.require(donor.sha256_file(donor.ROAD_PATH) == split["road_graph_sha256"], "road graph digest differs")
    _, _, roads = donor.load_adj(donor.ROAD_PATH, config["graph"]["adjacency"])
    donor.require([refit.matrix_hash(road) for road in roads] == split["phys_support_sha256"], "physical graphs differ")
    if args.check_train_loader:
        reader, ranges, _, receipt = donor.load_locked_inputs(config, "formal")
        donor.require(receipt == split and len(reader.speed) == 23986 and len(ranges["train"].indices()) == 23963,
                      "training-only loader failed to reproduce the locked split and scaler")
        del reader

    refit.save_initialization(output / "initial_backbone.pt", config, roads, matrices)
    initial = torch.load(output / "initial_backbone.pt", map_location="cpu", weights_only=True)
    num_samples = config["batch_size"] if device.type == "cuda" else 2
    # Only one synthetic batch per check epoch, including in the restart test.
    config["batch_size"] = num_samples
    windows = SyntheticWindows(num_samples, donor.StandardScaler(
        mean=split["scaler_fit_from_training_inputs"]["mean"], std=split["scaler_fit_from_training_inputs"]["std_population"]))
    order = refit.initial_order(np.arange(num_samples, dtype=np.int64), num_samples)
    signature = "synthetic-refit-engineering"
    arms, options, shapes, results = {}, {}, {}, {}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with (output / "events.jsonl").open("w") as stream:
        def step(label, model, optimizer, shuffle, ordering, epoch, commits):
            path = output / f"{label}.resume.pt"
            events = donor.Events(stream, label)
            ordering, metrics = refit.train_and_commit(model, optimizer, shuffle, ordering, windows, config, device,
                                                        epoch, events, path, signature, commits)
            donor.verify_commits(output / "events.jsonl", commits, epoch, 1)
            results[f"{label}_epoch_{epoch}"] = metrics["batch_seconds"][0]
            return path, ordering

        for arm in refit.ARMS:
            first, second = matrices[arm], matrices[arm + "2"]
            model, optimizer = refit.make_arm(config, roads, first, second, initial, device)
            donor.require(not any(name.startswith("nodevec") for name, _ in model.named_parameters()),
                          "adaptive embeddings present")
            options[arm] = {key: value for key, value in optimizer.param_groups[0].items() if key != "params"}
            shapes[arm] = refit.trainable_signature(model)
            shuffle, commits = refit.start_shuffle(config), []
            path, order_after = step(arm, model, optimizer, shuffle, order, 1, commits)
            verify_update(model, optimizer, initial, roads, first, second)
            arms[arm] = (path, order_after, commits)
            if arm == "A":
                a, adam_a = model, optimizer
                _, next_order = step("A_continued", a, adam_a, shuffle, order_after, 2, commits.copy())
        donor.require(options["A"] == options["M"] and shapes["A"] == shapes["M"], "arm optimizer or parameter mismatch")
        first_path, order_a, commits_a = arms["A"]
        donor.require(np.array_equal(order_a, arms["M"][1]), "arm step orders differ")
        paired_rng = [torch.load(arms[arm][0], map_location="cpu", weights_only=True)["rng"] for arm in refit.ARMS]
        donor.require(same_values(*paired_rng), "paired arm RNG streams differ")
        clone, adam_clone = refit.make_arm(config, roads, matrices["A"], matrices["A2"], initial, device)
        shuffle_clone, commits_clone = refit.start_shuffle(config), []
        step("same_support", clone, adam_clone, shuffle_clone, order, 1, commits_clone)
        restored, adam_restored = refit.make_arm(config, roads, matrices["A"], matrices["A2"], initial, device)
        restored_shuffle = np.random.RandomState(0)
        epoch, replay_order, loaded_commits = donor.restore_checkpoint(
            first_path, restored, adam_restored, restored_shuffle, device, signature, refit.MODE)
        donor.require(epoch == 1 and np.array_equal(replay_order, order_a) and loaded_commits == commits_a
                      and same_values(clone.state_dict(), restored.state_dict())
                      and same_values(adam_clone.state_dict(), adam_restored.state_dict()),
                      "strict restore or same-support train-mode update differs")
        verify_rng(first_path, restored_shuffle, device)
        refit.verify_graphs(restored, roads, matrices["A"], matrices["A2"])
        with torch.no_grad():
            restored.eval()
            clone.eval()
            for n in (1, 2):
                xs, _ = windows.batch(np.arange(n), device)
                torch.testing.assert_close(restored(xs), clone(xs), rtol=0, atol=0)
        _, actual_order = step("A_reloaded", restored, adam_restored, restored_shuffle, replay_order, epoch + 1,
                               loaded_commits)
        donor.require(np.array_equal(next_order, actual_order) and same_values(a.state_dict(), restored.state_dict())
                      and same_values(adam_a.state_dict(), adam_restored.state_dict()), "resumed second update differs")
        verify_update(restored, adam_restored, initial, roads, matrices["A"], matrices["A2"])
        native_probe, _ = refit.make_arm(config, roads, matrices["A"], matrices["A2"], initial, device)
        native_error = verify_native(initial, config, roads, matrices, native_probe, xs, device)

    cpu_path_check = device.type == "cpu"
    if cpu_path_check:
        verify_registration_and_exports(output / "synthetic_runner", config, roads, matrices, sources,
                                        windows, order, device)
    receipt = {
        "status": "PASS", "mode": "synthetic_only_training", "seed": refit.SEED,
        "sources": sources, "entry_sha256": donor.sha256_file(Path(refit.__file__)),
        "check_sha256": donor.sha256_file(Path(__file__)), "environment": donor.environment(device),
        "initial_sha256": donor.sha256_file(output / "initial_backbone.pt"), "synthetic_batch_size": num_samples,
        "synthetic_updates": len(results) + 2 * cpu_path_check, "batch_seconds": results,
        "total_seconds": donor.batch_clock(device) - started,
        "peak_cuda_bytes": {"allocated": torch.cuda.max_memory_allocated(device),
                            "reserved": torch.cuda.max_memory_reserved(device)} if device.type == "cuda" else None,
        "checks": {name: "PASS" for name in ("shared_initial_weights", "archive_graphs_exact", "gradients_and_update",
                    "buffers_unchanged", "parameter_and_adam_parity", "same_support_exact", "strict_reload_and_resume",
                    "rng_stream_and_restore_exact", "native_readout_parity", "no_validation_or_test_archive_access")},
        "trainable_parameter_tensors": len(shapes["A"]),
        "trainable_parameter_elements": sum(int(np.prod(shape)) for shape in shapes["A"].values()),
        "native_vs_explicit_max_abs_normalized": native_error, "real_batches": 0,
        "synthetic_pair_registration_export_and_resume_verified": cpu_path_check,
        "training_only_loader_receipt_verified": args.check_train_loader, "formal_training_started": False,
        "validation_and_test_speed_accessed": False,
    }
    donor.write_json(output / "smoke_result.json", receipt)
    print(donor.json_text(receipt))


def block_held_out_archives(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        donor.require(Path(os.fsdecode(args[0])).name not in {"val.npz", "test.npz"}, "held-out archive access")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    refit.asset_arguments(parser)
    parser.add_argument("--check-train-loader", action="store_true")
    sys.addaudithook(block_held_out_archives)
    run(parser.parse_args())
