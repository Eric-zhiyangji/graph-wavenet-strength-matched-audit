"""Run only the registered short CUDA smoke and synthetic operator checks."""
import argparse
from contextlib import ExitStack
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
import uuid

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("baseline-reconstruction", "engineering-validation")]

import train_donor as donor
from run_checks import ATOL, RTOL, assert_identity_of_state, compare_output, reference_propagate, tensor_digest
from support_adapter import FrozenSupportAdapter, native_adaptive_support
from preflight_strength_audit import balance

DATA_DISK = Path("/root/autodl-tmp")


def command_output(args):
    result = subprocess.run(args, capture_output=True, text=True, check=True, timeout=12)
    return result.stdout.strip()


def server_receipt(output):
    hostname = platform.node()
    kernel = platform.release()
    markers = sorted(key for key in os.environ if key.startswith("AUTODL_"))
    donor.require("microsoft" not in kernel.lower() and not os.environ.get("WSL_DISTRO_NAME"), "WSL is outside scope")
    donor.require(DATA_DISK.is_dir() and output.is_relative_to(DATA_DISK.resolve()),
                  "output must live under the AutoDL data directory")
    mount = command_output(["findmnt", "--noheadings", "--output", "TARGET,SOURCE,FSTYPE",
                            "--target", str(DATA_DISK)])
    donor.require("autodl" in hostname.lower() or markers or mount.split()[0] == str(DATA_DISK),
                  "cannot establish AutoDL identity from the remote host")
    return {
        "hostname": hostname, "kernel": kernel, "autodl_env_markers": markers, "data_mount": mount,
        "gpu_inventory": command_output([
            "nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version", "--format=csv"
        ]),
        "output_directory": str(output),
    }


def checked_hashes():
    pins = json.loads(Path(__file__).with_name("EXPECTED_SHA256.json").read_text())
    actual = {name: donor.sha256_file(ROOT / name) for name in pins}
    mismatches = [name for name in pins if pins[name] != actual[name]]
    donor.require(not mismatches, "uploaded source differs from workspace: " + ", ".join(mismatches))
    return actual


def memory_peaks(device):
    return {"allocated_bytes": torch.cuda.max_memory_allocated(device),
            "reserved_bytes": torch.cuda.max_memory_reserved(device)}


@torch.inference_mode()
def check_adapter(model, roads, device, seed):
    model.eval()
    digest = tensor_digest(model.state_dict())
    a = native_adaptive_support(model)
    a2 = a @ a
    a64 = a.cpu().numpy().astype(np.float64)
    m = torch.tensor(balance(np.ones_like(a64), a64)[0], dtype=torch.float32, device=device)
    m2 = m @ m
    donor.require(bool(torch.isfinite(m).all() and (m > 0).all()) and torch.equal(a.diag(), m.diag()),
                  "GPU maximum entropy support has invalid entries or diagonal")
    for dimension in (0, 1):
        torch.testing.assert_close(a.sum(dimension, dtype=torch.float64), m.sum(dimension, dtype=torch.float64),
                                   rtol=0, atol=1e-6)
    rng = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((3, 2, a.size(0), 12), generator=rng, device=device, dtype=torch.float32)
    aa = FrozenSupportAdapter(model, a, a2)
    equivalence = {}
    for size in (1, 3):
        def native_support_hook(module, inputs):
            donor.require(torch.equal(inputs[1][-1], a), "native A differs from the injected matrix")
        with ExitStack() as hooks:
            hooks.callback(model.gconv[0].register_forward_pre_hook(native_support_hook).remove)
            native = model(x[:size])
        adapted = aa(x[:size])
        donor.require(native.device == device and native.dtype == torch.float32 and not native.requires_grad,
                      "native comparison must use CUDA FP32 evaluation")
        equivalence[str(size)] = compare_output(adapted, native)
        assert_identity_of_state(model, aa, digest, roads)
    cells = {"AA": (a, a2, None), "MA": (m, a2, a), "AM": (a, m2, m), "MM": (m, m2, None)}
    cell_receipts = {}
    for name, (first, second, mixed_base) in cells.items():
        adapter = aa if name == "AA" else FrozenSupportAdapter(model, first, second)
        layer_inputs = {}
        checked = []
        def layer_hook(module, inputs, index):
            hidden, supports = inputs
            donor.require(hidden.device == device and hidden.dtype == torch.float32, "non-CUDA layer feature")
            donor.require(all(torch.equal(src, road) for src, road in zip(supports[:2], roads)), "road graph changed")
            layer_inputs[index] = hidden

        def mixer_hook(module, inputs, index):
            hidden = layer_inputs.pop(index)
            parts = [hidden]
            for road in roads:
                one_hop = reference_propagate(hidden, road)
                parts.extend((one_hop, reference_propagate(one_hop, road)))
            parts.extend((reference_propagate(hidden, first), reference_propagate(hidden, second)))
            torch.testing.assert_close(inputs[0], torch.cat(parts, dim=1), rtol=RTOL, atol=ATOL)
            if index == 0 and mixed_base is not None:
                wrong = reference_propagate(parts[-2], mixed_base)
                donor.require(float((parts[-1] - wrong).abs().max()) > 10 * ATOL,
                              "mixed cell does not distinguish the cross-product negative control")
            checked.append(index)

        with ExitStack() as hooks:
            for index, layer in enumerate(adapter.backbone.gconv):
                capture = layer.register_forward_pre_hook(
                    lambda mod, args, index=index: layer_hook(mod, args, index))
                mixer = layer.mlp.register_forward_pre_hook(
                    lambda mod, args, index=index: mixer_hook(mod, args, index))
                hooks.callback(capture.remove)
                hooks.callback(mixer.remove)
            output = adapter(x)
        donor.require(checked == list(range(len(model.gconv))) and bool(torch.isfinite(output).all()),
                      "four-cell check did not cover all GCN layers")
        assert_identity_of_state(model, adapter, digest, roads)
        cell_receipts[name] = {"checked_layers": checked, "physical_operators_and_weights_unchanged": True}
    return {"native_vs_injected": equivalence, "cells": cell_receipts, "atol": ATOL, "rtol": RTOL,
            "input_scope": "synthetic only", "checkpoint_role": "fresh CUDA smoke; ineligible as donor"}


def run(output, device_string, threads):
    donor.require(__debug__, "engineering assertions must be enabled")
    donor.require(threads > 0 and torch.device(device_string).type == "cuda", "positive threads and a CUDA device required")
    server = server_receipt(output)
    output.mkdir(parents=True, exist_ok=False)
    donor.write_json(output / "server.json", server)
    with (output / "events.jsonl").open("a", encoding="utf-8") as stream:
        attempt = uuid.uuid4().hex
        events = donor.Events(stream, attempt)
        try:
            hashes = checked_hashes()
            config = json.loads(donor.CONFIG_PATH.read_text())
            device = donor.configure_device(device_string, threads, config["seed"])
            donor.require(torch.version.cuda is not None, "PyTorch is not a CUDA build")
            formal_windows, _, _, formal_receipt = donor.load_locked_inputs(config, "formal")
            del formal_windows
            windows, ranges, graphs, receipt = donor.load_locked_inputs(config, "smoke")
            donor.require(receipt["scaler_fit_from_training_inputs"] == formal_receipt["scaler_fit_from_training_inputs"],
                          "smoke and formal scopes produce different training scaler")
            donor.write_json(output / "split_receipt.json", receipt)
            donor.write_json(output / "formal_input_check.json", formal_receipt)
            versions = donor.environment(device) | {"filelock": version("filelock")}
            run_config = {
                "mode": "bounded_cuda_smoke", "run_id": attempt, "environment": versions,
                "configuration": config, "source_sha256": hashes, "wrapper_sha256": donor.sha256_file(Path(__file__)),
            }
            signature = hashlib.sha256(donor.json_text(run_config).encode()).hexdigest()
            donor.write_json(output / "run_config.json", run_config | {"run_signature": signature})
            events.emit("run_start", mode=run_config["mode"], device=str(device), donor_eligible=False)
            torch.cuda.reset_peak_memory_stats(device)
            model = donor.make_model(config, graphs, device)
            optimizer = donor.make_optimizer(config, model)
            shuffle = np.random.RandomState(config["seed"])
            order = ranges["train"].indices()
            order = np.pad(order, (0, (-len(order)) % config["batch_size"]), mode="edge")
            order = order[shuffle.permutation(len(order))]
            donor.run_smoke(model, optimizer, shuffle, order, windows, ranges, graphs, config, device,
                            signature, output, events)
            smoke_peaks = memory_peaks(device)
            checkpoint = output / "smoke.checkpoint.pt"
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            donor.require(saved["mode"] == "smoke" and saved["run_signature"] == signature,
                          "expected the fresh GPU smoke checkpoint")
            model.load_state_dict(saved["model"], strict=True)
            torch.cuda.reset_peak_memory_stats(device)
            started = perf_counter()
            adapters = check_adapter(model, [road.clone() for road in model.supports], device, config["seed"])
            torch.cuda.synchronize(device)
            adapter_seconds = perf_counter() - started
            donor.write_json(output / "adapter_parity.json", adapters)
            summary = {
                "status": "PASS", "formal_train_authorized": False, "executed_formal_train": False,
                "test_evaluation": False, "smoke_peak_cuda_memory": smoke_peaks,
                "adapter_peak_cuda_memory": memory_peaks(device), "adapter_wall_seconds": adapter_seconds,
                "checkpoint_sha256": donor.sha256_file(checkpoint), "smoke": json.loads(
                    (output / "smoke_result.json").read_text()
                ),
            }
            donor.write_json(output / "preflight.json", summary)
            events.emit("gpu_preflight_complete", output=str(output), smoke_peak_cuda_memory=smoke_peaks)
        except (Exception, KeyboardInterrupt) as error:
            events.emit("run_failed", error_type=type(error).__name__, reason=str(error))
            donor.write_json(output / "preflight.json", {"status": "FAIL", "reason": str(error)})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    run(args.output_dir.resolve(), args.device, args.cpu_threads)


if __name__ == "__main__":
    main()
