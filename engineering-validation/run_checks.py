"""Run CPU engineering checks only. Model inputs are entirely synthetic."""
import argparse
from collections import OrderedDict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import platform
import sys

import h5py
import numpy as np
import scipy
import torch
from torch.nn import functional as F

from split_protocol import ROOT, sha256_file, verify_and_lock
from support_adapter import FrozenSupportAdapter, native_adaptive_support

sys.path[:0] = [str(ROOT), str(ROOT / "refine-logs")]
from model import gwnet, nconv
from util import load_adj
from preflight_strength_audit import balance

ATOL = 1e-6
RTOL = 1e-5
CPU = torch.device("cpu")
SEED = 20261217
REPRESENTATIVES = ("metr_exp1_best_3.36.pth", "metr_epoch_7_2.99.pth")


def tensor_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(repr((name, array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def checkpoint_inventory(road_supports):
    backbone = gwnet(CPU, 207, supports=road_supports).eval()
    results = {}
    for path in sorted((ROOT / "garage").glob("*.pth")):
        state = torch.load(path, map_location=CPU, weights_only=True)
        assert isinstance(state, OrderedDict)
        assert all(t.device == CPU and torch.isfinite(t).all() for t in state.values())
        backbone.load_state_dict(state, strict=True)
        results[path.name] = {
            "sha256": sha256_file(path), "tensor_sha256": tensor_digest(state), "strict_load": True,
            "unused_residual_convs_sha256": tensor_digest({
                k: t for k, t in state.items() if k.startswith("residual_convs.")
            }),
            "tensor_count": len(state),
            "batchnorm_updates": [int(t) for k, t in state.items() if k.endswith("num_batches_tracked")],
            "representative_shapes": {k: list(state[k].shape) for k in (
                "nodevec1", "nodevec2", "start_conv.weight", "filter_convs.0.weight",
                "skip_convs.0.weight", "gconv.0.mlp.mlp.weight", "end_conv_1.weight", "end_conv_2.weight",
            )},
        }
    assert results["metr_epoch_1_3.36.pth"]["tensor_sha256"] == results[
        "metr_exp1_best_3.36.pth"]["tensor_sha256"]
    return backbone, results


def reference_propagate(x, support):
    """Independent axis calculation using batched matmul instead of einsum."""
    return (x.transpose(-1, -2) @ support).transpose(-1, -2)


def assert_identity_of_state(donor, adapted, original_digest, road_supports):
    assert tensor_digest(donor.state_dict()) == original_digest
    assert tensor_digest(adapted.backbone.state_dict()) == original_digest
    assert len(adapted.backbone.supports) == len(road_supports)
    for expected, donor_road, adapted_road in zip(road_supports, donor.supports, adapted.backbone.supports):
        assert torch.equal(donor_road, expected) and torch.equal(adapted_road, expected)
        assert donor_road.data_ptr() != adapted_road.data_ptr()
    for native, copy in zip(donor.parameters(), adapted.backbone.parameters()):
        assert native.data_ptr() != copy.data_ptr() and not copy.requires_grad
    assert all(not layer.training for layer in donor.modules())
    assert all(not layer.training for layer in adapted.modules())


def check_diffusion_channels(adapter, x, first, second, roads, mixed_base=None):
    layer_inputs = [None] * len(adapter.backbone.gconv)
    checked = []
    def capture_layer(module, inputs, index):
        hidden, native_supports = inputs
        assert hidden.dtype == torch.float32 and hidden.device == CPU
        assert all(torch.equal(a, b) for a, b in zip(native_supports[:2], roads))
        layer_inputs[index] = hidden

    def check_mixer(module, inputs, index):
        hidden = layer_inputs[index]
        terms = [hidden]
        for road in roads:
            p1 = reference_propagate(hidden, road)
            terms.extend((p1, reference_propagate(p1, road)))
        terms.extend((reference_propagate(hidden, first), reference_propagate(hidden, second)))
        expected = torch.cat(terms, dim=1)
        torch.testing.assert_close(inputs[0], expected, rtol=RTOL, atol=ATOL)
        if index == 0 and mixed_base is not None:
            # A mixed arm must differ from chaining its first operator with
            # the unsquared base matrix chosen for its second slot.
            mixed_wrong = reference_propagate(terms[-2], mixed_base)
            assert float((mixed_wrong - terms[-1]).abs().max()) > 10 * ATOL
        checked.append(index)

    with ExitStack() as hooks:
        for index, layer in enumerate(adapter.backbone.gconv):
            pre = layer.register_forward_pre_hook(
                lambda mod, args, index=index: capture_layer(mod, args, index))
            mix = layer.mlp.register_forward_pre_hook(
                lambda mod, args, index=index: check_mixer(mod, args, index))
            hooks.callback(pre.remove)
            hooks.callback(mix.remove)
        output = adapter(x)
    assert checked == list(range(len(adapter.backbone.gconv)))
    return output, checked


def compare_output(adapted, native):
    torch.testing.assert_close(adapted, native, rtol=RTOL, atol=ATOL)
    abs_difference = (adapted - native).abs()
    allowance = ATOL + RTOL * native.abs()
    return {
        "shape": list(native.shape), "elements": native.numel(),
        "device": str(native.device), "dtype": str(native.dtype),
        "max_absolute_difference": float(abs_difference.max()),
        "max_fraction_of_elementwise_tolerance": float((abs_difference / allowance).max()),
        "all_elements_within_tolerance": True,
    }


def expect_rejection(call, words):
    try:
        call()
    except (ValueError, RuntimeError) as error:
        assert words in str(error)
    else:
        raise AssertionError(f"expected rejection containing {words!r}")


@torch.inference_mode()
def test_checkpoint(backbone, checkpoint, roads):
    backbone.load_state_dict(torch.load(checkpoint, map_location=CPU, weights_only=True), strict=True)
    original_digest = tensor_digest(backbone.state_dict())
    a1 = native_adaptive_support(backbone)
    a2 = a1 @ a1
    a64 = a1.numpy().astype(np.float64)
    m1 = torch.tensor(balance(np.ones_like(a64), a64)[0], dtype=torch.float32)
    m2 = m1 @ m1
    torch.testing.assert_close(m1.sum(dim=0), a1.sum(dim=0), rtol=0, atol=1e-6)
    torch.testing.assert_close(m1.sum(dim=1), a1.sum(dim=1), rtol=0, atol=1e-6)
    assert torch.equal(m1.diag(), a1.diag()) and (m1 > 0).all()
    source = 5
    one_hot = torch.zeros(1, 1, a1.shape[0], 1)
    one_hot[0, 0, source, 0] = 1
    for support in (*roads, a1, m1):
        torch.testing.assert_close(nconv()(one_hot, support)[0, 0, :, 0], support[source], rtol=0, atol=0)

    rng = torch.Generator(device=CPU).manual_seed(SEED)
    x = torch.randn((3, 2, 207, 12), generator=rng, dtype=torch.float32, device=CPU)
    x[:, 1] = torch.rand((3, 207, 12), generator=rng, dtype=torch.float32, device=CPU)
    no_op = FrozenSupportAdapter(backbone, a1, a2)
    native_checks = {}
    def check_native_support(module, inputs):
        assert torch.equal(inputs[1][-1], a1)

    for size in (1, 3):
        input_batch = x[:size]
        handle = backbone.gconv[0].register_forward_pre_hook(check_native_support)
        try:
            native = backbone(input_batch)
        finally:
            handle.remove()
        adapted = no_op(input_batch)
        native_checks[str(size)] = compare_output(adapted, native)
        assert native.shape == (size, 12, 207, 1) and torch.isfinite(adapted).all()
        assert not native.requires_grad and not adapted.requires_grad
        explicitly_padded = F.pad(input_batch, (1, 0, 0, 0))
        assert torch.equal(backbone(explicitly_padded), native)
        assert torch.equal(no_op(explicitly_padded), adapted)
        assert_identity_of_state(backbone, no_op, original_digest, roads)

    cells = {"AA": (a1, a2, None), "MA": (m1, a2, a1), "AM": (a1, m2, m1), "MM": (m1, m2, None)}
    four_cells = {}
    for label, (first, second, mixed_base) in cells.items():
        adapter = no_op if label == "AA" else FrozenSupportAdapter(backbone, first, second)
        output, checked = check_diffusion_channels(adapter, x, first, second, roads, mixed_base)
        assert output.shape == (3, 12, 207, 1) and torch.isfinite(output).all()
        assert all(torch.equal(layer.first, first) and torch.equal(layer.second, second)
                   for layer in adapter.backbone.gconv)
        assert_identity_of_state(backbone, adapter, original_digest, roads)
        four_cells[label] = {"checked_gcn_layers_zero_based": checked, "all_seven_groups_match": True,
                             "persistent_state_equal": True, "physical_graphs_equal": True,
                             "cross_product_excluded": True if mixed_base is not None else None}

    expect_rejection(lambda: no_op(x.double()), "requires FP32")
    expect_rejection(lambda: no_op(torch.empty_like(x, device="meta")), "share a device")
    expect_rejection(lambda: FrozenSupportAdapter(backbone, a1.double(), a2), "FP32")
    expect_rejection(lambda: FrozenSupportAdapter(backbone, a1.to("meta"), a2), "donor device")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expect_rejection(lambda: no_op(x), "autocast disabled")
    no_op.backbone.bn[0].train()
    expect_rejection(lambda: no_op(x), "requires eval()")
    no_op.eval()
    assert_identity_of_state(backbone, no_op, original_digest, roads)

    return {"native_equivalence_by_batch_size": native_checks, "four_cells": four_cells,
            "same_first_order_matrix_as_native_forward_bitwise": True,
            "pads_12_step_input_identically_to_explicit_padding": True,
            "one_hot_source_direction": True, "rejected_mixed_precision_device_and_training_mode": True}


def main():
    if not __debug__:
        raise RuntimeError("engineering assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checks", choices=("all", "adapter", "split"), default="all")
    args = parser.parse_args()
    sensor_ids, _, graphs = load_adj(ROOT / "data/sensor_graph/adj_mx.pkl", "doubletransition")
    output = {"scope": "CPU engineering, synthetic model inputs only",
              "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                          "numpy": np.__version__, "h5py": h5py.__version__, "scipy": scipy.__version__}}
    if args.checks in ("all", "adapter"):
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(SEED)
        road_supports = [torch.tensor(np.asarray(graph), dtype=torch.float32, device=CPU) for graph in graphs]
        backbone, output["inventory"] = checkpoint_inventory(road_supports)
        road_reference = [road.clone() for road in road_supports]
        output["road_supports_sha256"] = tensor_digest(dict(zip(("forward", "backward"), road_reference)))
        output["adapter"] = {name: test_checkpoint(backbone, ROOT / "garage" / name, road_reference)
                             for name in REPRESENTATIVES}
        output["torch_settings"] = {"rtol": RTOL, "atol": ATOL, "seed": SEED, "device": "cpu",
                                    "float32_matmul_precision": "highest", "threads": 1,
                                    "deterministic_algorithms": True, "autocast": False}
        output["code_sha256"] = {path.name: sha256_file(path) for path in (
            ROOT / "model.py", Path(__file__).with_name("support_adapter.py"), Path(__file__),
            ROOT / "util.py", ROOT / "refine-logs" / "preflight_strength_audit.py",
        )}
    if args.checks in ("all", "split"):
        output["split_lock"] = verify_and_lock(ROOT, sensor_ids)
        output["split_lock"]["road_graph_sha256"] = sha256_file(ROOT / "data/sensor_graph/adj_mx.pkl")
        output["split_lock"]["protocol_code_sha256"] = sha256_file(Path(__file__).with_name("split_protocol.py"))
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
