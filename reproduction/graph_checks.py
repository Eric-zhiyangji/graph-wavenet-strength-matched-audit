"""Numerical audit for independent A/M graph generation."""
import logging

import numpy as np
import torch

from preflight_strength_audit import balance, compare
from protocol import ARMS, require
from support_adapter import native_adaptive_support

GRAPH_NAMES = ("A", "A2", "M", "M2")
SECOND_ORDER_TOLERANCE = 1e-6
LOGGER = logging.getLogger(__name__)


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


def g1_diagnostics(arrays, roads, matched):
    """Apply the A/M portion of the executed G1 support-panel gates."""
    a, m, a2, m2 = (arrays[name].astype(np.float64) for name in GRAPH_NAMES)
    require(np.isfinite(a).all() and (a > 0).all(), "invalid donor support")
    mask = ((roads[0] > 0) | (roads[1] > 0)) & ~np.eye(len(a), dtype=bool)
    original = compare(a, a, mask)
    fp64, fp32 = compare(a, matched, mask), compare(a, m, mask)
    square = compare(a2, m2, mask)
    require(all(np.isfinite(v).all() and (v > 0).all() for v in (matched, m, m2)),
            "G1 alternative must be finite and positive")
    for audit, tolerance in ((fp64, 1e-10), (fp32, 1e-6)):
        require(max(audit[key] for key in ("row_error", "column_error", "diagonal_error")) <= tolerance
                and abs(audit["total"] - original["total"]) / original["total"] <= 1e-7,
                "G1 first-order matching gate failed")
    require(np.array_equal(m.diagonal(), a.diagonal())
            and max(abs(v - 1) for v in square["row_sum_range"]) <= 1e-6,
            "G1 diagonal or M² row-sum gate failed")
    require(fp32["frobenius_off_relative"] >= .05 and fp32["mean_top5_overlap"] <= .90,
            "G1 separate graph structure gate failed")
    return {"M_fp64": fp64, "M_fp32": fp32, "A2": compare(a2, a2, mask), "M2": square}


@torch.inference_mode()
def make_panel(model, roads, group_id):
    a = native_adaptive_support(model)
    reference = a.cpu().numpy().astype(np.float64)
    matched, iterations = balance(np.ones_like(reference), reference)
    m = torch.as_tensor(matched, device=a.device, dtype=torch.float32)
    arrays = {"A": a.cpu().numpy(), "A2": (a @ a).cpu().numpy(),
              "M": m.cpu().numpy(), "M2": (m @ m).cpu().numpy()}
    diagnostics = (g1_diagnostics(arrays, roads, matched) if group_id == "G1"
                   else graph_diagnostics(arrays, roads, matched, a.device))
    return arrays, diagnostics | {"IPF_iterations": iterations}
