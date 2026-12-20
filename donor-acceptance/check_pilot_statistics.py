"""Check registered statistics against independent synthetic weighted formulas."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scientific-pilot"))
from pilot_statistics import BLOCKS, BOOTSTRAP_SEED, bootstrap_ratios, summarize

names = [f"R{seed}" for seed in range(2026121701, 2026121706)]
n = 601
origins = np.arange(n)
counts = np.where(origins % 3 == 0, 1., 7.)
base = np.empty((n, 12, 4))
base[..., 0] = counts[:, None]
base[..., 1] = 2 * counts[:, None]
base[..., 2] = 4 * counts[:, None]
base[..., 3] = .1 * counts[:, None]
effects = {name: np.zeros(n) for name in ("AA", "MM", "MA", "AM", *names)}
effects["MM"] = np.where(origins % 3 == 0, .015, .13)
effects["MA"] = .02 + (origins % 4) * .001
effects["AM"] = .03 + (origins % 3) * .002
for index, name in enumerate(names):
    effects[name] = (.012 + .034 * index) + np.where(origins % 3 == 0, .007, .07)
arms = {k: base.copy() for k in effects}
for name, a in arms.items():
    a[:, 11, 1] += counts * effects[name]
    # Give the other horizons a different change so pooled MAE cannot pass.
    if name != "AA":
        a[:, :11, 1] += 4 * counts[:, None]
times = np.datetime64("2000-01-01T23:50") + 5 * origins * np.timedelta64(1, "m")
report, _ = summarize(arms, names, times)
expected_m = float(np.average(effects["MM"], weights=counts))
expected_r = float(np.mean([np.average(effects[x], weights=counts) for x in names]))
assert np.isclose(report["point_estimates_mph"]["M"], expected_m)
assert np.isclose(report["point_estimates_mph"]["R_mean"], expected_r)
assert not np.isclose(expected_m, effects["MM"].mean())
assert all(not np.isclose(expected_r, np.average(effects[name], weights=counts))
           for name in (names[0], names[-1]))

paired = np.column_stack([effects["MM"], effects[names[0]], effects["AM"]]) * counts[:, None]
for length in BLOCKS:
    parts = (n + length - 1) // length
    starts = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(
        0, n - length + 1, size=(19, parts))
    actual = bootstrap_ratios(paired, counts, length)
    for draw, choices in enumerate(starts):
        indices = np.concatenate([np.arange(first, first + length) for first in choices])[:n]
        np.testing.assert_allclose(actual[draw], paired[indices].sum(axis=0) / counts[indices].sum(),
                                   rtol=1e-12, atol=1e-12)
assert set(report["primary_intervals_mph"]) == {str(block) for block in BLOCKS}
print(json.dumps({"status": "PASS", "synthetic_origins": n, "source_of_labels": "constructed",
                  "unequal_target_counts": [1, 7], "random_controls": list(names),
                  "expected_M": expected_m, "expected_R_mean": expected_r,
                  "bootstrap_direct_draws_verified_per_block_length": 19,
                  "block_lengths": list(BLOCKS)}, indent=2))
