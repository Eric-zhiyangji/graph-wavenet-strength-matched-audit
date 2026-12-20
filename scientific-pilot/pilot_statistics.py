"""Statistics locked in refine-logs/EXPERIMENT_PLAN.md."""
import numpy as np

DELTA = .05
BLOCKS = (288, 144, 576)
BOOTSTRAP_SEED = 2026121712
REPLICATES = 10_000


def horizon_metrics(totals):
    counts, absolute, squared, percentage = totals.sum(axis=0).T
    if not np.all(counts > 0):
        raise ValueError("no valid labels for one or more horizons")
    mae, rmse, mape = absolute / counts, np.sqrt(squared / counts), 100 * percentage / counts
    return {
        "mae_mph": mae.tolist(), "rmse_mph": rmse.tolist(), "mape_percent": mape.tolist(),
        "macro_horizon_average": [mae.mean(), rmse.mean(), mape.mean()],
        "valid_count_by_horizon": counts.astype(int).tolist(),
    }


def bootstrap_ratios(diffs, counts, length):
    """Paired, noncircular moving-block bootstrap with a truncated final block."""
    n = len(counts)
    parts = (n + length - 1) // length
    sizes = np.full(parts, length)
    sizes[-1] = n - (parts - 1) * length
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    starts = rng.integers(0, n - length + 1, size=(REPLICATES, parts))
    prefix = np.vstack([np.zeros(diffs.shape[1] + 1), np.cumsum(
        np.column_stack([diffs, counts]), axis=0, dtype=np.float64)])
    sampled = (prefix[starts + sizes] - prefix[starts]).sum(axis=1)
    if not np.all(sampled[:, -1] > 0):
        raise ValueError("bootstrap draw contains no eligible targets")
    return sampled[:, :-1] / sampled[:, -1:]


def summarize(arms, random_names, timestamps):
    # Each input is origin x horizon x [eligible count, |e|, e², |e/y|].
    aa = arms["AA"]
    for name, table in arms.items():
        if not np.array_equal(table[..., 0], aa[..., 0]):
            raise ValueError(f"mask changed in {name}")
    counts = aa[:, 11, 0]
    if counts.sum() == 0:
        raise ValueError("no eligible hour-ahead labels")
    d = {name: table[:, 11, 1] - aa[:, 11, 1] for name, table in arms.items() if name != "AA"}
    random_mean = np.stack([d[name] for name in random_names]).mean(axis=0)
    contrasts = {
        "M": d["MM"], "R_mean": random_mean,
        "first_given_A2": d["MA"], "second_given_A": d["AM"],
        "first_given_M2": d["MM"] - d["AM"], "second_given_M": d["MM"] - d["MA"],
        "interaction": d["MM"] - d["MA"] - d["AM"],
    }
    data = np.column_stack(list(contrasts.values()))
    points = data.sum(axis=0) / counts.sum()
    intervals = {}
    diagnostics = {}
    for length in BLOCKS:
        draws = bootstrap_ratios(data, counts, length)
        intervals[str(length)] = np.quantile(draws[:, :2], [.0125, .9875], axis=0).T
        if length == BLOCKS[0]:
            diagnostics = dict(zip(list(contrasts)[2:], np.quantile(draws[:, 2:], [.025, .975], axis=0).T.tolist()))
    days = timestamps.astype("datetime64[D]")
    by_day, drop_day = {}, []
    for day in np.unique(days):
        select = days == day
        day_counts = counts[select].sum()
        keep_count = counts[~select].sum()
        if not keep_count:
            raise ValueError("leave-one-date-out comparison has no targets")
        without = data[~select, :2].sum(axis=0) / keep_count
        drop_day.append(without)
        by_day[str(day)] = {
            "valid_60m_targets": int(day_counts),
            "daily_primary_differences_mph": (data[select, :2].sum(axis=0) / day_counts).tolist() if day_counts else None,
            "remaining_valid_60m_targets": int(keep_count), "leave_date_out_mph": without.tolist(),
        }
    main = intervals["288"]
    if (main[:, 0] > DELTA).all() and all((intervals[str(k)][:, 0] > 0).all() for k in BLOCKS[1:]) and (np.asarray(drop_day) > 0).all():
        decision = "propose_matched_retraining"
    elif all((bounds[:, 0] > -DELTA).all() and (bounds[:, 1] < DELTA).all() for bounds in intervals.values()):
        decision = "conditional_practical_equivalence"
    elif (main[:, 1] <= DELTA).all():
        decision = "practical_original_advantage_excluded"
    else:
        decision = "mixed_or_inconclusive"
    report = {
        "primary_order": ["M", "R_mean"], "delta_mph": DELTA,
        "point_estimates_mph": dict(zip(contrasts, points.tolist())),
        "primary_intervals_mph": {key: val.tolist() for key, val in intervals.items()},
        "factorial_pointwise_intervals_mph": diagnostics,
        "random_seed_points_mph": {name: float(d[name].sum() / counts.sum()) for name in random_names},
        "valid_60m_targets": int(counts.sum()), "daily_primary_comparisons": by_day,
        "preregistered_decision": decision,
        "arms": {name: horizon_metrics(totals) for name, totals in arms.items()},
        "bootstrap_replicates": REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
    }
    random_values = list(report["random_seed_points_mph"].values())
    report["random_seed_point_range_mph"] = [min(random_values), max(random_values)]
    return report, {"valid_targets_60m": counts, **d, **contrasts}
