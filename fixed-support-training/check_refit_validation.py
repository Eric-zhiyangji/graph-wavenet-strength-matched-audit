"""CPU-only synthetic checks for the A/M validation entry and archive schema."""
import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import validate_refit as validation
from validate_refit import donor, refit, stats


def reject_data_open(event, arguments):
    if event == "open" and isinstance(arguments[0], (str, bytes, os.PathLike)):
        name = Path(os.fsdecode(arguments[0])).name.lower()
        if name in {"metr-la.h5", "val.npz", "test.npz"}:
            raise AssertionError(f"real speed access in CPU engineering test: {name}")


class SyntheticWindows:
    scaler = donor.StandardScaler(mean=0., std=1.)

    def __init__(self):
        self.batches = []

    def batch(self, origins, device):
        self.batches.append(origins.copy())
        level = torch.from_numpy((40. + (origins % 64) / 4).astype(np.float32)).to(device)
        xs = level[:, None, None, None].expand(-1, 2, 207, 12)
        y = (level + 1)[:, None, None, None].expand(-1, 12, 207, 1).clone()
        y[:, :, 0] = 0.
        y[(origins % 3) == 0, :, 1] = float("nan")
        y[(origins % 5) == 0, :, 2] = float("inf")
        y[(origins % 200) == 0, 11, :] = 0.
        return xs, y


class SyntheticModel(torch.nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift
        self.inputs = []

    def forward(self, xs):
        self.inputs.append(xs[:, 0, 0, -1].tolist())
        return xs[:, :1, :, -1:].expand(-1, 12, -1, 1) + self.shift


def check_loader(config, train_split):
    locked = train_split["split_lock"]["splits"]["val"]
    ids = np.arange(locked["origin_start_inclusive"], locked["origin_stop_exclusive"], dtype=np.int64)
    marker = object()
    spans = {"val": SimpleNamespace(indices=lambda: ids)}
    receipt = {**train_split, "allowed_speed_splits": ["train", "val"], "last_raw_speed_row_loaded": 27410}
    with patch.object(donor, "load_locked_inputs", return_value=(marker, spans, None, receipt)) as loader:
        windows, origins, dates, _ = validation.validation_inputs(config, train_split)
        loader.assert_called_once_with(config, "smoke")
        assert windows is marker and np.array_equal(origins, ids) and len(dates) == 3414
    for altered in ({"last_raw_speed_row_loaded": 27411}, {"allowed_speed_splits": ["train", "val", "test"]},
                    {"test_speed_and_archives_accessed": True}):
        with patch.object(donor, "load_locked_inputs", return_value=(marker, spans, None, receipt | altered)):
            must_fail(lambda: validation.validation_inputs(config, train_split), "validation prefix")


def must_fail(operation, message):
    try:
        operation()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError(f"check incorrectly accepted {message}")


def check_archive(device, directory):
    from run_pilot import terms as pilot_terms

    origins = np.arange(600)
    timestamps = np.datetime64("2000-01-01T00:00", "ns") + origins * validation.STEP
    windows = SyntheticWindows()
    models = {arm: SyntheticModel(shift).eval() for arm, shift in (("A", 0.), ("M", -.25))}
    actual = validation.run_pair(models, windows, origins, timestamps, directory, device)
    assert actual["contrast"] == "M_minus_A" and actual["effect_mph"] == .25
    assert actual["all_masked_60m_origins_retained"] == 3
    assert actual["bootstrap"]["quantiles"] == [.0125, .9875] and actual["bootstrap"]["replicates"] == 10000
    assert all(x["entirely_above_plus_delta"] and x["excludes_zero"] for x in actual["intervals_by_block"].values())
    assert len(actual["daily_60m_comparisons"]) == 3
    assert models["A"].inputs == models["M"].inputs and len(windows.batches[-1]) == 24
    np.testing.assert_array_equal(np.concatenate(windows.batches), origins)
    np.testing.assert_array_equal(np.load(directory / "raw_origins.npy"), origins)
    np.testing.assert_array_equal(np.load(directory / "origin_timestamps.npy"), timestamps)
    targets = np.load(directory / "targets_mph.npy")
    mask = np.isfinite(targets) & (targets != 0)
    np.testing.assert_array_equal(np.load(directory / "valid_mask.npy"), mask)
    with np.load(directory / "origin_statistics.npz", allow_pickle=False) as totals:
        for arm, shift in (("A", 0.), ("M", -.25)):
            prediction = np.load(directory / f"predictions_{arm}_mph.npy")
            np.testing.assert_array_equal(prediction[:, 11, -1], 40. + (origins % 64) / 4 + shift)
            error = np.load(directory / f"absolute_errors_{arm}_mph.npy")
            np.testing.assert_array_equal(error, np.where(mask, 1. - shift, 0.))
            as_pilot = pilot_terms(torch.from_numpy(prediction[..., None]), torch.from_numpy(targets[..., None]))
            np.testing.assert_array_equal(totals[f"arm_{arm}"], as_pilot)
        np.testing.assert_array_equal(totals["valid_targets_60m"], mask[:, 11].sum(1))
        np.testing.assert_array_equal(totals["difference_numerator_M_minus_A_60m"], .25 * mask[:, 11].sum(1))
        bad_m = totals["arm_M"].copy()
        bad_m[0, 0, 0] += 1
        must_fail(lambda: validation.compare({"A": totals["arm_A"], "M": bad_m}, timestamps), "paired metrics or masks")
        for effect, expected_flag in ((.03125, "entirely_within_practical_margin"),
                                      (-.125, "entirely_below_minus_delta")):
            base = totals["arm_A"]
            alternative = base.copy()
            alternative[..., 1] += effect * base[..., 0]
            report, _ = validation.compare({"A": base, "M": alternative}, timestamps)
            assert report["effect_mph"] == effect and report["intervals_by_block"]["288"][expected_flag]
    with TemporaryDirectory(dir=directory, prefix="nonfinite-") as negative_output:
        bad_model = {"A": models["A"], "M": SyntheticModel(float("nan")).eval()}
        must_fail(lambda: validation.run_pair(bad_model, SyntheticWindows(), origins, timestamps,
                                              Path(negative_output), device), "invalid M prediction")
    return {"synthetic_origins": len(origins), "tail_batch": len(windows.batches[-1]),
            "three_all_masked_origins_preserved": True, "matches_locked_pilot_terms": True}


def check_bootstrap():
    counts = (1 + np.arange(601) % 11).astype(np.int64)
    counts[::13] = 0
    d = (np.cos(np.arange(len(counts)) / 11) + .1) * counts
    for length in (288, 144, 576):
        n_blocks = (len(counts) + length - 1) // length
        rng = np.random.Generator(np.random.PCG64(2026121712))
        starts = rng.integers(0, len(counts) - length + 1, size=(7, n_blocks))
        direct = []
        for blocks in starts:
            indices = np.concatenate([np.arange(start, start + length) for start in blocks])[:len(counts)]
            direct.append(d[indices].sum() / counts[indices].sum())
        actual = stats.bootstrap_ratios(d[:, None], counts, length)
        assert actual.shape == (10000, 1)
        np.testing.assert_allclose(actual[:7, 0], direct, rtol=0, atol=1e-14)


def run(output):
    root = refit.ROOT
    package = root / "fixed-support-training/formal-metrla-seed20261218"
    run = package / "backup/run"
    panel = root / "donor-acceptance/support_panel.npz"
    readiness = panel.with_name("cuda_readiness.json")
    donor_dir = root / "donor-acceptance/backups/donor-metrla-seed20261217"
    device = donor.configure_device("cpu", 4, refit.SEED)
    sources = [run / arm / validation.CHECKPOINT for arm in refit.ARMS]
    before = [(donor.sha256_file(path), path.stat().st_mtime_ns) for path in sources]
    with patch.object(donor.h5py, "File", side_effect=AssertionError("unexpected HDF access")) as hdf:
        models, config, train_split, provenance = validation.load_pair(
            run, package / "verified/completion_audit.json", panel, readiness, donor_dir, device)
        with torch.inference_mode():
            scaler = donor.StandardScaler(mean=train_split["scaler_fit_from_training_inputs"]["mean"],
                                          std=train_split["scaler_fit_from_training_inputs"]["std_population"])
            for size in (1, 3):
                xs = torch.randn(size, 2, 207, 12)
                for model in models.values():
                    value = donor.predicted_speed(model, xs, scaler)
                    assert value.shape == (size, 12, 207, 1) and value.dtype == torch.float32
                    assert bool(torch.isfinite(value).all()) and not value.requires_grad
        with patch.dict(validation.ACCEPTED_SHA256, {"A": "0" * 64}):
            must_fail(lambda: validation.load_pair(run, package / "verified/completion_audit.json", panel,
                                                   readiness, donor_dir, device), "wrong final A checkpoint")
        check_loader(config, train_split)
        with TemporaryDirectory(prefix="gwn-refit-validation-synthetic-") as work:
            fixture = check_archive(device, Path(work))
        check_bootstrap()
        hdf.assert_not_called()
    assert before == [(donor.sha256_file(path), path.stat().st_mtime_ns) for path in sources]
    output.mkdir(parents=True, exist_ok=False)
    donor.write_json(output / "engineering_receipt.json", {"status": "PASS", "device": "cpu",
                     "real_speed_accessed": False, "synthetic_predictions_only": True, "training_steps": 0,
                     "checkpoint_shapes_checked_for_batch_sizes": [1, 3], "strict_reload": list(models),
                     "negative_checks": ["wrong checkpoint SHA", "test boundary", "changed mask", "nonfinite prediction"],
                     "paired_archive": fixture, "bootstrap_blocks_checked": list(stats.BLOCKS),
                     "registered_replicates_checked": stats.REPLICATES, "practical_margin_cases_checked": True,
                     "checkpoint_files_unchanged": True,
                     "validation_code_sha256": donor.sha256_file(Path(validation.__file__)),
                     "test_code_sha256": donor.sha256_file(Path(__file__)), "provenance": provenance})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("engineering assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    sys.addaudithook(reject_data_open)
    run(parser.parse_args().output)
