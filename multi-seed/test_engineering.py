"""CPU-only verification with synthetic model inputs, graphs and statistics."""
from contextlib import redirect_stderr
from dataclasses import replace
from functools import cached_property
import hashlib
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import protocol as p
import run_groups as run
import summarize as s
from check_refit_validation import SyntheticModel, SyntheticWindows

CPU = torch.device("cpu")
G2 = p.Group("G2", 20261219, 20261220)
G3 = p.Group("G3", 20261221, 20261222)


def reject_speed_access(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        name = Path(os.fsdecode(args[0])).name.lower()
        if name in {"metr-la.h5", "train.npz", "val.npz", "test.npz"}:
            raise AssertionError(f"synthetic-only test tried opening {name}")


class TrainingWindows:
    scaler = run.donor.StandardScaler(mean=40., std=5.)

    def __init__(self):
        self.batches = []

    def batch(self, origins, device):
        assert device == CPU
        self.batches.append(origins.copy())
        noise = torch.arange(207, dtype=torch.float32)[None, None, :, None] / 207
        level = torch.tensor(origins, dtype=torch.float32)[:, None, None, None] / 10.
        x = (level + noise).expand(-1, 2, -1, 12)
        y = (40. + noise + level).expand(-1, 12, -1, 1).clone()
        return x, y


class Engineering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.addaudithook(reject_speed_access)
        run.donor.configure_device("cpu", 1, G2.donor_seed)
        eye = np.eye(207, dtype=np.float32)
        cls.roads = (np.roll(eye, 1, axis=1), np.roll(eye, -1, axis=1))

    @cached_property
    def graph_fixture(self):
        # Keep the original fixture while containing any graph error to the test that needs it.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(G2.donor_seed)
            model = run.donor.make_model(G2.donor_config, self.roads, CPU).eval()
            matrices, diagnostics = run.am_graphs(model, self.roads)
        return model, matrices, diagnostics

    @property
    def matrices(self):
        return self.graph_fixture[1]

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / p.WORK_NAME

    def test_01_frozen_hashes_and_registered_group_seeds(self):
        p.verify_locks()
        self.assertEqual(G2.donor_config["seed"], 20261219)
        self.assertEqual(G2.refit_config["seed"], 20261220)
        self.assertEqual(G3.donor_config["seed"], 20261221)
        self.assertEqual(G3.refit_config["seed"], 20261222)
        for invalid in (("G2", 20261221, 20261220), ("G3", 20261221, 20261220), ("G4", 20261221, 20261222)):
            with self.assertRaisesRegex(ValueError, "group and seed mismatch"):
                p.Group(*invalid)
        for group in (G2, G3):
            for config in (group.donor_config, group.refit_config):
                self.assertEqual((config["epochs"], config["batch_size"], config["selection"]["epoch"]), (100, 64, 100))
                self.assertEqual((config["optimizer"]["lr"], config["optimizer"]["weight_decay"]), (.001, .0001))

    def test_02_r_test_and_occupied_or_cross_group_paths_refused(self):
        parser = run.parser()
        common = ["--work-root", str(self.root), "--group-id", "G2", "--donor-seed", "20261219", "--refit-seed", "20261220"]
        for action in ("R", "test"):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                parser.parse_args([*common, action, "--output", str(self.root / "G2" / action)])
        out = self.root / "G2/donor"
        out.mkdir(parents=True)
        mark = out / "retained"
        mark.write_text("intact")
        for target in (out, self.root / "G3/donor", p.G1):
            args = parser.parse_args([*common, "donor", "--output", str(target)])
            with patch.object(run.donor, "configure_device") as device:
                with self.assertRaisesRegex(ValueError, "exists|another group"):
                    run.execute(args)
                device.assert_not_called()
        self.assertEqual(mark.read_text(), "intact")
        (self.root / "G3").symlink_to(out.parent, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            p.fresh(self.root / "G3/donor", self.root / "G3/donor")

    def test_03_independent_seeded_donor_and_backbone_initializations(self):
        self.root.mkdir()
        copies = {}
        for group in (G2, G3):
            for i in range(2):
                torch.manual_seed(group.donor_seed)
                state = run.donor.make_model(group.donor_config, self.roads, CPU).state_dict()
                path = self.root / f"{group.group_id}-{i}.pt"
                run.refit.start_shuffle(group.refit_config)
                run.refit.save_initialization(path, group.refit_config, self.roads, self.matrices)
                backbone = run.audit.load_checkpoint(path)
                if i == 0:
                    copies[group.group_id] = state, backbone
                else:
                    self.assertTrue(run.audit.same(copies[group.group_id], (state, backbone)))
        for role, key in ((0, "nodevec1"), (1, "start_conv.weight")):
            self.assertFalse(torch.equal(copies["G2"][role][key], copies["G3"][role][key]))
        origins = np.arange(23963)
        g2, g3 = (run.batch_replay(origins, group.refit_config)[0] for group in (G2, G3))
        self.assertEqual(len(set(g2)), 100)
        self.assertTrue(all(a != b for a, b in zip(g2, g3)))

    def test_04_paired_training_gradients_orders_rng_and_recovery(self):
        self.root.mkdir()
        for group in (G2, G3):
            config = group.refit_config | {"batch_size": 2, "epochs": 1}
            initial_path = self.root / f"{group.group_id}-initial.pt"
            run.refit.start_shuffle(config)
            run.refit.save_initialization(initial_path, config, self.roads, self.matrices)
            initial = run.audit.load_checkpoint(initial_path)
            states, signatures, groups = [], [], []
            origins = np.arange(3, dtype=np.int64)
            expected_hashes, expected_order, shuffle_state = run.batch_replay(origins, config)
            for arm in p.ARMS:
                first, second = self.matrices[arm], self.matrices[arm + "2"]
                model, optimizer = run.refit.make_arm(config, self.roads, first, second, initial, CPU)
                self.assertTrue(all(torch.equal(model.state_dict()[name], item) for name, item in initial.items()))
                signatures.append(run.refit.trainable_signature(model))
                groups.append(optimizer.state_dict()["param_groups"])
                shuffle = run.refit.start_shuffle(config)
                windows, commits = TrainingWindows(), []
                latest = self.root / f"{group.group_id}-{arm}.pt"
                log = latest.with_suffix(".jsonl")
                with log.open("x") as stream:
                    final_order, metrics = run.refit.train_and_commit(model, optimizer, shuffle,
                        run.refit.initial_order(origins, 2), windows, config, CPU, 1,
                        run.donor.Events(stream, "synthetic"), latest, f"{group.group_id}-{arm}", commits)
                self.assertEqual(len(windows.batches), 2)
                np.testing.assert_array_equal(np.concatenate(windows.batches), expected_order)
                self.assertEqual(run.donor.index_hash(final_order), expected_hashes[0])
                self.assertTrue(np.isfinite(metrics["masked_mae_mph"]))
                eligible = [v for v in model.parameters() if v.requires_grad]
                self.assertTrue(all(v.grad is not None and bool(torch.isfinite(v.grad).all()) for v in eligible))
                self.assertGreater(model.start_conv.weight.grad.abs().sum().item(), 0.)
                self.assertFalse(torch.equal(model.start_conv.weight, initial["start_conv.weight"]))
                self.assertTrue(all(optimizer.state[v]["step"].item() == 2 for v in eligible))
                run.refit.verify_graphs(model, self.roads, first, second)
                saved = run.audit.load_checkpoint(latest)
                self.assertTrue(run.audit.same(saved["rng"]["shuffle_numpy"], shuffle_state))
                states.append(saved["rng"])
                restored, new_optimizer = run.refit.make_arm(config, self.roads, first, second, initial, CPU)
                new_shuffle = run.refit.start_shuffle(config)
                with self.assertRaisesRegex(ValueError, "does not belong"):
                    run.donor.restore_checkpoint(latest, restored, new_optimizer, new_shuffle, CPU, "wrong", run.refit.MODE)
                epoch, order, ledger = run.donor.restore_checkpoint(latest, restored, new_optimizer, new_shuffle, CPU,
                                                                   f"{group.group_id}-{arm}", run.refit.MODE)
                self.assertEqual((epoch, ledger), (1, commits))
                np.testing.assert_array_equal(order, expected_order)
                evidence = run.donor.pack_checkpoint(restored, new_optimizer, new_shuffle, order, epoch, CPU,
                                                     f"{group.group_id}-{arm}", run.refit.MODE, ledger)
                self.assertTrue(run.audit.same(evidence, saved))
                run.refit.verify_graphs(restored, self.roads, first, second)
            self.assertEqual(signatures[0], signatures[1])
            self.assertEqual(len(signatures[0]), 82)
            self.assertEqual(groups[0], groups[1])
            self.assertTrue(run.audit.same(*states))

    def test_05_graph_matching_fp32_squares_direction_and_native_parity(self):
        donor_model, matrices, diagnostics = self.graph_fixture
        a, a2, m, m2 = (self.matrices[key] for key in run.GRAPH_NAMES)
        self.assertEqual(diagnostics["M_fp32"]["diagonal_error"], 0.)
        self.assertLessEqual(diagnostics["M_fp32"]["row_error"], 1e-6)
        self.assertLessEqual(diagnostics["M_fp32"]["column_error"], 1e-6)
        for matrix, square in ((a, a2), (m, m2)):
            self.assertEqual(matrix.dtype, np.float32)
            self.assertGreater(matrix.min(), 0.)
            np.testing.assert_allclose(square, matrix.astype(np.float64) @ matrix.astype(np.float64), atol=1e-6, rtol=0.)
        entropy, _ = run.balance(np.ones_like(a, dtype=np.float64), a.astype(np.float64))
        with self.assertRaisesRegex(ValueError, "second-order support"):
            run.graph_diagnostics(matrices | {"M2": a2}, self.roads, entropy)
        with self.assertRaisesRegex(ValueError, "not match|differs"):
            run.graph_diagnostics(matrices | {"M": np.roll(m, 1, axis=1)}, self.roads, entropy)
        adapters = run.FrozenSupportAdapter(donor_model, torch.from_numpy(a), torch.from_numpy(a2))
        config = G2.refit_config
        template = run.refit.FixedSupportGraphWaveNet(config, self.roads, a, a2)
        native = donor_model.state_dict()
        shared = {key: native[key] for key in template.state_dict() if key not in run.refit.GRAPH_STATE}
        fixed, _ = run.refit.make_arm(config, self.roads, a, a2, shared, CPU)
        same, _ = run.refit.make_arm(config, self.roads, a, a2, shared, CPU)
        fixed.eval(), same.eval()
        inputs = torch.randn(3, 2, 207, 13, generator=torch.Generator().manual_seed(9))
        with torch.inference_mode():
            for size in (1, 3):
                x = inputs[:size]
                prediction = fixed(x)
                self.assertEqual(prediction.shape, (size, 12, 207, 1))
                torch.testing.assert_close(prediction, donor_model(x), atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(prediction, adapters(x), atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(prediction, same(x), atol=0., rtol=0.)
            impulse = torch.zeros(1, 1, 207, 1)
            impulse[0, 0, 2, 0] = 1.
            diff = fixed.gconv[0].nconv
            for matrix, square in ((a, a2), (m, m2)):
                for support in (matrix, square):
                    torch.testing.assert_close(diff(impulse, torch.from_numpy(support))[0, 0, :, 0],
                                               torch.from_numpy(support[2]), rtol=0., atol=0.)

    def test_06_graph_provenance_checkpoint_and_strict_support_rejection(self):
        group, config = G2, G2.refit_config
        stage = self.root / "G2"
        panel = stage / "graph/supports.npz"
        panel.parent.mkdir(parents=True)
        checkpoint = stage / "donor" / run.DONOR_WEIGHT
        checkpoint.parent.mkdir()
        manifest = checkpoint.with_name("donor_manifest.json")
        p.write(manifest, {"synthetic": True})
        p.write(checkpoint, {"synthetic": True})
        record = {"run_signature": "fixture"}
        np.savez_compressed(panel, **self.matrices)
        digest = p.sha(panel)
        args = SimpleNamespace(graph_path=panel, graph_sha256=digest, donor_sha256=p.sha(checkpoint))
        record_path = panel.with_name("graph_receipt.json")
        provenance = {"status": "PASS", "group": group.receipt(), "runner_sha256": run.runner_sha(),
                      "panel_sha256": digest, "donor_sha256": args.donor_sha256, "donor_manifest_sha256": p.sha(manifest),
                      "donor_run_signature": record["run_signature"],
                      "second_order_acceptance": run.SECOND_ORDER_ACCEPTANCE, "square_device_type": CPU.type,
                      "physical_graph_sha256": run.reference()["phys_support_sha256"],
                      "matrix_sha256": {k: run.refit.matrix_hash(v) for k, v in self.matrices.items()}}
        p.write(record_path, provenance)
        loaded, _ = run.load_graph(args, group, stage, self.roads, checkpoint, record, CPU)
        self.assertTrue(all(np.array_equal(self.matrices[k], loaded[k]) for k in loaded))
        with self.assertRaisesRegex(ValueError, "does not match donor or group"):
            run.load_graph(args, G3, stage, self.roads, checkpoint, record, CPU)
        with self.assertRaisesRegex(ValueError, "does not match donor or group"):
            run.load_graph(SimpleNamespace(**(vars(args) | {"donor_sha256": "0" * 64})), group, stage, self.roads, checkpoint, record, CPU)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            run.load_graph(SimpleNamespace(**(vars(args) | {"graph_sha256": "0" * 64})), group, stage, self.roads, checkpoint, record, CPU)
        directory = stage / "refit/A"
        directory.mkdir(parents=True)
        weight = directory / run.REFIT_WEIGHT
        a, a2 = loaded["A"], loaded["A2"]
        model = run.refit.FixedSupportGraphWaveNet(config, self.roads, a, a2)
        state = model.state_dict()
        run.donor.save_checkpoint(weight, state)
        shapes = run.refit.trainable_signature(model)
        def strict(path=weight, sha=None):
            return run.load_fixed_checkpoint(path, weight, sha or p.sha(weight), config, self.roads, loaded, "A", shapes, CPU)
        accepted = strict()
        self.assertFalse(accepted.training)
        self.assertFalse(any(value.requires_grad for value in accepted.parameters()))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            strict(sha="0" * 64)
        with self.assertRaisesRegex(ValueError, "another group or stage"):
            strict(directory / "latest.resume.pt")
        run.donor.save_checkpoint(weight, state | {"adaptive_second": torch.from_numpy(loaded["M2"])})
        with self.assertRaisesRegex(ValueError, "fixed graph changed"):
            strict()

    def test_13_a2_row_drift_warns_and_is_persisted_for_exact_square(self):
        group_root = self.root / "G2"
        checkpoint = group_root / "donor" / run.DONOR_WEIGHT
        checkpoint.parent.mkdir(parents=True)
        p.write(checkpoint.with_name("donor_manifest.json"), {"synthetic": True})
        model, matrices, _ = self.graph_fixture
        run.donor.save_checkpoint(checkpoint, model.state_dict())
        audit_output = group_root / "graph"
        with patch.object(run, "load_donor", return_value=(checkpoint, {}, {"run_signature": "synthetic"})), \
                patch.object(run, "physical_roads", return_value=self.roads), self.assertLogs(run.LOGGER, level="WARNING") as logged:
            run.build_graph(None, G2, group_root, audit_output, CPU)
        self.assertIn("A2 row-sum deviation", logged.output[0])
        self.assertIn("signed FP32 rounding error", logged.output[0])
        receipt = p.read(audit_output / "graph_receipt.json")
        self.assertEqual((receipt["status"], receipt["second_order_acceptance"], receipt["square_device_type"]),
                         ("PASS", run.SECOND_ORDER_ACCEPTANCE, "cpu"))
        result = receipt["diagnostics"]["A2"]
        self.assertEqual(result["row_sum_status"], "WARNING")
        self.assertTrue(result["direct_fp32_square_exact"])
        self.assertGreater(result["row_sum_max_abs_error"], 1e-6)
        self.assertLessEqual(result["square_max_abs_error"], 1e-6)
        self.assertEqual(receipt["diagnostics"]["M2"]["row_sum_status"], "PASS")
        with np.load(audit_output / "supports.npz", allow_pickle=False) as graph:
            for key, value in matrices.items():
                np.testing.assert_array_equal(graph[key], value)
            a, square = graph["A"].astype(np.float64), graph["A2"].astype(np.float64)
        row = result["row_index_zero_based"]
        self.assertEqual(row, int(np.argmax(np.abs(square.sum(1) - 1.))))
        self.assertAlmostEqual(result["first_order_row_sum"], a[row].sum(), places=15)
        self.assertAlmostEqual(result["fp64_reference_square_row_sum"], (a @ a)[row].sum(), places=15)
        self.assertAlmostEqual(result["fp32_rounding_signed_row_error"], (square - a @ a)[row].sum(), places=15)

    def test_14_m2_row_drift_is_a_hard_failure_with_an_exact_square(self):
        first = torch.tensor([[.75, .2500004], [.2500007, .75]], dtype=torch.float32)
        square = (first @ first).numpy()
        ref = first.numpy().astype(np.float64)
        self.assertLessEqual(np.abs(ref.sum(1) - 1.).max(), 1e-6)
        self.assertLessEqual(np.abs(square.astype(np.float64) - ref @ ref).max(), 1e-6)
        self.assertGreater(np.abs(square.astype(np.float64).sum(1) - 1.).max(), 1e-6)
        with self.assertRaisesRegex(ValueError, r"M2 second-order support row \d deviation .* exceeds 1e-06"):
            run.second_order_diagnostics("M", first.numpy(), square, CPU)

    def test_15_a2_wrong_square_source_fails_even_if_reference_error_is_small(self):
        values = self.matrices
        a64 = values["A"].astype(np.float64)
        substitute = values["A2"].copy()
        substitute[0, 0] = np.nextafter(substitute[0, 0], np.float32(np.inf))
        self.assertLessEqual(np.abs(substitute.astype(np.float64) - a64 @ a64).max(), 1e-6)
        entropy, _ = run.balance(np.ones_like(a64), a64)
        with self.assertNoLogs(run.LOGGER, level="WARNING"), self.assertRaisesRegex(ValueError, "A2.*direct PyTorch FP32 square"):
            run.graph_diagnostics(values | {"A2": substitute}, self.roads, entropy, CPU)

    def test_16_a2_fp64_reference_error_above_limit_fails(self):
        values = self.matrices
        a64 = values["A"].astype(np.float64)
        substitute = values["A2"].copy()
        substitute[0, 0] += np.float32(2e-6)
        self.assertGreater(np.abs(substitute.astype(np.float64) - a64 @ a64).max(), 1e-6)
        entropy, _ = run.balance(np.ones_like(a64), a64)
        with self.assertNoLogs(run.LOGGER, level="WARNING"), self.assertRaisesRegex(ValueError, "A2.*FP64 reference error"):
            run.graph_diagnostics(values | {"A2": substitute}, self.roads, entropy, CPU)

    def test_17_nonfinite_graph_entries_fail(self):
        values = self.matrices
        a64 = values["A"].astype(np.float64)
        entropy, _ = run.balance(np.ones_like(a64), a64)
        for key, number in (("A", np.nan), ("A2", np.inf), ("M", np.inf), ("M2", np.nan)):
            corrupt = values[key].copy()
            corrupt[0, 0] = number
            with self.subTest(key=key), self.assertNoLogs(run.LOGGER, level="WARNING"), self.assertRaisesRegex(ValueError, "nonfinite"):
                run.graph_diagnostics(values | {key: corrupt}, self.roads, entropy, CPU)

    def test_07_target_disjoint_and_validation_boundary(self):
        train_receipt = run.reference()
        locked = train_receipt["split_lock"]["splits"]
        self.assertEqual(locked["train"]["last_target_index"], 23985)
        self.assertEqual(locked["val"]["last_target_index"], 27410)
        self.assertEqual(locked["test_boundary"]["first_target_index"], 27411)
        self.assertLess(locked["train"]["last_target_index"], locked["val"]["first_target_index"])
        origin = np.arange(locked["val"]["origin_start_inclusive"], locked["val"]["origin_stop_exclusive"])
        receipt = train_receipt | {"allowed_speed_splits": ["train", "val"], "last_raw_speed_row_loaded": 27410}
        spans = {"val": SimpleNamespace(indices=lambda: origin)}
        window = object()
        config = G2.refit_config
        with patch.object(run.donor, "load_locked_inputs", return_value=(window, spans, None, receipt)) as load:
            xs, ids, timeline, _ = run.validate.validation_inputs(config, train_receipt)
            load.assert_called_once_with(config, "smoke")
            self.assertIs(xs, window)
            np.testing.assert_array_equal(ids, origin)
            self.assertEqual(len(timeline), 3414)
        for change in ({"last_raw_speed_row_loaded": 27411}, {"allowed_speed_splits": ["train", "val", "test"]},
                       {"test_speed_and_archives_accessed": True}):
            with patch.object(run.donor, "load_locked_inputs", return_value=(window, spans, None, receipt | change)):
                with self.assertRaisesRegex(ValueError, "validation prefix"):
                    run.validate.validation_inputs(config, train_receipt)

    def test_07b_locked_speed_loader_requests_only_allowed_rows_from_synthetic_hdf(self):
        lock = run.reference()["split_lock"]
        donor = run.donor
        axis = np.arange(34272, dtype=np.int64) * donor.STEP_NS
        sensor_ids = ["a", "b", "c"]
        speeds = (np.arange(len(axis) * 3, dtype=np.float64).reshape(-1, 3) % 71) + 1.
        ranges = donor.get_split_ranges(len(axis))[1]
        lock["sensor_order_sha256"] = hashlib.sha256("\n".join(sensor_ids).encode()).hexdigest()
        lock["raw_time_axis_sha256"] = donor.index_hash(axis)
        lock["scaler_train_inputs_only"] = donor.fit_train_scaler(speeds, ranges["train"])
        for name, span in ranges.items():
            lock["splits"][name]["origin_unix_nanoseconds_sha256"] = donor.index_hash(axis[span.indices()])
            lock["splits"][name]["target_unix_nanoseconds_sha256"] = donor.index_hash(np.unique(axis[span.targets()]))
        self.root.mkdir()
        lock_path = self.root / "synthetic_lock.json"
        p.write(lock_path, lock)
        road_path = self.root / "synthetic_roads.pkl"
        road_path.touch()
        config = G2.donor_config
        config["model"]["num_nodes"] = 3
        config["split_lock_sha256"] = p.sha(lock_path)
        for scope, prefix in config["raw_speed_prefix_float64_le"].items():
            prefix["sha256"] = hashlib.sha256(speeds[:prefix["stop_exclusive"]].astype("<f8").tobytes()).hexdigest()
        class SpeedRows:
            requests = []

            def __getitem__(self, selection):
                self.requests.append(selection)
                self_test.assertLessEqual(selection[0].stop, 27411)
                return speeds[selection]

        self_test = self
        rows = SpeedRows()
        fake = {"df/axis1": axis, "df/axis0": np.array(sensor_ids, dtype="S1"), "df/block0_values": rows}
        with patch.object(donor, "LOCK_PATH", lock_path), patch.object(donor, "ROAD_PATH", road_path), \
                patch.object(donor, "sha256_file", side_effect=lambda path: lock["road_graph_sha256"] if path == road_path else p.sha(path)), \
                patch.object(donor, "load_adj", return_value=(sensor_ids, {}, [np.eye(3)] * 2)), \
                patch.object(donor.h5py, "File") as archive:
            archive.return_value.__enter__.return_value = fake
            train_windows, _, _, train = donor.load_locked_inputs(config, "formal")
            val_windows, _, _, val = donor.load_locked_inputs(config, "smoke")
            self.assertEqual(rows.requests, [(slice(None, 23986), slice(None)), (slice(None, 27411), slice(None))])
            self.assertEqual(train["scaler_fit_from_training_inputs"], val["scaler_fit_from_training_inputs"])
            self.assertEqual(train_windows.batch(ranges["train"].indices()[-1:], CPU)[1].shape, (1, 12, 3, 1))
            self.assertEqual(val_windows.batch(ranges["val"].indices()[-1:], CPU)[1].shape, (1, 12, 3, 1))
            with self.assertRaisesRegex(ValueError, "batch exceeds"):
                val_windows.batch(ranges["val"].indices()[-1:] + 1, CPU)
            config["raw_speed_prefix_float64_le"]["smoke"]["stop_exclusive"] += 1
            with self.assertRaisesRegex(ValueError, "speed slice exceeds"):
                donor.load_locked_inputs(config, "smoke")
            self.assertEqual(len(rows.requests), 2)

    def test_08_synthetic_validation_archive_no_padding_and_masked_origins(self):
        output = self.root / "G2/validation"
        output.parent.mkdir(parents=True)
        (output.parent / "refit").mkdir()
        p.write(output.parent / "refit/acceptance.json", {"synthetic": True})
        origins, models = np.arange(600), {arm: SyntheticModel(shift).eval() for arm, shift in (("A", 0.), ("M", -.25))}
        dates = np.datetime64("2000-01-01T00:00", "ns") + origins * s.STEP
        windows = SyntheticWindows()
        acceptance = {"pair_manifest_sha256": "synthetic", "arms": {arm: {"checkpoint_sha256": "synthetic"} for arm in p.ARMS}}
        sensors = tuple(str(i) for i in range(207))
        lock = {"sensor_order_sha256": hashlib.sha256("\n".join(sensors).encode()).hexdigest(), "splits": {"val": {
            "windows": len(origins), "origin_ids_sha256": s.integer_hash(origins),
            "origin_unix_nanoseconds_sha256": s.integer_hash(dates.astype(np.int64))}}}
        receipt = {"allowed_speed_splits": ["train", "val"], "last_raw_speed_row_loaded": 27410,
                   "test_speed_and_archives_accessed": False, "sensor_ids": list(sensors), "split_lock": lock}
        with patch.object(run, "load_donor", return_value=(None, None, None)), patch.object(run, "physical_roads", return_value=self.roads), \
                patch.object(run, "load_graph", return_value=(self.matrices, {})), \
                patch.object(run, "load_refit_pair", return_value=(models, acceptance)), \
                patch.object(run.validate, "validation_inputs", return_value=(windows, origins, dates, receipt)):
            run.run_validation(None, G2, output.parent, output, CPU)
        report = p.read(output / "validation_report.json")
        self.assertEqual(report["effect_mph"], .25)
        self.assertEqual(report["all_masked_60m_origins_retained"], 3)
        self.assertEqual(report["bootstrap"]["quantiles"], [.0125, .9875])
        self.assertEqual(models["A"].inputs, models["M"].inputs)
        self.assertEqual(len(windows.batches[-1]), 24)
        np.testing.assert_array_equal(np.concatenate(windows.batches), origins)
        report_sha = p.sha(output / "validation_report.json")
        with patch.object(s, "read", side_effect=lambda path: lock if path.name == "SPLIT_LOCK.json" else p.read(path)):
            evidence = s.load_archive(output, G2, report_sha)
            np.testing.assert_array_equal(evidence.errors[:, 1] - evidence.errors[:, 0], .25 * evidence.counts)
            self.assertEqual(np.count_nonzero(evidence.counts == 0), 3)
            with self.assertRaisesRegex(ValueError, "group/arms differ"):
                s.load_archive(output, G3, report_sha)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                s.load_archive(output, G2, "0" * 64)


def example_records(effects=(.125, -.0625, .03125)):
    origins = np.arange(601, dtype=np.int64)
    dates = np.datetime64("2000-01-01T00:00", "ns") + origins * s.STEP
    labels = np.full((len(origins), 12, 2), 40., dtype=np.float32)
    labels[::3, 11, 0] = np.nan
    labels[::11, 11, :] = 0.
    labels[::13, 11, 1] = np.inf
    mask = np.isfinite(labels) & (labels != 0)
    counts = mask[:, 11].sum(1)
    return [s.Evidence(p.Group(group, *seeds), origins, dates, ("u", "v"), labels, mask, counts,
                       np.column_stack((counts, counts * (1. + effect))))
            for (group, seeds), effect in zip(p.SEEDS.items(), effects)]


class Statistics(unittest.TestCase):
    def test_09_archive_alignment_rejects_label_axis_sensor_mask_count_mismatch(self):
        groups = example_records()
        base = groups[1]
        bad_labels, bad_mask, bad_count = base.labels.copy(), base.mask.copy(), base.counts.copy()
        bad_labels[0, 0, 0] += 1
        bad_mask[0, 0, 0] = False
        bad_count[0] += 1
        self.assertIs(s.aligned(groups), groups[0])
        changes = (({"labels": bad_labels}, "labels"), ({"mask": bad_mask}, "mask"),
                   ({"counts": bad_count}, "counts"), ({"sensors": ("v", "u")}, "sensor"),
                   ({"origins": base.origins[::-1]}, "timestamp"), ({"dates": base.dates + s.STEP}, "timestamp"))
        for change, reason in changes:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                s.aligned([groups[0], replace(base, **change), groups[2]])
        with self.assertRaisesRegex(ValueError, "every group"):
            s.aligned(groups[:2])

    def test_10_known_effect_intervals_and_strict_margin_sides(self):
        report, replay = s.analyze(example_records())
        self.assertEqual(report["mean_effect_mph"], .03125)
        self.assertTrue(report["conditional_equivalence"])
        self.assertFalse(report["groups"]["G1"]["practical_equivalence"])
        self.assertFalse(report["groups"]["G2"]["practical_equivalence"])
        self.assertTrue(report["groups"]["G3"]["practical_equivalence"])
        self.assertFalse(report["joint_within_margin_at_all_lengths"])
        self.assertGreater(report["all_masked_origins_retained"], 0)
        self.assertEqual(len(report["leave_one_date_out"]), 3)
        self.assertTrue(all(day["mean_effect_mph"] == .03125 for day in report["leave_one_date_out"].values()))
        exact_group_draws = np.random.Generator(np.random.PCG64(2026121713)).integers(0, 3, size=(10000, 3), dtype=np.int64)
        expected = np.array([.125, -.0625, .03125])[exact_group_draws].mean(1)
        np.testing.assert_array_equal(replay["group_indices"], exact_group_draws)
        for length in (288, 144, 576):
            self.assertEqual(report["fixed_group_intervals"][str(length)]["interval_mph"], [.03125, .03125])
            np.testing.assert_array_equal(replay[f"joint_{length}"], expected)
            np.testing.assert_array_equal(report["seed_time_sensitivity"][str(length)]["interval_mph"], np.quantile(expected, (.0125, .9875)))
        for edge in (-.05, .05):
            self.assertFalse(s.interval(np.full(10000, edge))["strictly_within_margin"])
        self.assertTrue(s.interval(np.zeros(10000))["includes_zero"])
        self.assertTrue(s.interval(np.full(10000, .06))["entirely_above_plus_margin"])
        self.assertTrue(s.interval(np.full(10000, -.06))["entirely_below_minus_margin"])

    def test_11_shared_time_and_joint_replicates_reproduce_direct_draws(self):
        groups = example_records()
        counts = groups[0].counts
        for index, group in enumerate(groups, 1):
            extra = counts * np.where(group.origins % (index + 1) == 0, index / 32., 0.)
            group.errors[:, 1] += extra
        one, draws = s.analyze(groups)
        two, replay = s.analyze(groups)
        self.assertEqual(one, two)
        for name, values in draws.items():
            np.testing.assert_array_equal(values, replay[name])
        per_origin = np.array([g.errors[:, 1] - g.errors[:, 0] for g in groups])
        for length in s.BLOCKS:
            n = len(counts)
            parts = (n + length - 1) // length
            starts = np.random.default_rng(2026121712).integers(0, n - length + 1, size=(10000, parts), dtype=np.int64)
            np.testing.assert_array_equal(starts, draws[f"starts_{length}"])
            rows = (starts[:11, :, None] + np.arange(length)).reshape(11, -1)[:, :n]
            direct = (per_origin[:, rows].sum(2) / counts[rows].sum(1)).T
            np.testing.assert_array_equal(direct.mean(1), draws[f"fixed_{length}"][:11])
            np.testing.assert_array_equal(np.take_along_axis(direct, draws["group_indices"][:11], axis=1).mean(1),
                                          draws[f"joint_{length}"][:11])
        day = groups[0].dates.astype("datetime64[D]") != np.datetime64("2000-01-02")
        exact = (per_origin[:, day].sum(1) / counts[day].sum()).mean()
        self.assertEqual(one["leave_one_date_out"]["2000-01-02"]["mean_effect_mph"], exact)

    def test_12_bootstrap_fails_on_zero_resampling_denominator(self):
        groups = example_records()
        groups[0].labels[0, 11] = 40.
        groups[0].mask[0, 11] = True
        for group in groups:
            group.labels[1:, 11] = 0.
            group.mask[1:, 11] = False
            group.counts[0] = 2
            group.counts[1:] = 0
            group.errors[1:] = 0.
        with self.assertRaisesRegex(ValueError, "zero denominator"):
            s.analyze(groups)


if __name__ == "__main__":
    unittest.main(verbosity=2)
