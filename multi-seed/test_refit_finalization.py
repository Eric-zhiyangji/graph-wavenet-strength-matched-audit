"""Exercise the real pair finalization with temporary synthetic training artifacts."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import protocol as p
import run_groups as run

CPU = torch.device("cpu")
G2 = p.Group("G2", 20261219, 20261220)
OLD_RUNNER_SHA = "04bb86897ca7cb3e2a59de104ae172d2db95d27f2ca027e75457e1c8cc1b984c"
AUDIT_BINDING = b"audit.refit = refit  # The standalone auditor binds this backend only in its CLI.\n"


def reject_real_speed(event, args):
    if event == "open" and isinstance(args[0], (bytes, str, os.PathLike)):
        if Path(os.fsdecode(args[0])).name.lower() in {"metr-la.h5", "train.npz", "val.npz", "test.npz"}:
            raise AssertionError("finalization tests must never open real speed files")


@contextmanager
def restore_fixture_file(path):
    original = path.read_bytes()
    try:
        yield
    finally:
        path.write_bytes(original)


class SyntheticPair:
    def __init__(self, root):
        self.root = root
        self.output = root / "refit"
        eye = np.eye(207, dtype=np.float32)
        self.roads = (np.roll(eye, 1, axis=1), np.roll(eye, -1, axis=1))
        a = .2 / 207 * np.ones_like(eye) + .8 * self.roads[0]
        m = .5 / 207 * np.ones_like(eye) + .5 * self.roads[1]
        self.matrices = {"A": a, "A2": a @ a, "M": m, "M2": m @ m}
        self.split = {"fixture": "synthetic", "phys_support_sha256": [run.refit.matrix_hash(road) for road in self.roads]}
        current = run.runner_sha()
        self.provenance = {"fixture": "synthetic", "group": G2.receipt(),
                           "producer_consumer": {"producer_runner_sha256": current,
                                                 "consumer_runner_sha256": current, "bridge": None}}
        self.origins = np.arange(11, 23974, dtype=np.int64)
        self.arm_calls = []

    def write_arm(self, directory, arm, spec, initial, config, roads, matrices, windows, origins, device, resume):
        """Stand in for training only, without invoking forward, backward or optimizer.step."""
        self.arm_calls.append((arm, id(initial)))
        assert config == G2.refit_config and device == CPU and not resume and windows is None
        directory.mkdir()
        model, optimizer = run.refit.make_arm(config, roads, matrices[arm], matrices[arm + "2"], initial, device)
        with torch.no_grad():
            model.start_conv.weight.add_(.001 if arm == "A" else .002)
        # Populate serializable terminal moments for the audit's unchanged 37,500-step checks.
        for param in optimizer.param_groups[0]["params"]:
            optimizer.state[param] = {"step": torch.tensor(37500.), "exp_avg": torch.zeros_like(param),
                                      "exp_avg_sq": torch.zeros_like(param)}
        shuffle = run.refit.start_shuffle(config)
        order = np.pad(origins, (0, (-len(origins)) % 64), mode="edge")
        commits, orders = [], []
        attempt = f"synthetic-{arm}"
        time = datetime(2000, 1, 1, tzinfo=timezone.utc)
        interval = timedelta(seconds=.125)
        loss = 2. if arm == "A" else 3.
        with (directory / "events.jsonl").open("x") as stream:
            def event(name, **values):
                nonlocal time
                stream.write(json.dumps({"event": name, "timestamp": time.isoformat(), "attempt": attempt, **values}) + "\n")
                time += interval

            event("refit_arm_start", arm=arm, last_committed_epoch=0)
            for epoch in range(1, 101):
                order = order[shuffle.permutation(len(order))]
                orders.append(run.donor.index_hash(order))
                for batch in range(1, 376):
                    event("train_batch", epoch=epoch, batch=batch, samples=64, lr=.001,
                          valid_targets=3, seconds=.125, mae_mph=loss, gradient_norm_before_clip=1.)
                event("formal_epoch_prepared", epoch=epoch, updates=375, order_sha256=orders[-1],
                      train_seconds=46.875, train_masked_mae_mph=loss)
                event("refit_epoch_complete", epoch=epoch, updates=375, wall_seconds=47.0)
                commits.append({"epoch": epoch, "attempt": attempt})
            event("refit_export_complete", epoch=100, file=run.REFIT_WEIGHT)
        signature = hashlib.sha256(run.donor.json_text({"run": spec, "arm": arm}).encode()).hexdigest()
        saved = directory / run.REFIT_WEIGHT
        run.donor.save_checkpoint(saved, model.state_dict())
        resume_state = run.donor.pack_checkpoint(model, optimizer, shuffle, order, 100, CPU, signature, run.refit.MODE, commits)
        run.donor.save_checkpoint(directory / "latest.resume.pt", resume_state)
        return {"checkpoint_sha256": p.sha(saved), "checkpoint": str(saved), "updates": 37500,
                "trainable_shapes": run.refit.trainable_signature(model), "epoch_orders": orders}

    def finalize(self, arm_writer=None):
        with ExitStack() as mocked:
            mocked.enter_context(patch.object(run, "load_donor", return_value=(self.root / "stub-donor.pt", {}, {})))
            mocked.enter_context(patch.object(run, "physical_roads", return_value=self.roads))
            mocked.enter_context(patch.object(run, "load_graph", return_value=(self.matrices, self.provenance)))
            mocked.enter_context(patch.object(run, "training_inputs", return_value=(None, self.origins, self.roads, self.split)))
            mocked.enter_context(patch.object(run.refit, "train_arm", side_effect=arm_writer or self.write_arm))
            run.build_refit(SimpleNamespace(), G2, self.root, self.output, CPU)

    def pair(self):
        return p.read(self.output / "pair_manifest.json")

    def spec(self):
        return p.read(self.output / "run_config.json")

    def initial(self):
        return run.audit.load_checkpoint(self.output / "initial_backbone.pt")

    def audit(self, pair=None, initial=None):
        return run.training_pair_audit(self.output, G2, self.spec(), self.split, self.matrices,
                                       self.initial() if initial is None else initial, self.origins,
                                       self.pair() if pair is None else pair)

    def load_pair(self, group=G2):
        arms = self.pair()["arms"]
        args = SimpleNamespace(a_checkpoint=Path(arms["A"]["checkpoint"]), a_sha256=arms["A"]["checkpoint_sha256"],
                               m_checkpoint=Path(arms["M"]["checkpoint"]), m_sha256=arms["M"]["checkpoint_sha256"])
        with patch.object(run, "reference", return_value=self.split):
            return run.load_refit_pair(args, group, self.root, self.matrices, self.roads, self.provenance, CPU)


class Finalization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.addaudithook(reject_real_speed)
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.fixture = SyntheticPair(Path(tmp.name))
        cls.fixture.finalize()

    def test_pre_fix_fails_and_current_module_audits_same_checkpoint(self):
        entry = Path(run.__file__)
        reverse_diff = entry.with_name("g2-producer-consumer-version-bridge.patch")
        source = subprocess.check_output(["patch", "--reverse", "--batch", "--fuzz=0", "--silent", "--output=-",
                                          str(entry), str(reverse_diff)])
        self.assertEqual(hashlib.sha256(source).hexdigest(), run.G2_BINDING_FIX_SHA)
        self.assertEqual(source.count(AUDIT_BINDING), 1)
        old_source = source.replace(AUDIT_BINDING, b"", 1)
        self.assertEqual(hashlib.sha256(old_source).hexdigest(), OLD_RUNNER_SHA)
        old_module = ModuleType("refit_runner_before_bugfix")
        old_module.__file__ = run.__file__
        audit_spec = importlib.util.spec_from_file_location("audit_completed_refit", run.audit.__file__)
        old_audit = importlib.util.module_from_spec(audit_spec)
        audit_spec.loader.exec_module(old_audit)
        with patch.dict(sys.modules, {"audit_completed_refit": old_audit}), patch.object(sys, "path", sys.path.copy()):
            exec(compile(old_source, old_module.__file__, "exec"), old_module.__dict__)

        case = self.fixture
        pair, spec = case.pair(), case.spec()
        arm_dir = case.output / "A"
        digests, order, shuffle = run.batch_replay(case.origins, spec["configuration"])
        _, _, events, _ = run.audit.audit_log(arm_dir / "events.jsonl", "A", digests)
        audit_args = (arm_dir, "A", pair, spec, case.split, case.matrices, case.initial(), order, shuffle, events)
        with self.assertRaisesRegex(NameError, "refit"):
            old_module.audit.audit_checkpoint(*audit_args)
        self.assertIs(run.audit.refit, run.refit)
        checked, rng = run.audit.audit_checkpoint(*audit_args)
        self.assertEqual(checked["checkpoint_sha256"], pair["arms"]["A"]["checkpoint_sha256"])
        self.assertEqual(rng["shuffle_numpy"], shuffle)

    def test_finalization_writes_verified_pair_and_reads_both_final_checkpoints(self):
        case = self.fixture
        pair = case.pair()
        models, acceptance = case.load_pair()
        self.assertEqual(tuple(models), ("A", "M"))
        self.assertEqual([arm for arm, _ in case.arm_calls], ["A", "M"])
        self.assertEqual(len({identity for _, identity in case.arm_calls}), 1)
        self.assertEqual((pair["group"], pair["epoch"], pair["selected_using_validation"]), (G2.receipt(), 100, False))
        self.assertEqual([pair["arms"][arm]["updates"] for arm in run.ARMS], [37500, 37500])
        self.assertEqual(acceptance["pair_manifest_sha256"], p.sha(case.output / "pair_manifest.json"))
        self.assertTrue(acceptance["initial_tensors_and_final_rng_verified"] and acceptance["shared_batch_order"])
        self.assertEqual(acceptance["status"], "PASS")
        self.assertEqual([acceptance["arms"][arm]["trainable_tensors"] for arm in run.ARMS], [82, 82])
        self.assertTrue(all(not model.training for model in models.values()))
        with self.assertRaisesRegex(ValueError, "accepted pair group differs"):
            case.load_pair(p.Group("G3", 20261221, 20261222))

    def test_bad_batch_order_initialization_and_group_fail(self):
        case = self.fixture
        pair = case.pair()
        order_mismatch = deepcopy(pair)
        order_mismatch["arms"]["M"]["epoch_orders"][0] = "0" * 64
        with self.assertRaisesRegex(ValueError, "batch order differs"):
            case.audit(pair=order_mismatch)
        with self.assertRaisesRegex(ValueError, "refit audit group differs"):
            case.audit(pair=pair | {"group": p.Group("G3", 20261221, 20261222).receipt()})
        initial = case.initial()
        initial["start_conv.weight"].add_(1.)
        with self.assertRaisesRegex(ValueError, "initial tensors do not match the seed"):
            case.audit(initial=initial)

    def test_rng_mismatch_and_nonfinal_checkpoint_fail(self):
        case = self.fixture
        path = case.output / "M/latest.resume.pt"
        with restore_fixture_file(path):
            state = run.audit.load_checkpoint(path)
            run.donor.save_checkpoint(path, state | {"rng": state["rng"] | {"torch": torch.Generator().manual_seed(7).get_state()}})
            with self.assertRaisesRegex(ValueError, "A/M RNG or valid-label counts diverged"):
                case.audit()
        with restore_fixture_file(path):
            state = run.audit.load_checkpoint(path)
            run.donor.save_checkpoint(path, state | {"epoch": 99})
            with self.assertRaisesRegex(ValueError, "unverified export: M"):
                case.audit()

    def test_missing_checkpoint_and_modified_sha_fail(self):
        case = self.fixture
        path = case.output / "A" / run.REFIT_WEIGHT
        with restore_fixture_file(path):
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                case.audit()
        mismatched = case.pair()
        mismatched["arms"]["A"]["checkpoint_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "unverified export: A"):
            case.audit(pair=mismatched)
        manifest = case.output / "pair_manifest.json"
        with restore_fixture_file(manifest):
            manifest.write_text(manifest.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                case.load_pair()

    def test_abnormal_arm_log_prevents_both_acceptance_outputs(self):
        with TemporaryDirectory() as tmp:
            case = SyntheticPair(Path(tmp))

            def write_failed(*args):
                evidence = case.write_arm(*args)
                directory, arm = args[:2]
                if arm == "M":
                    with (directory / "events.jsonl").open("a") as stream:
                        stream.write('{"event":"run_failed"}\n')
                return evidence

            with self.assertRaisesRegex(ValueError, "missing, extra, or reordered events: M"):
                case.finalize(arm_writer=write_failed)
            self.assertFalse((case.output / "pair_manifest.json").exists())
            self.assertFalse((case.output / "acceptance.json").exists())

    def test_previous_producer_version_is_still_rejected_by_provenance_locks(self):
        p.verify_locks()
        self.assertNotEqual(run.runner_sha(), OLD_RUNNER_SHA)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            donor = root / "donor"
            graph = root / "graph"
            donor.mkdir()
            graph.mkdir()
            checkpoint = donor / run.DONOR_WEIGHT
            p.write(checkpoint, {"fixture": "synthetic checkpoint marker"})
            args = SimpleNamespace(donor_checkpoint=checkpoint, donor_sha256=p.sha(checkpoint))
            run_config = {"group": G2.receipt(), "mode": "formal", "configuration": G2.donor_config,
                          "runner_sha256": OLD_RUNNER_SHA, "source_sha256": p.LOCKS, "run_signature": "synthetic"}
            p.write(donor / "run_config.json", run_config)
            p.write(donor / "split_receipt.json", self.fixture.split)
            (donor / "events.jsonl").touch()
            p.write(donor / "donor_manifest.json", {"status": "complete", "epoch": 100, "checkpoint": checkpoint.name,
                    "checkpoint_sha256": args.donor_sha256, "selection_uses_validation": False, "run_signature": "synthetic",
                    "run_config_sha256": p.sha(donor / "run_config.json"), "split_receipt_sha256": p.sha(donor / "split_receipt.json"),
                    "training_log_sha256": p.sha(donor / "events.jsonl")})
            with self.assertRaisesRegex(ValueError, "unregistered producer or group"):
                run.load_donor(args, G2, root)
            args.graph_path = graph / "supports.npz"
            np.savez_compressed(args.graph_path, **self.fixture.matrices)
            args.graph_sha256 = p.sha(args.graph_path)
            p.write(graph / "graph_receipt.json", {"status": "PASS", "group": G2.receipt(), "runner_sha256": OLD_RUNNER_SHA,
                    "second_order_acceptance": run.SECOND_ORDER_ACCEPTANCE, "square_device_type": CPU.type,
                    "panel_sha256": args.graph_sha256, "donor_sha256": args.donor_sha256,
                    "donor_manifest_sha256": p.sha(donor / "donor_manifest.json"), "donor_run_signature": "synthetic",
                    "physical_graph_sha256": self.fixture.split["phys_support_sha256"]})
            with patch.object(run, "reference", return_value=self.fixture.split):
                with self.assertRaisesRegex(ValueError, "unregistered producer or group"):
                    run.load_graph(args, G2, root, self.fixture.roads, checkpoint, run_config, CPU)


if __name__ == "__main__":
    unittest.main(verbosity=2)
