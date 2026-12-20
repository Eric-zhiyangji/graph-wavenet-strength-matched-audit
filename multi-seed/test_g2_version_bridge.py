"""Exercise the registered G2 provenance checks with isolated CPU fixture files."""
from contextlib import contextmanager
import hashlib
import json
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
from test_refit_finalization import CPU, G2, SyntheticPair, reject_real_speed, restore_fixture_file


class HistoricalPair(SyntheticPair):
    def prepare_history(self):
        donor, graph = self.root / "donor", self.root / "graph"
        donor.mkdir()
        graph.mkdir()
        self.checkpoint = donor / run.DONOR_WEIGHT
        torch.manual_seed(G2.donor_seed)
        model = run.donor.make_model(G2.donor_config, self.roads, CPU).eval()
        with torch.no_grad():
            model.nodevec1.mul_(.2)
        run.donor.save_checkpoint(self.checkpoint, model.state_dict())
        self.matrices, diagnostics = run.am_graphs(model, self.roads)
        assert diagnostics["A2"]["row_sum_status"] == diagnostics["M2"]["row_sum_status"] == "PASS"
        self.args = SimpleNamespace(donor_checkpoint=self.checkpoint, donor_sha256=p.sha(self.checkpoint),
                                    graph_path=graph / "supports.npz")
        np.savez_compressed(self.args.graph_path, **self.matrices)
        self.args.graph_sha256 = p.sha(self.args.graph_path)
        self.record = {"group": G2.receipt(), "mode": "formal", "configuration": G2.donor_config,
                       "runner_sha256": run.G2_PRODUCER_SHA, "source_sha256": p.LOCKS}
        self.signature = hashlib.sha256(json.dumps(self.record, sort_keys=True).encode()).hexdigest()
        self.record["run_signature"] = self.signature
        p.write(donor / "run_config.json", self.record)
        p.write(donor / "split_receipt.json", self.split)
        commits = []
        with (donor / "events.jsonl").open("x") as stream:
            for epoch in range(1, 101):
                commit = {"epoch": epoch, "attempt": "synthetic_donor"}
                for batch in range(1, 376):
                    stream.write(json.dumps(commit | {"event": "train_batch", "batch": batch}) + "\n")
                stream.write(json.dumps(commit | {"event": "formal_epoch_prepared", "updates": 375}) + "\n")
                commits.append(commit)
        manifest = {"status": "complete", "epoch": 100, "checkpoint": self.checkpoint.name,
                    "checkpoint_sha256": self.args.donor_sha256, "selection_uses_validation": False,
                    "run_signature": self.signature, "run_config_sha256": p.sha(donor / "run_config.json"),
                    "split_receipt_sha256": p.sha(donor / "split_receipt.json"),
                    "training_log_sha256": p.sha(donor / "events.jsonl"), "committed_epochs": commits}
        p.write(donor / "donor_manifest.json", manifest)
        stage = {"status": "complete", "group": G2.receipt(), "entry_sha256": run.G2_PRODUCER_SHA}
        p.write(donor / "stage_receipt.json", stage | {"stage": "donor"})
        graph_stage = stage | {"stage": "graph"}
        p.write(graph / "stage_receipt.json", graph_stage)
        graph_receipt = {"status": "PASS", "group": G2.receipt(), "runner_sha256": run.G2_PRODUCER_SHA,
                         "second_order_acceptance": run.SECOND_ORDER_ACCEPTANCE, "square_device_type": "cpu",
                         "panel_sha256": self.args.graph_sha256, "donor_sha256": self.args.donor_sha256,
                         "donor_manifest_sha256": p.sha(donor / "donor_manifest.json"), "donor_run_signature": self.signature,
                         "physical_graph_sha256": self.split["phys_support_sha256"], "diagnostics": diagnostics,
                         "matrix_sha256": {name: run.refit.matrix_hash(matrix) for name, matrix in self.matrices.items()}}
        p.write(graph / "graph_receipt.json", graph_receipt)
        self.historical_provenance = {"group": G2.receipt(), "runner_sha256": run.G2_PRODUCER_SHA,
                                      "donor_sha256": self.args.donor_sha256, "graph_sha256": self.args.graph_sha256,
                                      "graph_receipt_sha256": p.sha(graph / "graph_receipt.json")}
        audit = {"audit_status": "PASS", "group": G2.receipt(), "checkpoint": str(self.checkpoint), "output": str(graph),
                 "donor_run_signature": self.signature, "source_sha256": p.LOCKS,
                 "graph_receipt": graph_receipt, "stage_receipt": graph_stage,
                 "reloaded_archive_provenance": self.historical_provenance,
                 "donor_inputs": {f.name: p.sha(f) for f in donor.iterdir()},
                 "files": {f.name: {"sha256": p.sha(f), "bytes": f.stat().st_size} for f in graph.iterdir()}}
        p.write(graph / "graph_audit.json", audit)
        self.pins = {relative: p.sha(self.root / relative) for relative in run.G2_HISTORICAL_INPUTS}

    @contextmanager
    def use_fixture_pins(self, pins=None):
        # Test-only injected digests for the temporary files; the registration and all verifiers are real.
        with patch.object(run, "G2_HISTORICAL_INPUTS", self.pins if pins is None else pins), \
             patch.object(run, "G2_DONOR_SIGNATURE", self.signature), patch.object(run, "reference", return_value=self.split):
            yield

    def load_inputs(self):
        checkpoint, _, record = run.load_donor(self.args, G2, self.root, allow_g2_bridge=True)
        return run.load_graph(self.args, G2, self.root, self.roads, checkpoint, record, CPU, allow_g2_bridge=True)


class VersionBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.addaudithook(reject_real_speed)
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.fixture = HistoricalPair(Path(tmp.name))
        cls.fixture.prepare_history()

    def test_production_release_pins_and_exact_registered_fixture(self):
        case = self.fixture
        pins = run.G2_HISTORICAL_INPUTS
        self.assertEqual(len(pins), 10)
        self.assertEqual(pins["donor/donor_epoch_100.pth"], "f2d221120753b105da0d7a3addc3cd0f67877dad65d768b2aaf2560b38d7f115")
        self.assertEqual(pins["donor/donor_manifest.json"], "181e52e68e718985c38b1d4de1faf4912e0ff20760530eb23d68a436ae21b2e0")
        self.assertEqual(pins["graph/supports.npz"], "2935589863cd88241dff0af31e1d2dc908a3c5579efbd7c174b01926e9713c8f")
        self.assertEqual(pins["graph/graph_receipt.json"], "6ac7f9f52e4affe95dd3e0a648741846b366af00f0bbe94c7870a2999ba321ea")
        self.assertEqual(pins["graph/graph_audit.json"], "4b5a431306c73a79c9b5fc615db0e8ef5f2e3f4c603bb6995f2f44ff2e1f6509")
        release = p.read(Path(run.__file__).with_name(run.G2_BRIDGE_REGISTRATION))
        self.assertEqual(release["consumer_runner_sha256"], run.runner_sha())
        self.assertNotIn(run.runner_sha(), (run.G2_PRODUCER_SHA, run.G2_BINDING_FIX_SHA))
        with patch.object(run, "reference", return_value=case.split):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                run.load_donor(case.args, G2, case.root, allow_g2_bridge=True)
        with case.use_fixture_pins():
            matrices, provenance = case.load_inputs()
        self.assertEqual(tuple(matrices), run.GRAPH_NAMES)
        self.assertTrue(all(np.array_equal(value, case.matrices[name]) for name, value in matrices.items()))
        identity = provenance["producer_consumer"]
        self.assertEqual(identity["producer_runner_sha256"], run.G2_PRODUCER_SHA)
        self.assertEqual(identity["consumer_runner_sha256"], run.runner_sha())
        self.assertEqual(identity["bridge"]["historical_artifact_sha256"], case.pins)

    def test_scope_wrong_group_wrong_seed_and_unknown_versions_fail(self):
        current = run.runner_sha()
        for group in (p.Group("G1", 20261217, 20261218), p.Group("G3", 20261221, 20261222),
                      SimpleNamespace(group_id="G2", donor_seed=20261220, refit_seed=20261219)):
            with self.subTest(group=group), self.assertRaisesRegex(ValueError, "unregistered producer or group"):
                run.verify_g2_bridge_version(group, run.G2_PRODUCER_SHA, current, True)
        case = self.fixture
        with case.use_fixture_pins():
            with self.assertRaisesRegex(ValueError, "unregistered producer or group"):
                run.load_donor(case.args, G2, case.root)
            with self.assertRaisesRegex(ValueError, "unregistered producer or group"):
                run.verify_g2_bridge_version(G2, "0" * 64, current, True)
            with self.assertRaisesRegex(ValueError, "consumer does not match"):
                run.verify_g2_bridge_version(G2, run.G2_PRODUCER_SHA, run.G2_BINDING_FIX_SHA, True)
            with patch.object(run, "runner_sha", return_value="0" * 64):
                with self.assertRaisesRegex(ValueError, "consumer does not match"):
                    case.load_inputs()
            path = case.root / "donor/run_config.json"
            manifest = case.root / "donor/donor_manifest.json"
            with restore_fixture_file(path), restore_fixture_file(manifest):
                path.write_text(json.dumps(case.record | {"configuration": G2.donor_config | {"seed": 20261221}}))
                actual = p.read(manifest)
                manifest.write_text(json.dumps(actual | {"run_config_sha256": p.sha(path)}))
                with self.assertRaisesRegex(ValueError, "wrong donor group, seed, configuration or source"):
                    run.load_donor(case.args, G2, case.root, allow_g2_bridge=True)
            with self.assertRaisesRegex(ValueError, "donor and graph producers differ"):
                run.load_graph(case.args, G2, case.root, case.roads, case.checkpoint,
                               case.record | {"runner_sha256": current}, CPU, allow_g2_bridge=True)

    def test_wrong_inputs_and_tampering_fail(self):
        case = self.fixture
        with case.use_fixture_pins():
            bad_checkpoint = SimpleNamespace(**(vars(case.args) | {"donor_sha256": "0" * 64}))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                run.load_donor(bad_checkpoint, G2, case.root, allow_g2_bridge=True)
            bad_graph = SimpleNamespace(**(vars(case.args) | {"graph_sha256": "0" * 64}))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                run.load_graph(bad_graph, G2, case.root, case.roads, case.checkpoint, case.record, CPU,
                               allow_g2_bridge=True)
            manifest = case.root / "donor/donor_manifest.json"
            with restore_fixture_file(manifest):
                manifest.write_text(json.dumps(p.read(manifest) | {"epoch": 99}))
                with self.assertRaisesRegex(ValueError, "not selected at the fixed final epoch"):
                    case.load_inputs()
            for rel in case.pins:
                path = case.root / rel
                with self.subTest(rel=rel), restore_fixture_file(path):
                    with path.open("ab") as stream:
                        stream.write(b"\n")
                    with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                        case.load_inputs()
            audit = case.root / "graph/graph_audit.json"
            with restore_fixture_file(audit):
                audit.unlink()
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    case.load_inputs()

    def test_linkage_is_checked_in_addition_to_file_pins(self):
        case = self.fixture
        path = case.root / "graph/graph_audit.json"
        with restore_fixture_file(path):
            receipt = p.read(path)
            receipt["reloaded_archive_provenance"]["runner_sha256"] = run.runner_sha()
            path.write_text(json.dumps(receipt))
            # A bad but internally pinned test receipt must still fail the relationship check.
            with case.use_fixture_pins(case.pins | {"graph/graph_audit.json": p.sha(path)}):
                with self.assertRaisesRegex(ValueError, "registered G2 graph audit provenance differs"):
                    case.load_inputs()

    def test_same_version_provenance_still_works_without_a_bridge(self):
        case = self.fixture
        runner = run.runner_sha()
        config = case.root / "donor/run_config.json"
        manifest = case.root / "donor/donor_manifest.json"
        receipt = case.root / "graph/graph_receipt.json"
        with restore_fixture_file(config), restore_fixture_file(manifest), restore_fixture_file(receipt), \
                patch.object(run, "reference", return_value=case.split):
            config.write_text(json.dumps(case.record | {"runner_sha256": runner}))
            manifest.write_text(json.dumps(p.read(manifest) | {"run_config_sha256": p.sha(config)}))
            receipt.write_text(json.dumps(p.read(receipt) | {"runner_sha256": runner, "donor_manifest_sha256": p.sha(manifest)}))
            ckpt, _, record = run.load_donor(case.args, G2, case.root)
            _, source = run.load_graph(case.args, G2, case.root, case.roads, ckpt, record, CPU)
        self.assertEqual(source["producer_consumer"], {"producer_runner_sha256": runner,
                                                        "consumer_runner_sha256": runner, "bridge": None})

    def test_full_legacy_pair_finalizes_and_reads_back_both_identities(self):
        case = self.fixture
        with case.use_fixture_pins(), patch.object(run, "physical_roads", return_value=case.roads), \
                patch.object(run, "training_inputs", return_value=(None, case.origins, case.roads, case.split)), \
                patch.object(run.refit, "train_arm", side_effect=case.write_arm):
            run.build_refit(case.args, G2, case.root, case.output, CPU)
            matrices, provenance = case.load_inputs()
        pair = case.pair()
        a, m = (pair["arms"][arm] for arm in run.ARMS)
        args = SimpleNamespace(a_checkpoint=Path(a["checkpoint"]), a_sha256=a["checkpoint_sha256"],
                               m_checkpoint=Path(m["checkpoint"]), m_sha256=m["checkpoint_sha256"])
        with patch.object(run, "reference", return_value=case.split):
            models, acceptance = run.load_refit_pair(args, G2, case.root, matrices, case.roads, provenance, CPU)
            self.assertEqual(tuple(models), ("A", "M"))
            identity = provenance["producer_consumer"]
            self.assertEqual(case.spec()["sources"]["producer_consumer"], identity)
            self.assertEqual(pair["producer_consumer"], identity)
            self.assertEqual(acceptance["producer_consumer"], identity)
            self.assertEqual(acceptance["status"], "PASS")
            self.assertEqual([pair["arms"][arm]["updates"] for arm in run.ARMS], [37500, 37500])
            self.assertEqual(identity["producer_runner_sha256"], run.G2_PRODUCER_SHA)
            self.assertEqual(identity["consumer_runner_sha256"], run.runner_sha())
            self.assertEqual(identity["bridge"]["historical_artifact_sha256"], case.pins)
            path = case.output / "acceptance.json"
            with restore_fixture_file(path):
                foreign = acceptance | {"producer_consumer": identity | {"consumer_runner_sha256": "0" * 64}}
                path.write_text(json.dumps(foreign))
                with self.assertRaisesRegex(ValueError, "producer/consumer provenance differs"):
                    run.load_refit_pair(args, G2, case.root, matrices, case.roads, provenance, CPU)
        self.assertEqual({name: p.sha(case.root / name) for name in case.pins}, case.pins)


if __name__ == "__main__":
    unittest.main(verbosity=2)
