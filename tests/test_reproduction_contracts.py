"""Synthetic checks of the public plan and artifact gates. No datasets or ML imports."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from reproduction import cli, contracts
from reproduction.render_figure2 import check_ledger


class ReleaseContracts(unittest.TestCase):
    def test_core_and_plan_for_both_pairs(self):
        with TemporaryDirectory() as temp:
            workspace = Path(temp) / "external"
            for group, seeds in contracts.GROUPS.items():
                with self.subTest(group=group), redirect_stdout(StringIO()) as output:
                    cli.main(["plan", "--group", group, "--workspace", str(workspace)])
                    plan = json.loads(output.getvalue())
                    self.assertEqual(plan["group"], dict(group_id=group, donor_seed=seeds[0], refit_seed=seeds[1]))
                    self.assertEqual(plan["updates_per_arm"], 37500)
                    self.assertEqual(plan["stages"], [str(workspace / group / stage) for stage in contracts.STAGES])
            self.assertFalse(workspace.exists())

    def test_unsupported_groups_and_held_out_stage_rejected(self):
        for command, group in (("test", "G1"), ("plan", "G3"), ("refit", "R")):
            with self.subTest(command=command, group=group), patch("sys.stderr", StringIO()), self.assertRaises(SystemExit):
                cli.parse([command, "--group", group, "--workspace", "unused"])

    def test_output_inside_checkout_rejected(self):
        with self.assertRaises(ValueError):
            contracts.workspace_path(contracts.ROOT / "runs")

    def test_symbolic_link_and_parent_traversal_refused(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            actual = root / "real"
            actual.mkdir()
            alias = root / "alias"
            alias.symlink_to(actual, target_is_directory=True)
            for bad in (alias, actual / ".." / "elsewhere"):
                with self.subTest(path=bad), self.assertRaises(ValueError):
                    contracts.workspace_path(bad)

    def test_input_resolution_does_not_open_data(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            graph = root / "sensor_graph" / "adj_mx.pkl"
            graph.parent.mkdir()
            graph.touch()
            self.assertEqual(contracts.input_paths(root, with_speed=False), (None, graph))
            with self.assertRaises(ValueError):
                contracts.input_paths(root)
            raw = root / "metr-la.h5"
            raw.touch()
            self.assertEqual(contracts.input_paths(root), (raw, graph))

    def fake_graph(self, root):
        graph = root / "G2" / "graph"
        graph.mkdir(parents=True)
        for name in contracts.ARTIFACTS["graph"]:
            (graph / name).write_bytes(b"synthetic unrelated bytes")
        contracts.seal(graph, "graph", "G2", "fixture")
        return graph

    def test_accepts_only_same_profile_group_and_core(self):
        with TemporaryDirectory() as temp:
            graph = self.fake_graph(Path(temp))
            self.assertEqual(contracts.inherited(graph.parent, "graph", "G2", "fixture"), graph)
            for group, fingerprint in (("G1", "fixture"), ("G2", "different")):
                with self.subTest(group=group, core=fingerprint), self.assertRaises(ValueError):
                    contracts.inherited(graph.parent, "graph", group, fingerprint)
            receipt = contracts.receipt_path(graph)
            doc = contracts.read(receipt)
            receipt.write_text(json.dumps(doc | {"profile": "historical"}))
            with self.assertRaises(ValueError):
                contracts.inherited(graph.parent, "graph", "G2", "fixture")

    def test_tampered_or_missing_artifact_rejected(self):
        with TemporaryDirectory() as temp:
            graph = self.fake_graph(Path(temp))
            p = graph / "supports.npz"
            p.write_bytes(b"synthetic transcription was changed")
            with self.assertRaises(ValueError):
                contracts.inherited(graph.parent, "graph", "G2", "fixture")
            p.unlink()
            with self.assertRaises(ValueError):
                contracts.inherited(graph.parent, "graph", "G2", "fixture")

    def test_figure_values_are_readable_without_plotting(self):
        self.assertEqual(check_ledger()["block_origins"], 288)


if __name__ == "__main__":
    unittest.main()
