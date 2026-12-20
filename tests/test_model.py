"""Model readout, training, evaluation and the command line on toy data."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from powergnn import cli, data as datamod, evaluation, features, model as modelmod, stimulus
from powergnn.training import make_model, predict, train_model
from toy import netlist as toy_netlist, package


def chain():
    nodes = [dict(id=str(i), type="BUF", arrival_ps=float(i * 10), fanin_arrival_spread_ps=0,
                  timing_arcs=[dict(source_pin="A", target_pin="Y", rise_ps=3, fall_ps=4)])
             for i in range(4)]
    edges = [dict(source=str(i), target=str(i + 1), source_pin="Y", target_pin="A",
                  wire_rise_ps=1, wire_fall_ps=2) for i in range(3)]
    edges.append(dict(source="0", target="3", source_pin="Y", target_pin="A",
                      wire_rise_ps=5, wire_fall_ps=6))
    return dict(nodes=nodes, edges=edges)


class FeatureChecks(unittest.TestCase):
    def test_path_selection(self):
        index, timing, lengths, truncated = features.path_indices(chain())
        # cell 3 has fanins 2 (arrival 20 + 2 + 4) and 0 (arrival 0 + 6 + 4)
        self.assertEqual(index[3, 0, :lengths[3, 0]].tolist(), [0, 3])
        self.assertEqual(index[3, 1, :lengths[3, 1]].tolist(), [0, 1, 2, 3])
        self.assertEqual(timing[3, 1, -1 + lengths[3, 1], 6].item(), 0.0)  # endpoint is not a root
        self.assertEqual(timing[3, 1, 0, 6].item(), 1.0)                    # cell 0 is a root
        self.assertEqual(truncated, 0)

    def test_update_rate_contract(self):
        self.assertEqual(features.update_rate(dict(updates=512, intervals=2048, profile="held4")), 0.25)
        self.assertEqual(features.update_rate(dict(updates=512, intervals=512, profile="sparse")), 1.0)
        with self.assertRaises(ValueError):
            features.update_rate(dict(updates=512, intervals=512, profile="held4"))

    def test_propagate_is_symmetric_normalized(self):
        obs = package()["observations"][0]
        x = torch.eye(5)
        hops = datamod.propagate(x, obs["hop_pairs"], obs["hop_weight"])
        self.assertEqual(hops.shape, (5, 4, 5))
        torch.testing.assert_close(hops[:, 1], hops[:, 1].T)


class ModelChecks(unittest.TestCase):
    def test_bracket_bounds_rate_and_initial_prior(self):
        torch.manual_seed(433)
        data = datamod.Dataset(package(), [0, 1, 2, 3])
        self.assertEqual(data.vocabulary, {"BUF": 0})
        for name in modelmod.VARIANTS:
            model, columns, _ = make_model(name, data, [0, 1, 2, 3], 16)
            model.eval()
            batch = data.batch([4, 5], columns)
            with torch.no_grad():
                _, act = model.cell_terms(batch)
                values = model(batch)
            if columns["readout"] == "bracket":
                self.assertTrue(torch.all(act >= batch["tau"] + features.EPSILON - 1e-6))
                self.assertTrue(torch.all(act <= batch["upper"] + features.EPSILON + 1e-6))
                # before training every bracket arm equals the closed-form estimate
                prior = torch.stack([features.bracket_reference(data.observations[i]).sum() for i in (4, 5)])
                torch.testing.assert_close(values / values[0], prior / prior[0], rtol=1e-4, atol=0)
            if model.encoder is not None:
                width = len(columns["node"]) + (data.type_width if columns["encoder_types"] else 0)
                self.assertEqual(model.encoder.lins[0].in_features, width)
            single = predict(model, data, columns, [4])[0]
            self.assertAlmostEqual(single, values[0].item(), delta=abs(single) * 1e-4)
            data.observations[4]["rate"] = 0.25
            self.assertAlmostEqual(predict(model, data, columns, [4])[0], single / 4, delta=abs(single) * 1e-4)
            data.observations[4]["rate"] = 1.0

    def test_port_buffer_terms_start_at_the_closed_form(self):
        bundle = package()
        for seed, obs in enumerate(bundle["observations"]):
            obs["port"] = torch.tensor([1.0 + seed, 2.0 + seed])
            obs["zero"][:, 3] = 0
            obs["zero"][-1, 3] = 1
        data = datamod.Dataset(bundle, [0, 1, 2, 3])
        self.assertTrue(data.ports)
        baselines = evaluation.baseline_predictions(data, [0, 1, 2, 3])
        reference, plain = baselines["bracket_with_port_buffers"], baselines["bracket_geometric_mean"]
        self.assertNotAlmostEqual(reference[4] / reference[5], plain[4] / plain[5], places=3)
        for name in ("energy_table", "hoga_path_bracket"):
            model, columns, _ = make_model(name, data, [0, 1, 2, 3], 16)
            self.assertEqual(model.port_terms.numel(), 3)
            values = predict(model, data, columns, [4, 5])
            self.assertAlmostEqual(values[0] / values[1], reference[4] / reference[5], places=4)

    def test_node_supervision_learns_the_interpolation(self):
        torch.set_num_threads(1)
        data = datamod.Dataset(package(), list(range(6)))
        initial, columns, _ = make_model("hoga_path_bracket", data, list(range(6)), 16)
        _, start = predict(initial, data, columns, list(range(6)), with_activity=True)
        model, columns, info = train_model("hoga_path_bracket", data, list(range(6)), 433, steps=150,
                                           batch_size=4, hidden=16, learning_rate=1e-2)
        self.assertTrue(info["node_supervised"])
        self.assertLess(info["history"][-1]["train_loss"], info["history"][0]["train_loss"])
        _, end = predict(model, data, columns, list(range(6)), with_activity=True)
        self.assertLess(sum(end), 0.5 * sum(start))
        graph_only = train_model("hoga_bracket_graph_only", data, list(range(6)), 433,
                                 steps=5, batch_size=4, hidden=16, learning_rate=1e-2)[2]
        self.assertFalse(graph_only["node_supervised"])

    def test_wide_control_matches_parameter_budget(self):
        data = datamod.Dataset(package(), list(range(6)))
        path, _, _ = make_model("hoga_path_bracket", data, list(range(6)), 16)
        target = sum(p.numel() for p in path.parameters())
        wide, _, hidden = make_model("hoga_bracket_wide", data, list(range(6)), 16, target)
        self.assertGreater(hidden, 16)
        self.assertLess(abs(sum(p.numel() for p in wide.parameters()) - target) / target, 0.15)


class EvaluationChecks(unittest.TestCase):
    def test_folds_and_metrics(self):
        rows = [dict(family_id=f"f{i % 7}", target_W=1e-6 * (1 + i % 7)) for i in range(28)]
        assignment = evaluation.fold_assignment(rows, 5)
        self.assertEqual(set(assignment.values()), set(range(5)))
        self.assertEqual(len(assignment), 7)
        scores = evaluation.metrics(rows[:2], [rows[0]["target_W"] * 2, rows[1]["target_W"] / 2])
        self.assertAlmostEqual(scores["family_macro_mean_abs_log_error"], math.log(2))
        self.assertAlmostEqual(scores["family_macro_typical_factor"], 2.0)

    def test_split_rejects_shared_topology(self):
        rows = [dict(family_id="a", target_W=1.0, topology_hash="t"),
                dict(family_id="b", target_W=2.0, topology_hash="t")]
        with self.assertRaises(ValueError):
            evaluation.split(rows, 0, 2)


TOY_LIBERTY = """library (toy) {
cell (XOR) {
  pin (A) { capacitance : 1.0; }
  pin (B) { capacitance : 2.0; }
  pin (Y) {
    function : "(A * !B) + (!A * B)";
    timing () {
      related_pin : "A";
      cell_rise (t) {
        index_1 ("20");
        index_2 ("0, 10");
        values ( \\
          "10, 20" \\
        );
      }
    }
    timing () {
      related_pin : "B";
      cell_rise (t) {
        index_1 ("20");
        index_2 ("0, 10");
        values ( \\
          "15, 25" \\
        );
      }
    }
  }
}
cell (AND) {
  pin (A) { capacitance : 0.5; }
  pin (B) { capacitance : 0.5; }
  pin (Y) {
    function : "(A * B)";
  }
}
cell (INV) {
  pin (A) { capacitance : 0.25; }
  pin (Y) {
    function : "(!A)";
  }
}
}
"""


class CommandLineChecks(unittest.TestCase):
    """build -> cv -> report -> train -> predict on a toy dataset with four families."""

    def test_pipeline(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "lib").mkdir()
            # the parser reads one statement per line
            text = TOY_LIBERTY.replace("{ capacitance", "{\n capacitance").replace("; }", ";\n }")
            (folder / "lib/toy.lib").write_text(text)
            dataset = folder / "dataset"
            samples = []
            flat = toy_netlist()
            for number in range(8):
                artifact = dataset / f"s{number}"
                artifact.mkdir(parents=True)
                (artifact / "original.json").write_text(json.dumps(dict(modules=dict(circuit=flat))))
                (artifact / "tb_sdf.v").write_text(stimulus.testbench(flat, 16, seed=number))
                power = 1e-6 * (1 + number)
                samples.append(dict(artifact=f"s{number}", design=f"d{number % 4}", recipe_id=number % 16,
                                    delay_target_ps=1000, target_W=power, topology_hash=f"t{number % 4}",
                                    power_components=dict(internal_W=power / 2, switching_W=power / 2)))
            (dataset / "manifest.json").write_text(json.dumps(dict(samples=samples)))
            registry = folder / "families.json"
            registry.write_text(json.dumps(dict(family_registry={f"d{i}": f"fam{i}" for i in range(4)},
                                                reserved_families=["fam3"])))
            out = folder / "features"
            cli.main(["build", "--dataset", str(dataset), "--out", str(out), "--registry", str(registry),
                      "--liberty-dir", str(folder / "lib"), "--liberty-pattern", "*.lib", "--stage", "mapped"])
            package_ = torch.load(out / "features.pt", weights_only=False)
            self.assertEqual(len(package_["rows"]), 6)   # reserved family skipped
            self.assertIn("port", package_["observations"][0])
            # XOR delay from the toy table at a 0.5 fF AND-pin load: A 10.5 ps, B 15.5 ps
            self.assertAlmostEqual(package_["observations"][0]["timing"][0, 2].item(), 0.0155, places=6)
            common = ["--features", str(out), "--steps", "4", "--seeds", "433", "--batch-size", "2"]
            for fold in range(3):
                cli.main(["cv", *common, "--fold", str(fold), "--folds", "3",
                          "--variants", "energy_table", "hoga_path_bracket"])
            cli.main(["report", "--features", str(out)])
            summary = json.loads((out / "cv/summary.json").read_text())
            self.assertIn("hoga_path_bracket/ensemble", summary)
            self.assertIn("baseline/bracket_with_port_buffers", summary)
            cli.main(["train", *common, "--variant", "hoga_bracket"])
            cli.main(["predict", "--features", str(out)])
            report = json.loads((out / "final/predictions.json").read_text())
            self.assertEqual(report["observations"], 6)


if __name__ == "__main__":
    unittest.main()
