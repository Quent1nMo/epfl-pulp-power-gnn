"""Liberty parsing, netlist timing, stimulus, zero-delay activity and waveform labels."""

import tempfile
import unittest
from pathlib import Path

from powergnn import activity, liberty, labels, netlist, protocol, stimulus
from toy import CELLS, library, netlist as toy_netlist, testbench, timing_graph

LIBERTY_TIMING = """
cell (XOR) {
  pin (Y) {
    timing () {
      related_pin : "A";
      when : "(B)";
      cell_rise (t) {
        index_1 ("10, 20");
        index_2 ("1, 3");
        values ( \\
          "1, 2", \\
          "10, 30" \\
        );
      }
      cell_fall (t) {
        index_1 ("10, 20");
        index_2 ("1, 3");
        values ( \\
          "1, 2", \\
          "8, 12" \\
        );
      }
    }
    timing () {
      related_pin : "A";
      when : "(!B)";
      cell_rise (t) {
        index_1 ("10, 20");
        index_2 ("1, 3");
        values ( \\
          "1, 2", \\
          "14, 18" \\
        );
      }
    }
  }
}
"""


class LibertyChecks(unittest.TestCase):
    def test_functions(self):
        cases = {
            "(!A1 * !B) + (!A2 * !B) + (!C)": lambda v: (not v["A1"] and not v["B"]) or (not v["A2"] and not v["B"]) or not v["C"],
            "A1 ^ B * C": lambda v: (v["A1"] != v["B"]) and v["C"],
            "(A1 B)' + C": lambda v: not (v["A1"] and v["B"]) or v["C"],
            "A1 | A2 & !B": lambda v: v["A1"] or (v["A2"] and not v["B"]),
        }
        names = ["A1", "A2", "B", "C"]
        for text, reference in cases.items():
            function = liberty.compile_function(text)
            for code in range(16):
                values = {name: (code >> i) & 1 for i, name in enumerate(names)}
                self.assertEqual(function(values, 1) & 1, int(bool(reference(values))), text)
        with self.assertRaises(ValueError):
            liberty.compile_function("A1 # B")

    def test_cells(self):
        text = 'cell (X) {\n pin (Y) {\n direction : output;\n function : "(A * B)";\n }\n' \
               ' pin (A) {\n capacitance : 0.5;\n }\n pin (B) {\n capacitance : 0.75;\n }\n}\n'
        parsed = liberty.parse_cells(text)
        self.assertEqual(parsed["X"]["outputs"], {"Y": "(A * B)"})
        self.assertEqual(parsed["X"]["caps"], {"A": 0.5, "B": 0.75})

    def test_delay_tables_and_envelope(self):
        tables = liberty.parse_delay_tables(LIBERTY_TIMING)
        self.assertEqual(tables["XOR"]["A"]["cell_rise"],
                         [([1.0, 3.0], [10.0, 30.0]), ([1.0, 3.0], [14.0, 18.0])])
        lib = liberty.Library({}, tables)
        # load 2: conditional arcs give 20 and 16 for rise (envelope 20), fall 10
        self.assertEqual(lib.pin_delay("XOR", "A", 2.0), (20.0, 10.0))
        self.assertEqual(liberty.interpolate([1.0, 3.0], [10.0, 30.0], 5.0), 50.0)
        self.assertEqual(lib.pin_delay("XOR", "B", 2.0), (0.0, 0.0))


class ActivityChecks(unittest.TestCase):
    def test_activity_density_and_loads(self):
        flat = toy_netlist()
        lib = library()
        vectors = [dict(a=a, b=b, c=1) for a, b in ((0, 0), (1, 0), (0, 1), (1, 1))]
        result = activity.simulate(flat, vectors, lib)
        cells = activity.cell_activity(flat, result, lib)
        # xor output over the four vectors: 0 1 1 0 -> two toggles in four intervals
        self.assertEqual(cells["x"][:2], (0.5, 0.5))
        # a toggles three times and b once; both always sensitize the XOR
        self.assertAlmostEqual(cells["x"][4], 1.0)
        self.assertEqual(cells["x"][2], 0.5)          # AND pin A load
        self.assertEqual(cells["n"][2:4], (0.0, 1.0))  # primary output, no pin load
        toggles, weighted = activity.port_activity(flat, result, lib)
        self.assertAlmostEqual(toggles, 1.0)
        self.assertAlmostEqual(weighted, 0.75 * 1.0 + 0.25 * 2.0)

    def test_timed_density_is_capped_by_arrival_window(self):
        flat = toy_netlist()
        vectors = [dict(a=a, b=b, c=1) for a, b in ((0, 0), (1, 0), (0, 1), (1, 1))]
        result = activity.simulate(flat, vectors, library())
        aligned = activity.timed_density(result, timing_graph(0.0))
        self.assertAlmostEqual(aligned["x"][0], 0.5)   # simultaneous arrivals: no glitch
        self.assertEqual(aligned["x"][1], 0.0)
        skewed = activity.timed_density(result, timing_graph(0.0, slow_b_ps=30.0))
        self.assertEqual(skewed["x"][1], 20.0)         # 20 ps window, 30 ps inertial delay
        self.assertAlmostEqual(skewed["x"][0], 0.5 + 0.5 * 20 / 30)
        self.assertLessEqual(skewed["x"][0], result["density"]["x"])
        held = activity.timed_density(result, timing_graph(0.0), rate=0.5)
        self.assertAlmostEqual(held["x"][0], 1.0)
        self.assertEqual(aligned["n"][3], 30.0)        # late arrival through three cells

    def test_settled_output_check(self):
        flat = toy_netlist()
        applied, displays = stimulus.vectors(flat, testbench(((0, 0), (1, 0), (0, 1))))
        result = activity.simulate(flat, applied, library())
        self.assertEqual(activity.verify_outputs(flat, result, displays, "RESULT 0 1\nRESULT 1 0\nRESULT 2 0\n"), 3)
        with self.assertRaises(ValueError):
            activity.verify_outputs(flat, result, displays, "RESULT 0 1\nRESULT 1 1\nRESULT 2 0\n")


class NetlistChecks(unittest.TestCase):
    def test_mapped_graph_uses_only_netlist_and_library(self):
        graph = netlist.mapped_graph(toy_netlist(), library())
        nodes = {node["id"]: node for node in graph["nodes"]}
        self.assertEqual([node["id"] for node in graph["nodes"]], ["x", "g", "n"])
        self.assertEqual({(e["source"], e["target"], e["target_pin"]) for e in graph["edges"]},
                         {("x", "g", "A"), ("g", "n", "A")})
        self.assertTrue(all(e["wire_rise_ps"] == 0 for e in graph["edges"]))
        self.assertEqual([nodes[k]["arrival_ps"] for k in "xgn"], [10.0, 20.0, 30.0])
        self.assertEqual([nodes[k]["logical_depth"] for k in "xgn"], [1, 2, 3])
        self.assertEqual(nodes["g"]["fanin_arrival_spread_ps"], 10.0)

    def test_topology_hash_ignores_cell_names(self):
        flat = toy_netlist()
        renamed = dict(flat, cells={"z" + k: v for k, v in flat["cells"].items()})
        self.assertEqual(protocol.topology_hash(flat), protocol.topology_hash(renamed))


class StimulusChecks(unittest.TestCase):
    def test_profiles(self):
        flat = dict(ports=dict(a=dict(direction="input", bits=list(range(2, 10))),
                               y=dict(direction="output", bits=[10])), cells={})
        uniform = stimulus.testbench(flat, 8, profile="uniform")
        sparse = stimulus.testbench(flat, 8, profile="sparse")
        held = stimulus.testbench(flat, 8, profile="held4")
        u, _ = stimulus.vectors(flat, uniform)
        s, _ = stimulus.vectors(flat, sparse)
        h, _ = stimulus.vectors(flat, held)
        self.assertEqual(len(u), 8)
        self.assertTrue(all(sv["a"] & ~uv["a"] == 0 for sv, uv in zip(s, u)))  # sparse keeps a subset of bits
        self.assertLess(sum(bin(v["a"]).count("1") for v in s), sum(bin(v["a"]).count("1") for v in u))
        self.assertEqual(len(h), 8)
        self.assertEqual(len({v["a"] for v in h[:4]}), 1)
        self.assertIn('$display("RESULT 7 ', held)

    def test_input_activity(self):
        flat = toy_netlist()
        result = stimulus.input_activity(flat, testbench(((0, 0), (1, 0), (0, 1), (1, 1))), 4)
        self.assertEqual(result["nodes"]["x"], [1.0, 0.5, 0.5])   # a: 3/4 toggles, b: 1/4
        self.assertEqual(result["nodes"]["n"], [0.0, 0.0, 0.0])


class LabelChecks(unittest.TestCase):
    def test_waveform_transition_counts(self):
        text = "\n".join([
            "$timescale 1fs $end", "$scope module tb $end", "$scope module dut $end",
            "$var wire 1 ! n_5 $end", "$var wire 1 \" n_6 $end", "$var wire 2 # bus [1:0] $end",
            "$scope module gate $end", "$var wire 1 $ Y $end", "$upscope $end",
            "$upscope $end", "$upscope $end", "$enddefinitions $end",
            "#0", "0!", "0\"", "b00 #", "0$",
            "#10", "1!", "1$", "b01 #", "#20", "0!", "1\"", "#30", "1!", "b10 #", "#40", ""])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sdf_clean.vcd"
            path.write_bytes(text.encode())
            scalars, vectors = labels.count_transitions(path, chunk_bytes=16)
            self.assertEqual(labels.cell_labels(toy_netlist(), path, ["x", "g"], intervals=2, rate=0.5),
                             [3.0, 1.0])
            with self.assertRaises(ValueError):
                labels.cell_labels(toy_netlist(), path, ["n"], intervals=2, rate=1.0)
        self.assertEqual(scalars, {"n_5": 3, "n_6": 1})
        self.assertEqual(vectors, {("bus", 0): 2, ("bus", 1): 1})
        self.assertEqual(labels.cell_transitions(toy_netlist(), scalars), {"x": 3, "g": 1, "n": None})


if __name__ == "__main__":
    unittest.main()
