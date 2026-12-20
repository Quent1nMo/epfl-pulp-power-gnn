"""A three-cell toy library and netlist shared by the tests."""

import torch

from powergnn import features
from powergnn.liberty import Library

CELLS = {
    "XOR": dict(outputs={"Y": "(A * !B) + (!A * B)"}, caps={"A": 1.0, "B": 2.0}),
    "AND": dict(outputs={"Y": "(A * B)"}, caps={"A": 0.5, "B": 0.5}),
    "INV": dict(outputs={"Y": "(!A)"}, caps={"A": 0.25}),
}


def flat_delay(pins, delay=10.0):
    return {p: {"cell_rise": [([0.0, 10.0], [delay, delay])],
                "cell_fall": [([0.0, 10.0], [delay, delay])]} for p in pins}


def library():
    return Library(CELLS, {"XOR": flat_delay("AB"), "AND": flat_delay("AB"), "INV": flat_delay("A")})


def netlist():
    """y = !((a ^ b) & c); net ids: a=2 b=3 c=4, xor=5, and=6, y=7."""
    def cell(kind, **pins):
        return dict(type=kind, connections={k: [v] for k, v in pins.items()},
                    port_directions={k: "output" if k == "Y" else "input" for k in pins})
    return dict(
        ports=dict(a=dict(direction="input", bits=[2]), b=dict(direction="input", bits=[3]),
                   c=dict(direction="input", bits=[4]), y=dict(direction="output", bits=[7])),
        cells=dict(x=cell("XOR", A=2, B=3, Y=5), g=cell("AND", A=5, B=4, Y=6),
                   n=cell("INV", A=6, Y=7)))


def testbench(pairs):
    return "\n".join(f'a={a}; b={b}; c=1; $display("RESULT {i} %b",y);' for i, (a, b) in enumerate(pairs))


def timing_graph(skew_ps, slow_b_ps=10.0):
    arc = lambda pins: [dict(source_pin=p, target_pin="Y", rise_ps=10.0, fall_ps=10.0) for p in pins]
    xor = [dict(source_pin="A", target_pin="Y", rise_ps=10.0, fall_ps=10.0),
           dict(source_pin="B", target_pin="Y", rise_ps=slow_b_ps, fall_ps=slow_b_ps)]
    return dict(
        nodes=[dict(id="x", timing_arcs=xor), dict(id="g", timing_arcs=arc("AB")),
               dict(id="n", timing_arcs=arc("A"))],
        edges=[dict(source="x", target="g", source_pin="Y", target_pin="A",
                    wire_rise_ps=skew_ps, wire_fall_ps=skew_ps),
               dict(source="g", target="n", source_pin="Y", target_pin="A",
                    wire_rise_ps=0.0, wire_fall_ps=0.0)])


def random_observation(seed, nodes=5):
    """Chain graph with random features and a valid activity bracket."""
    generator = torch.Generator().manual_seed(seed)
    tau = torch.rand(nodes, generator=generator)
    edges = torch.tensor([list(range(nodes - 1)), list(range(1, nodes))])
    pairs = torch.unique(torch.cat((edges, edges.flip(0)), dim=1), dim=1)
    degree = torch.bincount(pairs[0], minlength=nodes).clamp(min=1).float()
    graph = dict(nodes=[dict(id=str(i), type="BUF", arrival_ps=float(i), fanin_arrival_spread_ps=0,
                             timing_arcs=[dict(source_pin="A", target_pin="Y", rise_ps=3, fall_ps=4)])
                        for i in range(nodes)],
                 edges=[dict(source=str(i), target=str(i + 1), source_pin="Y", target_pin="A",
                             wire_rise_ps=1, wire_fall_ps=2) for i in range(nodes - 1)])
    index, path_timing, lengths, _ = features.path_indices(graph)
    return dict(
        kinds=torch.zeros(nodes, dtype=torch.int16),
        base=torch.rand(nodes, len(features.BASE_COLUMNS), generator=generator),
        zero=torch.rand(nodes, len(features.ZD_COLUMNS), generator=generator),
        timing=torch.rand(nodes, len(features.TIMING_COLUMNS), generator=generator),
        timed=torch.rand(nodes, len(features.TIMED_COLUMNS), generator=generator),
        config=torch.zeros(len(features.CONFIG_COLUMNS)), edge_index=edges, hop_pairs=pairs,
        hop_weight=torch.rsqrt(degree[pairs[0]] * degree[pairs[1]]),
        path_index=index, path_timing=path_timing, path_lengths=lengths,
        tau=tau, upper=tau * (1 + 4 * torch.rand(nodes, generator=generator)),
        load=torch.rand(nodes, generator=generator), rate=1.0)


def package(count=6):
    """Labels whose true activity sits at 30% of the log bracket."""
    observations = [random_observation(i) for i in range(count)]
    truth = [torch.exp(0.7 * torch.log(obs["tau"] + features.EPSILON)
                       + 0.3 * torch.log(obs["upper"] + features.EPSILON)) for obs in observations]
    rows = [dict(family_id=f"family{i % 3}", topology_hash=str(i),
                 target_W=float(1e-6 * ((obs["load"] + 1) * value).sum()))
            for i, (obs, value) in enumerate(zip(observations, truth))]
    return dict(rows=rows, observations=observations, types=["BUF", "INV"], node_activity=truth)
