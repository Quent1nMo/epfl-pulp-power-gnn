"""Tensors of one graph/workload observation.

An observation pairs a netlist, a synthesis configuration and a stimulus. Its
features come from the netlist, the Liberty library and the stimulus only.
The power label and the per-cell transition counts are attached separately.
"""

import math

import torch

from . import activity, stimulus

MAX_STEPS = 8          # cells per path suffix
EPSILON = 1e-3         # floor inside the activity bracket
RECIPES = 16           # ABC recipe one-hot width
BASE_COLUMNS = [
    "log1p_indegree", "log1p_outdegree", "primary_input_driven",
    "input_probability_one", "input_toggles_per_update",
    "cell_input_count/4", "log1p_cell_input_pin_cap_fF",
]
ZD_COLUMNS = [
    "zero_delay_output_probability_one", "zero_delay_output_toggles_per_update",
    "log1p_fanout_pin_load_fF", "drives_primary_output",
]
TIMING_COLUMNS = [
    "max_rise_ps/100", "max_fall_ps/100", "output_arrival_ps/1000",
    "fanin_min_arrival_ps/1000", "fanin_max_arrival_ps/1000",
    "fanin_arrival_spread_ps/1000", "logical_depth/100",
]
TIMED_COLUMNS = [
    "log1p_timed_density_per_update", "log_activity_bracket_ratio",
    "active_input_arrival_window_ps/1000", "early_arrival_ps/1000",
]
CONFIG_COLUMNS = [f"abc_recipe_{i}" for i in range(RECIPES)] + [
    "delay_target_ps/20000", "mean_input_probability_one",
    "mean_input_toggles_per_update", "fixed_input_fraction",
]
PATH_TIMING_COLUMNS = [
    "pin_rise_ps/100", "pin_fall_ps/100", "wire_rise_ps/100", "wire_fall_ps/100",
    "output_arrival_ps/1000", "fanin_arrival_spread_ps/1000", "root",
]
STAGES = ("mapped", "repaired")


def update_rate(row):
    """Fraction of intervals that apply a new input vector (held4 = 0.25)."""
    rate = row["updates"] / row["intervals"] if "updates" in row else 1.0
    expected = 0.25 if row.get("profile") == "held4" else 1.0
    if not math.isclose(rate, expected):
        raise ValueError("Update rate disagrees with the declared workload profile")
    return rate


def path_indices(graph, max_steps=MAX_STEPS):
    """Two fanin path suffixes per cell, as cell indices plus timing columns.

    At every cell the fanin with the lowest and the highest candidate arrival
    (source arrival + wire + pin delay) is followed upstream for at most
    `max_steps` cells. Suffixes are ordered upstream first. Returns
    (index [cells, 2, steps], timing [cells, 2, steps, 7], lengths [cells, 2],
    number of truncated suffixes).
    """
    nodes = graph["nodes"]
    ids = {node["id"]: i for i, node in enumerate(nodes)}
    incoming = [[] for _ in nodes]
    for edge in graph["edges"]:
        source, target = ids[edge["source"]], ids[edge["target"]]
        arcs = [arc for arc in nodes[target]["timing_arcs"] if arc["source_pin"] == edge["target_pin"]]
        if not arcs:
            raise ValueError("Connected destination pin has no timing arc")
        rise = max(arc["rise_ps"] for arc in arcs)
        fall = max(arc["fall_ps"] for arc in arcs)
        wire = [edge["wire_rise_ps"], edge["wire_fall_ps"]]
        values = [rise, fall, *wire]
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("Invalid pin/wire delay")
        score = nodes[source]["arrival_ps"] + max(wire) + max(rise, fall)
        incoming[target].append((score, nodes[source]["id"], source, values))
    selections = [[None, None] for _ in nodes]
    for i, edges in enumerate(incoming):
        if edges:
            ordered = sorted(edges)
            selections[i] = [ordered[0], ordered[-1]]
    index = torch.zeros(len(nodes), 2, max_steps, dtype=torch.int32)
    timing = torch.zeros(len(nodes), 2, max_steps, len(PATH_TIMING_COLUMNS))
    lengths = torch.zeros(len(nodes), 2, dtype=torch.long)
    truncated = 0
    for endpoint in range(len(nodes)):
        for branch in range(2):
            current = endpoint
            sequence = []
            for _ in range(max_steps):
                if current in [item[0] for item in sequence]:
                    raise ValueError("Path encoder requires a combinational DAG")
                selected = selections[current][branch]
                delays = selected[3] if selected else [0.0] * 4
                sequence.append((current, [v / 100 for v in delays] + [
                    nodes[current]["arrival_ps"] / 1000,
                    nodes[current]["fanin_arrival_spread_ps"] / 1000,
                    float(selected is None)]))
                if selected is None:
                    break
                current = selected[2]
            else:
                truncated += 1
            sequence.reverse()
            lengths[endpoint, branch] = len(sequence)
            index[endpoint, branch, :len(sequence)] = torch.tensor(
                [item[0] for item in sequence], dtype=torch.int32)
            timing[endpoint, branch, :len(sequence)] = torch.tensor([item[1] for item in sequence])
    return index, timing, lengths, truncated


def observation(flat, graph, testbench, row, library, type_index, stage="mapped", log_text=None):
    """Feature tensors of one observation.

    flat: Yosys JSON module of the netlist whose cells are the graph nodes.
    graph: its timing graph (`netlist.mapped_graph`, or a post-repair
      `graph.json` from the physical flow).
    row: recipe_id, delay_target_ps, and updates/intervals/profile for held
      workloads.
    log_text: optional settled simulation log; every printed output is checked
      against the zero-delay evaluation.
    With stage "mapped", graph-level port activity is added for the readout
    terms of the per-port buffers that the physical flow inserts.
    """
    if stage not in STAGES:
        raise ValueError("Unknown input stage")
    rate = update_rate(row)
    zd = activity.extract(flat, testbench, library, graph, rate, log_text)
    if row.get("intervals", zd["intervals"]) != zd["intervals"]:
        raise ValueError("Declared interval count differs from the testbench")
    inputs = graph.get("input_activity") or stimulus.input_activity(flat, testbench, zd["intervals"])
    nodes = graph["nodes"]
    ids = {node["id"]: i for i, node in enumerate(nodes)}
    if set(ids) != set(flat["cells"]):
        raise ValueError("Graph nodes differ from netlist cells")
    edges = torch.tensor([[ids[e["source"]] for e in graph["edges"]],
                          [ids[e["target"]] for e in graph["edges"]]], dtype=torch.int64)
    indegree = torch.bincount(edges[1], minlength=len(ids))
    outdegree = torch.bincount(edges[0], minlength=len(ids))
    base = torch.zeros(len(nodes), len(BASE_COLUMNS))
    zero = torch.zeros(len(nodes), len(ZD_COLUMNS))
    timed = torch.zeros(len(nodes), len(TIMED_COLUMNS))
    timing = torch.zeros(len(nodes), len(TIMING_COLUMNS))
    load = torch.zeros(len(nodes))
    tau = torch.zeros(len(nodes))
    upper = torch.zeros(len(nodes))
    kinds = torch.zeros(len(nodes), dtype=torch.int16)
    for i, node in enumerate(nodes):
        kinds[i] = type_index[node["type"]]
        caps = library.cells[node["type"]]["caps"]
        driven, probability, toggles = inputs["nodes"][node["id"]]
        base[i] = torch.tensor([
            math.log1p(indegree[i].item()), math.log1p(outdegree[i].item()),
            driven, probability, toggles / rate, len(caps) / 4, math.log1p(sum(caps.values()))])
        p_one, toggle, pin_load, is_output, _ = zd["nodes"][node["id"]]
        density, window, early, _ = zd["timed"][node["id"]]
        load[i] = pin_load + is_output
        tau[i] = toggle / rate
        upper[i] = max(density, tau[i].item())
        zero[i] = torch.tensor([p_one, tau[i].item(), math.log1p(load[i].item()), is_output])
        timed[i] = torch.tensor([
            math.log1p(upper[i].item()),
            math.log((upper[i].item() + EPSILON) / (tau[i].item() + EPSILON)),
            window / 1000, early / 1000])
        timing[i] = torch.tensor([
            max((arc["rise_ps"] for arc in node["timing_arcs"]), default=0) / 100,
            max((arc["fall_ps"] for arc in node["timing_arcs"]), default=0) / 100,
            node["arrival_ps"] / 1000, node["fanin_arrival_min_ps"] / 1000,
            node["fanin_arrival_max_ps"] / 1000, node["fanin_arrival_spread_ps"] / 1000,
            node["logical_depth"] / 100])
    if not 0 <= row["recipe_id"] < RECIPES:
        raise ValueError(f"ABC recipe ID exceeds the declared {RECIPES}-category schema")
    config = torch.zeros(len(CONFIG_COLUMNS))
    config[row["recipe_id"]] = 1
    mean_p, mean_toggle, fixed, _ = inputs["global_features"]
    config[RECIPES:] = torch.tensor([row["delay_target_ps"] / 20000, mean_p, mean_toggle / rate, fixed])
    index, path_timing, lengths, truncated = path_indices(graph)
    pairs = torch.unique(torch.cat((edges, edges.flip(0)), dim=1), dim=1)
    degree = torch.bincount(pairs[0], minlength=len(nodes)).clamp(min=1).float()
    weight = torch.rsqrt(degree[pairs[0]] * degree[pairs[1]])
    extra = {}
    if stage == "mapped":
        # The flow adds one buffer per port bit, absent from the mapped netlist.
        # Their activity enters as input toggles and toggles times fanout load.
        toggles, weighted = zd["ports"]
        extra["port"] = torch.tensor([toggles / rate, weighted / rate], dtype=torch.float32)
    return dict(
        **extra,
        kinds=kinds, base=base, zero=zero, timing=timing, timed=timed, config=config,
        edge_index=edges, hop_pairs=pairs, hop_weight=weight,
        path_index=index, path_timing=path_timing, path_lengths=lengths,
        tau=tau, upper=upper, load=load, rate=rate,
        node_ids=[node["id"] for node in nodes],
        check=dict(nodes=len(nodes), truncated_paths=truncated,
                   max_arrival_ps=max(node["arrival_ps"] for node in nodes),
                   verified_output_values=zd["verified_output_values"],
                   unknown_constants=zd["unknown_constants"]),
    )


def bracket_reference(obs):
    """Closed-form estimate per cell: (pin load + 1 fF) * geometric-mean activity."""
    return (obs["load"] + 1) * torch.sqrt((obs["tau"] + EPSILON) * (obs["upper"] + EPSILON))
