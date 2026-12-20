"""Gate-level netlists in Yosys JSON form and their timing graphs.

`mapped_graph` estimates timing from the mapped netlist alone: Liberty NLDM
cell delay at a fixed input slew with the fanout pin load of each cell, the
maximum over conditional arcs, no wires. Placement, buffering, resizing and
STA are not needed. A post-repair timing graph from the physical flow
(`graph.json`) has the same fields and can be used instead.
"""

import collections
import json
from pathlib import Path

OUTPUT_LOAD_FF = 1.0
TIMING_MODEL = ("Liberty NLDM cell delay at a fixed 20 ps input slew and fanout pin load; "
                "maximum over conditional arcs; no placement, wires, repair or STA")


def load_module(path, top="circuit"):
    """One module of a Yosys `write_json` file."""
    modules = json.loads(Path(path).read_text())["modules"]
    if top not in modules and len(modules) == 1:
        (top,) = modules
    return modules[top]


def mapped_graph(flat, library):
    """Timing graph {nodes, edges, timing_model} of a mapped combinational netlist.

    Node fields: id, type, timing_arcs (per input pin rise/fall delay),
    arrival_ps, fanin_arrival_{min,max,spread}_ps, logical_depth. Edge fields:
    source, target, source_pin, target_pin and zero wire delays. Node order is
    the netlist cell order.
    """
    cells = flat["cells"]
    output_pin, drivers = {}, {}
    for name, cell in cells.items():
        pin = library.output_pin(cell["type"])
        output_pin[name] = pin
        drivers[cell["connections"][pin][0]] = name
    load = {}
    for name, cell in cells.items():
        caps = library.cells[cell["type"]]["caps"]
        for pin, bits in cell["connections"].items():
            if cell["port_directions"][pin] == "input" and not isinstance(bits[0], str):
                load[bits[0]] = load.get(bits[0], 0.0) + caps[pin]
    for port in flat["ports"].values():
        if port["direction"] == "output":
            for bit in port["bits"]:
                if not isinstance(bit, str):
                    load[bit] = load.get(bit, 0.0) + OUTPUT_LOAD_FF
    edges = []
    fanin = {name: [] for name in cells}
    users = {name: [] for name in cells}
    for name, cell in cells.items():
        for pin, bits in cell["connections"].items():
            if cell["port_directions"][pin] != "input":
                continue
            source = drivers.get(bits[0]) if not isinstance(bits[0], str) else None
            fanin[name].append((pin, source))
            if source is not None:
                users[source].append(name)
                edges.append(dict(source=source, target=name, source_pin=output_pin[source],
                                  target_pin=pin, wire_rise_ps=0.0, wire_fall_ps=0.0))
    pending = {name: len({s for _, s in fanin[name] if s is not None}) for name in cells}
    ready = [name for name, count in pending.items() if count == 0]
    arrival, depth, nodes = {}, {}, {}
    while ready:
        name = ready.pop()
        cell = cells[name]
        cell_load = load.get(cell["connections"][output_pin[name]][0], 0.0)
        arcs, candidates, latest = [], [], 0.0
        for pin, source in fanin[name]:
            rise, fall = library.pin_delay(cell["type"], pin, cell_load)
            arcs.append(dict(source_pin=pin, target_pin=output_pin[name], rise_ps=rise, fall_ps=fall))
            start = arrival[source] if source is not None else 0.0
            candidates.append(start)
            latest = max(latest, start + max(rise, fall))
        arrival[name] = latest
        depth[name] = 1 + max((depth[s] for _, s in fanin[name] if s is not None), default=0)
        nodes[name] = dict(
            id=name, type=cell["type"], timing_arcs=arcs, arrival_ps=latest,
            fanin_arrival_min_ps=min(candidates, default=0.0),
            fanin_arrival_max_ps=max(candidates, default=0.0),
            fanin_arrival_spread_ps=max(candidates, default=0.0) - min(candidates, default=0.0),
            logical_depth=depth[name])
        for user in set(users[name]):
            pending[user] -= 1
            if pending[user] == 0:
                ready.append(user)
    if len(nodes) != len(cells):
        raise ValueError("Mapped netlist is not a combinational DAG")
    return dict(nodes=[nodes[name] for name in cells], edges=edges, timing_model=TIMING_MODEL)


def statistics(flat):
    """Cell count, maximum fanout and cell-type histogram."""
    fanout = collections.Counter(
        bit for cell in flat["cells"].values() for pin, bits in cell["connections"].items()
        if cell["port_directions"][pin] == "input" for bit in bits)
    return dict(cells=len(flat["cells"]), max_fanout=max(fanout.values(), default=0),
                cell_types=dict(collections.Counter(c["type"] for c in flat["cells"].values())))

