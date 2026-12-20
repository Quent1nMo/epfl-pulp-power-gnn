"""Cell activity estimates from the netlist, the Liberty functions and the stimulus.

Two estimates bracket the activity of every cell output:

- zero-delay toggles: settled output changes between consecutive vectors, a
  glitch-free lower estimate;
- timed transition density: the Najm (1993) transition density limited by the
  arrival window of each cell's active inputs, a glitch-inclusive upper
  estimate.

No delayed waveform, power report or label is read.
"""

from . import stimulus
from .liberty import compile_function


def _toggles(series, mask):
    return bin((series ^ (series >> 1)) & (mask >> 1)).count("1")


def simulate(flat, vectors, library):
    """Bit-parallel zero-delay evaluation in topological order.

    Each net value is a Python integer whose bit t is the settled value in
    interval t. Unknown constants evaluate as zero and are counted. Also
    returns the transition density of every cell output and the
    Boolean-difference probability of each input pin.
    """
    cells = library.cells
    count = len(vectors)
    mask = (1 << count) - 1
    net = {}
    for name, port in flat["ports"].items():
        if port["direction"] != "input":
            continue
        for index, bit in enumerate(port["bits"]):
            net[bit] = sum(((v[name] >> index) & 1) << t for t, v in enumerate(vectors))
    unknown_constants = 0

    def value(bit):
        nonlocal unknown_constants
        if isinstance(bit, str):
            if bit == "1":
                return mask
            if bit != "0":
                unknown_constants += 1
            return 0
        return net[bit]

    drivers, compiled = {}, {}
    for name, cell in flat["cells"].items():
        if cell["type"] not in cells or len(cells[cell["type"]]["outputs"]) != 1:
            raise ValueError(f"Unsupported cell for zero-delay evaluation: {cell['type']}")
        if cell["type"] not in compiled:
            (pin, function), = cells[cell["type"]]["outputs"].items()
            compiled[cell["type"]] = (pin, compile_function(function))
        bits = cell["connections"][compiled[cell["type"]][0]]
        if len(bits) != 1 or bits[0] in drivers or bits[0] in net:
            raise ValueError("Zero-delay evaluation needs single-bit single-driver outputs")
        drivers[bits[0]] = name
    pending, users, ready = {}, {}, []
    for name, cell in flat["cells"].items():
        sources = {drivers[bit] for pin, bits in cell["connections"].items()
                   if cell["port_directions"][pin] == "input"
                   for bit in bits if not isinstance(bit, str) and bit in drivers}
        pending[name] = len(sources)
        for source in sources:
            users.setdefault(source, []).append(name)
        if not sources:
            ready.append(name)
    output_bit, cell_density, sensitivity, order = {}, {}, {}, []
    # Transition density D(y) = sum_i P(dy/dx_i) * D(x_i), with Boolean-difference
    # probabilities measured on the settled vectors. Every sensitized input event
    # counts separately, so it includes glitches and ignores inertial filtering.
    density = {bit: _toggles(series, mask) / count for bit, series in net.items()}
    while ready:
        name = ready.pop()
        cell = flat["cells"][name]
        pin, function = compiled[cell["type"]]
        pins = {p: value(bits[0]) for p, bits in cell["connections"].items()
                if cell["port_directions"][p] == "input"}
        bit = cell["connections"][pin][0]
        net[bit] = function(pins, mask) & mask
        output_bit[name] = bit
        total = 0.0
        sensitivity[name] = {}
        for p, bits in cell["connections"].items():
            source = bits[0]
            if cell["port_directions"][p] != "input" or isinstance(source, str):
                continue
            flipped = function({**pins, p: pins[p] ^ mask}, mask) & mask
            share = bin(flipped ^ net[bit]).count("1") / count
            sensitivity[name][p] = (share, source)
            total += share * density[source]
        density[bit] = total
        cell_density[name] = total
        order.append(name)
        for user in users.get(name, ()):
            pending[user] -= 1
            if pending[user] == 0:
                ready.append(user)
    if len(order) != len(flat["cells"]):
        raise ValueError("Zero-delay evaluation requires a combinational DAG")
    return dict(net=net, output_bit=output_bit, count=count, mask=mask,
                density=cell_density, sensitivity=sensitivity, order=order,
                input_density={bit: density[bit] for port in flat["ports"].values()
                               if port["direction"] == "input" for bit in port["bits"]},
                unknown_constants=unknown_constants)


def timed_density(result, graph, rate=1.0):
    """Transition density limited by the input-arrival window of each cell.

    The window `w` spans the earliest and latest arrival of a cell's active
    inputs and `d` is its largest pin delay. A cell produces at most about
    1 + w/d output events per input update, and events beyond the zero-delay
    toggles need input events separated by more than `d`:

        limit = min(total, (1 + w/d) * min(1, total))
        timed = zero_delay + max(limit - zero_delay, 0) * min(1, w/d)

    Early and late arrivals propagate through the pin envelopes and wire delays
    that the timing graph carries. `rate` is the fraction of intervals with a
    new vector, so densities are per update.
    Returns {cell: (timed density, window_ps, early_ps, late_ps)}.
    """
    arcs = {}
    for node in graph["nodes"]:
        delays = {}
        for arc in node["timing_arcs"]:
            delays[arc["source_pin"]] = max(delays.get(arc["source_pin"], 0.0),
                                            arc["rise_ps"], arc["fall_ps"])
        arcs[node["id"]] = delays
    wires = {(edge["target"], edge["target_pin"]): max(edge["wire_rise_ps"], edge["wire_fall_ps"])
             for edge in graph["edges"]}
    density = {bit: value / rate for bit, value in result["input_density"].items()}
    early, late, timed = {}, {}, {}
    for name in result["order"]:
        total = 0.0
        active_early, active_late, every_early, every_late = [], [], [], []
        for pin, (share, source) in result["sensitivity"][name].items():
            delay = arcs[name].get(pin, 0.0)
            wire = wires.get((name, pin), 0.0)
            first = early.get(source, 0.0) + wire + delay
            last = late.get(source, 0.0) + wire + delay
            every_early.append(first)
            every_late.append(last)
            if share * density[source] > 0:
                active_early.append(first)
                active_late.append(last)
                total += share * density[source]
        window = max(active_late) - min(active_early) if active_early else 0.0
        inertial = max(arcs[name].values(), default=0.0)
        ratio = window / max(inertial, 1e-3)
        bit = result["output_bit"][name]
        settled = _toggles(result["net"][bit], result["mask"]) / result["count"] / rate
        limit = min(total, (1 + ratio) * min(1.0, total))
        density[bit] = settled + max(limit - settled, 0.0) * min(1.0, ratio)
        early[bit] = min(every_early, default=0.0)
        late[bit] = max(every_late, default=0.0)
        timed[name] = (density[bit], window, early[bit], late[bit])
    return timed


def fanout_loads(flat, library):
    """{net bit: summed input pin capacitance of its sink cells, in fF}."""
    load = {}
    for cell in flat["cells"].values():
        caps = library.cells[cell["type"]]["caps"]
        for pin, bits in cell["connections"].items():
            if cell["port_directions"][pin] == "input":
                for bit in bits:
                    if not isinstance(bit, str):
                        load[bit] = load.get(bit, 0.0) + caps[pin]
    return load


def port_activity(flat, result, library):
    """Primary-input toggles per interval: (sum, sum weighted by fanout load in fF)."""
    load = fanout_loads(flat, library)
    total = sum(result["input_density"].values())
    weighted = sum(d * load.get(bit, 0.0) for bit, d in result["input_density"].items())
    return total, weighted


def cell_activity(flat, result, library):
    """{cell: (output probability, toggles per interval, fanout load fF,
    drives a primary output, transition density per interval)}."""
    count, mask = result["count"], result["mask"]
    load = fanout_loads(flat, library)
    outputs = {bit for port in flat["ports"].values() if port["direction"] == "output"
               for bit in port["bits"] if not isinstance(bit, str)}
    features = {}
    for name, bit in result["output_bit"].items():
        series = result["net"][bit]
        features[name] = (bin(series).count("1") / count, _toggles(series, mask) / count,
                          load.get(bit, 0.0), float(bit in outputs), result["density"][name])
    return features


def verify_outputs(flat, result, displays, log_text):
    """Compare simulated primary outputs with a settled simulator log.

    Returns the number of compared output values; raises on a mismatch.
    """
    lines = [line.split() for line in log_text.splitlines() if line.startswith("RESULT ")]
    if len(lines) != result["count"]:
        raise ValueError("Simulation log length differs from the stimulus")
    compared = 0
    for index, (tokens, (formats, names)) in enumerate(zip(lines, displays)):
        if int(tokens[1]) != index or len(tokens) - 2 != len(names) or len(formats) != len(names):
            raise ValueError("Unexpected RESULT line layout")
        for token, spec, name in zip(tokens[2:], formats, names):
            expected = int(token, {"h": 16, "b": 2, "d": 10}[spec[-1]])
            actual = 0
            for position, bit in enumerate(flat["ports"][name]["bits"]):
                if isinstance(bit, str):
                    actual |= (bit == "1") << position
                else:
                    actual |= ((result["net"][bit] >> index) & 1) << position
            if actual != expected:
                raise ValueError(f"Zero-delay output mismatch at vector {index}, port {name}")
            compared += 1
    return compared


def extract(flat, testbench, library, graph=None, rate=1.0, log_text=None):
    """Zero-delay activity of every cell, optional timed density and output check."""
    applied, displays = stimulus.vectors(flat, testbench)
    result = simulate(flat, applied, library)
    checked = verify_outputs(flat, result, displays, log_text) if log_text else 0
    return dict(
        nodes=cell_activity(flat, result, library),
        ports=port_activity(flat, result, library),
        timed=timed_density(result, graph, rate) if graph else None,
        intervals=result["count"],
        verified_output_values=checked,
        unknown_constants=result["unknown_constants"],
    )
