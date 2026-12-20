"""Input stimulus: testbench generation, vector parsing and input activity.

A testbench applies one vector per interval and prints a `RESULT <i> ...` line
with the settled outputs at the end of each interval. The model reads only the
applied vectors; the printed outputs are used to check the zero-delay
evaluation.
"""

import random
import re

PERIOD_PS = 200000
ASSIGNMENT = re.compile(r"\b(\w+)=(?:(\d+)'h([0-9a-fA-F]+)|(\d+));")
DISPLAY = re.compile(r'\$display\("RESULT (\d+)([^"]*)"\s*,?(.*?)\);')
PROFILES = ("uniform", "sparse", "held4")


def _uniform(flat, mode, count, seed, period):
    ports = flat["ports"]
    declarations, connections, initial, vectors = [], [], [], []
    for name, port in ports.items():
        declarations.append(
            f'{"reg" if port["direction"] == "input" else "wire"} [{len(port["bits"]) - 1}:0] {name};')
        connections.append(f".{name}({name})")
        if port["direction"] == "input":
            initial.append(name + "=0;")
    rng = random.Random(seed)
    outputs = sorted(n for n, p in ports.items() if p["direction"] == "output")
    formats = " ".join("%h" for _ in outputs)
    for i in range(count):
        assignments = []
        for name, port in sorted(ports.items()):
            if port["direction"] == "input":
                width = len(port["bits"])
                assignments.append(f"{name}={width}'h{rng.getrandbits(width):x};")
        vectors.append("".join(assignments) + f' #{period - 1000}; $display("RESULT {i} {formats}",'
                       + ",".join(outputs) + "); #1000;")
    text = ("`timescale 1ps/1fs\nmodule tb;\n" + "\n".join(declarations) + "\ncircuit dut("
            + ",".join(connections) + ");\ninitial begin\n" + "\n".join(initial) + "\n")
    if mode != "reference":
        text += f'$dumpfile("{mode}.vcd");$dumpvars(0,dut);\n'
    if mode == "sdf":
        text += '$sdf_annotate("envelope.sdf",dut);\n'
    return text + f"#{period};\n" + "\n".join(vectors) + "\n$finish;end\nendmodule\n"


def testbench(flat, intervals, seed=433, profile="uniform", mode="sdf", period=PERIOD_PS,
              sparse_probability=0.2):
    """Verilog testbench for module `circuit` with one of the workload profiles.

    uniform: independent uniform random vectors, one per interval.
    sparse:  each input bit of a uniform vector is kept with probability 0.2,
             otherwise forced to zero.
    held4:   each vector is held for four intervals (update rate 0.25).
    `mode` names the dumped waveform ("sdf" also annotates `envelope.sdf`);
    "reference" dumps nothing.
    """
    if profile not in PROFILES:
        raise ValueError("Unknown workload profile")
    hold = 4 if profile == "held4" else 1
    if intervals % hold:
        raise ValueError("Interval count must contain complete held vectors")
    text = _uniform(flat, mode, intervals // hold, seed, period)
    if profile == "uniform":
        return text
    rng = random.Random(seed + 921743)

    def sparsify(match):
        name, width, hexadecimal, _ = match.groups()
        if not width:
            return match[0]
        width = int(width)
        mask = sum((rng.random() < sparse_probability) << bit for bit in range(width))
        return f"{name}={width}'h{int(hexadecimal, 16) & mask:x};"

    lines, index = [], 0
    for line in text.splitlines():
        if '$display("RESULT ' not in line:
            lines.append(line)
            continue
        if profile == "sparse":
            line = ASSIGNMENT.sub(sparsify, line)
        for _ in range(hold):
            lines.append(re.sub(r"RESULT \d+ ", f"RESULT {index} ", line))
            index += 1
    return "\n".join(lines) + "\n"


def vectors(flat, text):
    """Per-interval input port values and the RESULT display layout.

    Returns ([{port: int}], [(formats, output names)]).
    """
    ports = [n for n, p in flat["ports"].items() if p["direction"] == "input"]
    values = {name: 0 for name in ports}
    applied, displays = [], []
    for line in text.splitlines():
        for name, width, hex_value, decimal in ASSIGNMENT.findall(line):
            if name in values:
                values[name] = int(hex_value, 16) if width else int(decimal)
        match = DISPLAY.search(line)
        if match:
            applied.append(dict(values))
            displays.append((match[2].split(), [a.strip() for a in match[3].split(",") if a.strip()]))
    if not applied:
        raise ValueError("Testbench has no RESULT vectors")
    return applied, displays


def input_activity(flat, text, expected_vectors=None):
    """Primary-input statistics per cell and per circuit, from the stimulus only.

    nodes[cell] = [driven by a primary input, mean input probability of one,
    mean input toggles per interval] over the cell's primary-input pins.
    global_features = [mean probability of one, mean toggles per interval,
    fraction of input bits that never toggle, input bits / 1024].
    """
    ports = {name: port for name, port in flat["ports"].items() if port["direction"] == "input"}
    values = {name: 0 for name in ports}
    ones = {name: [0] * len(port["bits"]) for name, port in ports.items()}
    toggles = {name: [0] * len(port["bits"]) for name, port in ports.items()}
    previous = values.copy()
    count = 0
    for line in text.splitlines():
        for name, width, hex_value, decimal in ASSIGNMENT.findall(line):
            if name in ports:
                values[name] = int(hex_value, 16) if width else int(decimal)
        if '$display("RESULT ' not in line:
            if count == 0:
                previous = values.copy()
            continue
        for name, port in ports.items():
            for index in range(len(port["bits"])):
                ones[name][index] += (values[name] >> index) & 1
                toggles[name][index] += ((values[name] ^ previous[name]) >> index) & 1
        previous = values.copy()
        count += 1
    if expected_vectors is not None and count != expected_vectors:
        raise ValueError("Stimulus vector count differs from the declared protocol")
    bits = {}
    for name, port in ports.items():
        for index, bit in enumerate(port["bits"]):
            bits[bit] = [ones[name][index] / count, toggles[name][index] / count]
    per_node = {}
    for name, cell in flat["cells"].items():
        driven = [bits[bit] for pin, connection in cell["connections"].items()
                  if cell["port_directions"][pin] == "input" for bit in connection if bit in bits]
        per_node[name] = ([1.0, sum(v[0] for v in driven) / len(driven),
                           sum(v[1] for v in driven) / len(driven)] if driven else [0.0, 0.0, 0.0])
    population = list(bits.values())
    if not population:
        raise ValueError("Circuit has no primary input bits")
    return dict(
        nodes=per_node,
        global_features=[
            sum(v[0] for v in population) / len(population),
            sum(v[1] for v in population) / len(population),
            sum(v[1] == 0 for v in population) / len(population),
            len(population) / 1024,
        ],
        vectors=count,
    )
