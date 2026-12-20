"""Per-cell transition counts from a delayed-simulation VCD (supervision only).

The counts come from the waveform that produced the power label. They train
and evaluate the activity interpolation and are never model inputs.
"""

import collections
import gzip
import re

SCALAR = re.compile(rb"^([01][!-~]+)$", re.M)
VECTOR = re.compile(rb"^b([01xzXZ]+) ([!-~]+)$", re.M)
VARIABLE = re.compile(r"\$var\s+\w+\s+(\d+)\s+(\S+)\s+(\S+)(?:\s+\[(\d+):(\d+)\])?\s+\$end")


def count_transitions(path, scope=("tb", "dut"), chunk_bytes=1 << 24):
    """Transitions per variable name in one scope of a (gzipped) VCD.

    Scalars: value-change lines are counted per value. Repeated dumps of the
    same value add no transition, so the count is
    min(lines - 1, 2 * min(zeros, ones)). Vectors are compared bit by bit.
    Returns ({name: count} for scalars, {(name, bit): count} for vector bits).
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    scalars, vectors = {}, {}
    with opener(path, "rb") as stream:
        stack = []
        for raw in stream:
            line = raw.decode()
            if line.startswith("$scope"):
                stack.append(line.split()[2])
            elif line.startswith("$upscope"):
                stack.pop()
            elif line.startswith("$var") and tuple(stack) == scope:
                match = VARIABLE.match(line)
                if match is None:
                    raise ValueError(f"Unsupported VCD variable: {line.strip()}")
                width, identifier, name = int(match[1]), match[2].encode(), match[3]
                if width == 1 and match[4] is None:
                    scalars.setdefault(identifier, []).append(name)
                else:
                    low = int(match[5]) if match[5] is not None else 0
                    vectors.setdefault(identifier, []).append((name, width, low))
            elif "$enddefinitions" in line:
                break
        counts = collections.Counter()
        previous = {}
        bit_counts = collections.Counter()
        tail = b""
        while True:
            chunk = stream.read(chunk_bytes)
            if not chunk:
                break
            data = tail + chunk
            cut = data.rfind(b"\n") + 1
            tail, data = data[cut:], data[:cut]
            counts.update(SCALAR.findall(data))
            if vectors:
                for value, identifier in VECTOR.findall(data):
                    if identifier not in vectors or not set(value) <= {48, 49}:
                        continue
                    current = int(value, 2)
                    if identifier in previous:
                        changed = current ^ previous[identifier]
                        position = 0
                        while changed:
                            if changed & 1:
                                bit_counts[identifier, position] += 1
                            changed >>= 1
                            position += 1
                    previous[identifier] = current
        if tail.strip():
            counts.update(SCALAR.findall(tail + b"\n"))
    scalar_result = {}
    for identifier, names in scalars.items():
        zeros, ones = counts[b"0" + identifier], counts[b"1" + identifier]
        value = max(0, min(zeros + ones - 1, 2 * min(zeros, ones)))
        for name in names:
            scalar_result[name] = value
    vector_result = {}
    for identifier, entries in vectors.items():
        for name, width, low in entries:
            for position in range(width):
                vector_result[name, low + position] = bit_counts[identifier, position]
    return scalar_result, vector_result


def cell_transitions(flat, scalars):
    """{cell: transitions of its output net}; None where the net is not dumped.

    The timed simulation netlist names every net n_<bit>, where <bit> is the
    net number in the Yosys JSON netlist that was simulated.
    """
    result = {}
    for cell_name, cell in flat["cells"].items():
        outputs = [bits[0] for pin, bits in cell["connections"].items()
                   if cell["port_directions"][pin] == "output"]
        result[cell_name] = scalars.get(f"n_{outputs[0]}") if len(outputs) == 1 else None
    return result


def cell_labels(simulated_flat, waveform, node_ids, intervals, rate):
    """Transitions per update for each named cell.

    `simulated_flat` is the netlist the waveform was dumped from (post-repair).
    Repair keeps the instance names of mapped cells, so mapped-stage cells take
    the counts of the same instance.
    """
    scalars, _ = count_transitions(waveform)
    cells = cell_transitions(simulated_flat, scalars)
    missing = [name for name in node_ids if cells.get(name) is None]
    if missing:
        raise ValueError(f"{len(missing)} cell outputs are absent from {waveform}")
    return [cells[name] / intervals / rate for name in node_ids]
