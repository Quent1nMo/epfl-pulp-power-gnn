"""Liberty data: cell Boolean functions, input pin capacitances and NLDM delays.

Only the parts the feature pipeline needs are parsed. Delay tables are read
at one fixed input slew; the pre-placement timing estimate interpolates them
over the output load.
"""

import os
import re
from pathlib import Path

DEFAULT_PATTERN = "asap7sc7p5t_*_RVT_TT_nldm_*.lib"
SLEW_PS = 20.0
TOKEN = re.compile(r"\s*([A-Za-z_][A-Za-z_0-9]*|[01]|[!*&+|^()'])")


def compile_function(text):
    """Translate a Liberty Boolean function into a bit-parallel Python callable.

    Liberty precedence is NOT, XOR, AND (explicit or juxtaposed), OR.
    The callable takes a pin-value mapping and an all-ones mask.
    """
    tokens = TOKEN.findall(text)
    if "".join(tokens) != re.sub(r"\s+", "", text):
        raise ValueError(f"Unsupported Liberty function: {text}")
    position = 0

    def peek():
        return tokens[position] if position < len(tokens) else None

    def take():
        nonlocal position
        position += 1
        return tokens[position - 1]

    def primary():
        token = take()
        if token == "(":
            value = disjunction()
            if take() != ")":
                raise ValueError(f"Unbalanced Liberty function: {text}")
        elif token == "!":
            return f"(M^{primary()})"
        elif token in "01":
            value = "M" if token == "1" else "0"
        elif re.match(r"[A-Za-z_]", token):
            value = f"v[{token!r}]"
        else:
            raise ValueError(f"Unexpected token {token!r} in {text}")
        while peek() == "'":
            take()
            value = f"(M^{value})"
        return value

    def exclusive():
        value = primary()
        while peek() == "^":
            take()
            value = f"({value}^{primary()})"
        return value

    def conjunction():
        value = exclusive()
        while peek() is not None and peek() not in "+|)":
            if peek() in "*&":
                take()
            value = f"({value}&{exclusive()})"
        return value

    def disjunction():
        value = conjunction()
        while peek() is not None and peek() in "+|":
            take()
            value = f"({value}|{conjunction()})"
        return value

    expression = disjunction()
    if position != len(tokens):
        raise ValueError(f"Trailing tokens in Liberty function: {text}")
    return eval("lambda v, M: " + expression)  # noqa: S307 - built from checked tokens


def parse_cells(text):
    """{cell: {"outputs": {pin: function}, "caps": {input pin: fF}}}."""
    cells = {}
    cell = pin = None
    for line in text.splitlines():
        match = re.match(r"\s*cell \((\w+)\) \{", line)
        if match:
            cell = cells.setdefault(match[1], dict(caps={}, outputs={}))
            pin = None
            continue
        match = re.match(r"\s*pin \((\w+)\) \{", line)
        if match:
            pin = match[1]
            continue
        if cell is None or pin is None:
            continue
        match = re.match(r'\s*function : "(.*)";', line)
        if match:
            cell["outputs"][pin] = match[1]
            continue
        match = re.match(r"\s*capacitance : ([0-9.eE+-]+);", line)
        if match:
            cell["caps"][pin] = float(match[1])
    return cells


def interpolate(xs, ys, x):
    """Piecewise-linear lookup with linear extrapolation, clipped at zero."""
    position = 1
    while position < len(xs) - 1 and x > xs[position]:
        position += 1
    x0, x1, y0, y1 = xs[position - 1], xs[position], ys[position - 1], ys[position]
    return max(0.0, y0 + (y1 - y0) * (x - x0) / (x1 - x0))


def parse_delay_tables(text, slew=SLEW_PS):
    """{cell: {input pin: {"cell_rise"|"cell_fall": [(loads, delays at `slew`)]}}}.

    Every conditional arc keeps its own table; `pin_delay` takes the envelope.
    """
    tables = {}
    cell = related = kind = None
    index = {}
    rows = []
    for line in text.splitlines():
        match = re.match(r"\s*cell \((\w+)\) \{", line)
        if match:
            cell = tables.setdefault(match[1], {})
            related = kind = None
            continue
        if cell is None:
            continue
        match = re.match(r'\s*related_pin : "(\w+)";', line)
        if match:
            related = match[1]
            continue
        match = re.match(r"\s*(cell_rise|cell_fall) \(", line)
        if match:
            kind, index, rows = match[1], {}, []
            continue
        if kind is None:
            continue
        match = re.match(r'\s*index_([12]) \("([^"]*)"\);', line)
        if match:
            index[match[1]] = [float(v) for v in match[2].split(",")]
        elif re.match(r"\s*\);", line):
            slews, loads = index["1"], index["2"]
            if slew in slews:
                delays = rows[slews.index(slew)]
            else:
                delays = [interpolate(slews, [row[i] for row in rows], slew) for i in range(len(loads))]
            cell.setdefault(related, {}).setdefault(kind, []).append((loads, delays))
            kind = None
        elif '"' in line:
            rows.append([float(v) for v in re.search(r'"([^"]*)"', line)[1].split(",")])
    return tables


class Library:
    """Cell functions, pin capacitances and delay tables of one corner.

    `cells` maps a cell type to {"outputs": {pin: function}, "caps": {pin: fF}}.
    `tables` maps a cell type to its delay tables (see `parse_delay_tables`).
    """

    def __init__(self, cells, tables=None, files=()):
        self.cells = cells
        self.tables = tables or {}
        self.files = [str(path) for path in files]

    @classmethod
    def from_directory(cls, directory=None, pattern=DEFAULT_PATTERN, slew=SLEW_PS):
        """Merge every matching .lib file in name order (later files win)."""
        directory = directory or os.environ.get("POWERGNN_LIBERTY_DIR")
        if not directory:
            raise FileNotFoundError("Give a Liberty directory or set POWERGNN_LIBERTY_DIR")
        files = sorted(Path(directory).glob(pattern))
        if not files:
            raise FileNotFoundError(f"No Liberty files match {pattern} in {directory}")
        cells, tables = {}, {}
        for path in files:
            text = path.read_text()
            cells.update(parse_cells(text))
            tables.update(parse_delay_tables(text, slew))
        return cls(cells, tables, files)

    def types(self):
        return sorted(self.cells)

    def output_pin(self, kind):
        """The single output pin of a cell type."""
        (pin, _), = self.cells[kind]["outputs"].items()
        return pin

    def pin_delay(self, kind, pin, load):
        """(rise_ps, fall_ps) envelope over the conditional arcs of one input pin."""
        arcs = self.tables.get(kind, {}).get(pin, {})
        return tuple(max((interpolate(loads, delays, load) for loads, delays in arcs.get(name, ())),
                         default=0.0) for name in ("cell_rise", "cell_fall"))


_CACHE = {}


def load_library(directory=None, pattern=DEFAULT_PATTERN):
    """Cached `Library.from_directory`."""
    key = (str(directory or os.environ.get("POWERGNN_LIBERTY_DIR")), pattern)
    if key not in _CACHE:
        _CACHE[key] = Library.from_directory(directory, pattern)
    return _CACHE[key]
