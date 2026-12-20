"""Mapped netlists for EPFL and PULP combinational benchmarks with Yosys/ABC.

Every design is first normalized to a flat module named `circuit`, then mapped
to the standard-cell library with one of 16 ABC recipes and a delay target.
Recipe and delay target are model inputs (configuration features).
Requires `yosys` (with the `slang` plugin for SystemVerilog PULP sources).
"""

import json
import re
import subprocess
from pathlib import Path

RECIPES = [
    "strash",
    "strash;balance",
    "strash;rewrite",
    "strash;rewrite -z",
    "strash;refactor",
    "strash;refactor -z",
    "strash;balance;rewrite;refactor;balance",
    "strash;resub",
    "strash;resub -K 8",
    "strash;rewrite;rewrite -z;balance",
    "strash;balance;refactor -z;rewrite -z;balance",
    "strash;resub -K 12;rewrite;balance",
    "strash;dc2",
    "strash;dch;balance",
    "strash;rewrite;refactor;rewrite;balance",
    "strash;balance;dc2",
]
# ASAP7 cells with C1/C2 pins that the pinned Yosys/ABC build mapped to invalid port names.
EXCLUDED_CELLS = [
    "AO222x2_ASAP7_75t_R", "AOI222xp33_ASAP7_75t_R", "OA222x2_ASAP7_75t_R",
    "OAI222xp33_ASAP7_75t_R", "OAI311xp33_ASAP7_75t_R",
]


def run(command, folder, name, timeout=600):
    """Run a tool in `folder`, keep its log, fail on a nonzero exit or ERROR line."""
    log = Path(folder) / f"{name}.log"
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=folder, stdout=stream, stderr=subprocess.STDOUT,
                                timeout=timeout)
    text = log.read_text()
    if result.returncode or re.search(r"(?mi)^\s*(ERROR|FATAL)\b", text):
        raise RuntimeError(f"{name} failed\n{text[-3000:]}")


def normalize_epfl(source, folder, yosys="yosys"):
    """EPFL Verilog: rename the top module to `circuit` and its ports to in_/out_<i>.

    Ports are numbered in name order. Writes normalized.v / normalized.json.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    script = f"read_verilog {Path(source).resolve()}\nhierarchy -auto-top -check\nwrite_json original.json\n"
    (folder / "inspect.ys").write_text(script)
    run([yosys, "-s", "inspect.ys"], folder, "inspect")
    modules = json.loads((folder / "original.json").read_text())["modules"]
    top = next(name for name, module in modules.items()
               if int(module.get("attributes", {}).get("top", "0"), 2))
    renames = [f'rename \\{name} {"in" if port["direction"] == "input" else "out"}_{i}'
               for i, (name, port) in enumerate(sorted(modules[top]["ports"].items()))]
    script += (f"cd {top}\n" + "\n".join(renames) + f"\ncd ..\nrename {top} circuit\n"
               "write_json normalized.json\nwrite_verilog -noattr normalized.v\n")
    (folder / "normalize.ys").write_text(script)
    run([yosys, "-s", "normalize.ys"], folder, "normalize")
    return folder / "normalized.v"


def normalize_systemverilog(files, wrapper, folder, include_dirs=(), defines=("COMMON_CELLS_ASSERTS_OFF",),
                            yosys="yosys"):
    """PULP SystemVerilog through yosys-slang; `wrapper` defines module `circuit`.

    Example wrapper for common_cells popcount:
        module circuit (input logic [63:0] data_i, output logic [6:0] count_o);
          cc_popcount #(.InputWidth(64)) u (.data_i(data_i), .popcount_o(count_o));
        endmodule
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "wrapper.sv").write_text(wrapper.rstrip() + "\n")
    options = [f"-I{Path(d).resolve()}" for d in include_dirs] + [f"-D{d}" for d in defines]
    script = "\n".join([
        "read_slang --top circuit " + " ".join(options) + " "
        + " ".join(str(Path(f).resolve()) for f in files) + " wrapper.sv",
        "hierarchy -top circuit -check", "proc", "flatten", "opt", "techmap", "opt_clean -purge",
        "write_verilog -noattr normalized.v", "write_json normalized.json",
    ])
    (folder / "normalize.ys").write_text(script + "\n")
    run([yosys, "-m", "slang", "-s", "normalize.ys"], folder, "normalize")
    return folder / "normalized.v"


def synthesize(normalized, folder, liberty_files, recipe_id, delay_ps, excluded=EXCLUDED_CELLS,
               yosys="yosys"):
    """Map a normalized design with ABC recipe `recipe_id` and delay target `delay_ps`.

    Cells are renamed gate_<n>. Writes flat.json / flat.v and returns the
    Yosys JSON module.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "abc.script").write_text(RECIPES[recipe_id] + ";&get -n;&nf {D};&put\n")
    libraries = [str(Path(p).resolve()) for p in liberty_files]
    script = "\n".join([
        *(f"read_liberty -lib {p}" for p in libraries),
        f"read_verilog {Path(normalized).resolve()}",
        "hierarchy -top circuit -check", "proc", "flatten -noscopeinfo", "opt", "techmap", "opt",
        "abc " + " ".join(f"-liberty {p}" for p in libraries) + " "
        + " ".join(f"-dont_use {c}" for c in excluded) + f" -D {delay_ps} -script {(folder / 'abc.script').resolve()}",
        "clean", "rename -hide c:*", "rename -enumerate -pattern gate_% c:*",
        "check -mapped -assert", "write_json flat.json", "write_verilog -noattr flat.v",
    ])
    (folder / "synth.ys").write_text(script + "\n")
    run([yosys, "-s", "synth.ys"], folder, "synthesis")
    return json.loads((folder / "flat.json").read_text())["modules"]["circuit"]
