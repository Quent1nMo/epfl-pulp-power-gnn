"""Dataset protocol: RTL families, label contract, topology fingerprints, file layout.

Dataset layout read by `powergnn build` and `powergnn labels`:

    <dataset>/manifest.json        {"samples": [row, ...]}
    <dataset>/<artifact>/original.json     mapped netlist (Yosys JSON, module `circuit`)
    <dataset>/<artifact>/tb_sdf.v          stimulus testbench
    <dataset>/<artifact>/simulate.log      settled outputs (optional output check)
    <dataset>/<artifact>/graph.json        post-repair timing graph (stage "repaired")
    <dataset>/<artifact>/repaired.json     post-repair netlist (stage "repaired", labels)
    <dataset>/<artifact>/sdf_clean.vcd.gz  delayed waveform (cell labels)

A row needs: artifact, design, target_W, power_components (internal_W,
switching_W), recipe_id, delay_target_ps, and for held workloads profile,
updates and intervals. Files may also live in a source artifact named by
input_source_dataset / input_source_artifact / physical_source (sibling
folders of the dataset), which is how the original project shares netlists
between workload variants.
"""

import collections
import hashlib
import json
import math
from pathlib import Path


def assign_families(rows, registry):
    """Attach family_id from a {design: family} registry; unknown designs are an error."""
    result = []
    for row in rows:
        if row["design"] not in registry:
            raise ValueError(f"Register source RTL family before use: {row['design']}")
        family = registry[row["design"]]
        if row.get("family_id", family) != family:
            raise ValueError("Existing family identity conflicts with registry")
        result.append(dict(row, family_id=family))
    return result


def validate_labels(rows):
    """Labels are positive and equal internal_W + switching_W."""
    for row in rows:
        power = row["power_components"]
        if not math.isfinite(row["target_W"]) or row["target_W"] <= 0:
            raise ValueError("Invalid dynamic-power label")
        if not math.isclose(row["target_W"], power["internal_W"] + power["switching_W"],
                            rel_tol=1e-12, abs_tol=1e-18):
            raise ValueError("Label does not match the dynamic-power contract")


def topology_hash(flat):
    """Port-rooted connectivity fingerprint of a netlist.

    Renaming observable cells does not change it; port names do. It is a
    conservative deduplication key, not a graph-isomorphism test.
    """
    cells = flat["cells"]
    primary, drivers = {}, {}
    for name, port in sorted(flat["ports"].items()):
        if port["direction"] == "input":
            for index, bit in enumerate(port["bits"]):
                primary[bit] = ["input", name, index]
    for name, cell in cells.items():
        for pin, bits in cell["connections"].items():
            if cell["port_directions"][pin] == "output":
                for index, bit in enumerate(bits):
                    if bit in drivers:
                        raise ValueError("Multiple drivers in topology")
                    drivers[bit] = (name, pin, index)
    assigned, pending, records = {}, [], []

    def node_id(name):
        if name not in assigned:
            assigned[name] = len(pending)
            pending.append(name)
        return assigned[name]

    def signal(bit):
        if isinstance(bit, str):
            return ["constant", bit]
        if bit in primary:
            return primary[bit]
        name, pin, index = drivers[bit]
        return ["cell", node_id(name), pin, index]

    outputs = [[name, [signal(bit) for bit in port["bits"]]]
               for name, port in sorted(flat["ports"].items()) if port["direction"] == "output"]

    def visit_pending():
        while len(records) < len(pending):
            cell = cells[pending[len(records)]]
            inputs = [[pin, [signal(bit) for bit in bits]]
                      for pin, bits in sorted(cell["connections"].items())
                      if cell["port_directions"][pin] == "input"]
            records.append([cell["type"], cell.get("parameters", {}), inputs])

    visit_pending()
    for name in sorted(cells):
        node_id(name)
        visit_pending()
    payload = json.dumps([outputs, records], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def family_summary(rows):
    counts = collections.Counter(row["family_id"] for row in rows)
    return dict(families=len(counts), observations=len(rows), per_family=dict(sorted(counts.items())))


def locate(dataset, row, *names):
    """Path of the first of `names` found for an observation, or None."""
    dataset = Path(dataset)
    runs = dataset.parents[1] if dataset.name in ("development", "final_holdout") else dataset.parent
    folders = [dataset / row["artifact"], dataset.parent / row["artifact"]]
    for key in ("input_source_dataset", "source_dataset"):
        if row.get(key) and row.get("input_source_artifact"):
            folders.append(runs / row[key] / row["input_source_artifact"])
    if row.get("physical_source"):
        folders.append(runs / row["physical_source"])
    for folder in folders:
        for name in names:
            if (folder / name).exists():
                return folder / name
    return None
