"""Family-grouped evaluation: folds, metrics and closed-form references.

The primary metric is the family-macro mean absolute log error of power,
reported as the typical error factor exp(error): 1.00 is exact, 1.22 a typical
deviation of 22%. Every RTL family (all widths, configurations and workloads of
one source design) lies entirely on one side of a fold.
"""

import collections
import math

import torch

from .features import EPSILON, bracket_reference

ACTIVITY_FLOOR = 1e-2  # transitions per update, floor of the cell-activity log error


def family_log_mean(rows, indices, values):
    """Family-balanced mean of log values (values indexed by observation)."""
    groups = collections.defaultdict(list)
    for i in indices:
        groups[rows[i]["family_id"]].append(math.log(values[i]))
    return sum(sum(v) / len(v) for v in groups.values()) / len(groups)


def fold_assignment(rows, folds):
    """{family: fold}; families sorted by median power and dealt round-robin."""
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["family_id"]].append(row["target_W"])
    ordered = sorted(groups, key=lambda f: (sorted(groups[f])[len(groups[f]) // 2], f))
    return {family: rank % folds for rank, family in enumerate(ordered)}


def split(rows, fold, folds):
    """(held-out indices, training indices); checks topology separation."""
    assignment = fold_assignment(rows, folds)
    held = [i for i, row in enumerate(rows) if assignment[row["family_id"]] == fold]
    training = [i for i, row in enumerate(rows) if assignment[row["family_id"]] != fold]
    key = "topology_hash"
    if all(key in row for row in rows) and (
            {rows[i][key] for i in held} & {rows[i][key] for i in training}):
        raise ValueError("A netlist topology crosses the fold boundary")
    return held, training


def update_chunks(rows, training, rng, updates, interval):
    """Family-balanced sampling: a family uniformly, then one of its observations."""
    families = collections.defaultdict(list)
    for index in training:
        families[rows[index]["family_id"]].append(index)
    names = sorted(families)
    for start in range(0, updates, interval):
        yield [rng.choice(families[rng.choice(names)]) for _ in range(min(interval, updates - start))]


def metrics(rows, predictions):
    """Family-macro and pooled power errors."""
    families = collections.defaultdict(list)
    for row, prediction in zip(rows, predictions):
        families[row["family_id"]].append(
            (math.log(prediction / row["target_W"]), prediction - row["target_W"]))
    per_family = {
        family: dict(observations=len(values),
                     mean_abs_log_error=sum(abs(v[0]) for v in values) / len(values),
                     mean_log_error=sum(v[0] for v in values) / len(values),
                     MAE_uW=sum(abs(v[1]) for v in values) / len(values) * 1e6)
        for family, values in families.items()}
    logs = [abs(v[0]) for values in families.values() for v in values]
    macro = sum(v["mean_abs_log_error"] for v in per_family.values()) / len(per_family)
    return dict(
        family_macro_mean_abs_log_error=macro,
        family_macro_typical_factor=math.exp(macro),
        worst_family_mean_abs_log_error=max(v["mean_abs_log_error"] for v in per_family.values()),
        pooled_median_abs_log_error=sorted(logs)[len(logs) // 2],
        fraction_within_25_percent=sum(v <= math.log(1.25) for v in logs) / len(logs),
        fraction_within_factor_2=sum(v <= math.log(2) for v in logs) / len(logs),
        family_macro_MAE_uW=sum(v["MAE_uW"] for v in per_family.values()) / len(per_family),
        per_family=per_family)


def activity_error(activity, truth, load, graph, count, power=1):
    """Per-graph switched-load-weighted |log error|^power of cell activity.

    Weights (load + 1 fF) * (true transitions + 0.02) follow each cell's share
    of switched energy, so rarely toggling cells do not dominate.
    """
    error = (torch.log(activity + ACTIVITY_FLOOR) - torch.log(truth + ACTIVITY_FLOOR)).abs() ** power
    weight = (load + 1) * (truth + 0.02)
    total = torch.zeros(count).index_add(0, graph, weight)
    return torch.zeros(count).index_add(0, graph, weight * error) / total


def family_activity_error(rows, errors):
    """Family-macro mean of per-graph cell-activity log errors."""
    groups = collections.defaultdict(list)
    for row, error in zip(rows, errors):
        groups[row["family_id"]].append(error)
    per_family = {family: sum(values) / len(values) for family, values in groups.items()}
    return dict(family_macro_cell_mean_abs_log_error=sum(per_family.values()) / len(per_family),
                per_family=per_family)


def reference_activity_errors(data, indices):
    """Cell-activity errors of fixed interpolation coefficients (no learning)."""
    result = {}
    for name, phi in (("zero_delay_toggles", 0.0), ("bracket_geometric_mean", 0.5),
                      ("timed_density", 1.0)):
        errors = []
        for i in indices:
            obs = data.observations[i]
            low, high = torch.log(obs["tau"] + EPSILON), torch.log(obs["upper"] + EPSILON)
            graph = torch.zeros(len(low), dtype=torch.long)
            errors.append(float(activity_error(torch.exp(low + phi * (high - low)), data.activity[i],
                                               obs["load"], graph, 1)))
        result[name] = family_activity_error([data.rows[i] for i in indices], errors)
    return result


def baseline_predictions(data, training):
    """Closed-form references with one constant each, fitted family-balanced in log space."""
    sources = dict(
        cell_count=[float(len(obs["tau"])) for obs in data.observations],
        zero_delay_switch_energy=[float((obs["tau"] * obs["load"]).sum()) for obs in data.observations],
        timed_density_switch_energy=[float((obs["upper"] * obs["load"]).sum()) for obs in data.observations],
        bracket_geometric_mean=[float(bracket_reference(obs).sum()) for obs in data.observations],
    )
    if data.ports:
        # plus one unit-energy buffer per port bit: input buffers toggle with their
        # input and drive its fanout load, output buffers toggle with their driver
        sources["bracket_with_port_buffers"] = [
            float(bracket_reference(obs).sum() + obs["port"][0] + obs["port"][1]
                  + (obs["zero"][:, 3] * torch.sqrt((obs["tau"] + EPSILON) * (obs["upper"] + EPSILON))).sum())
            for obs in data.observations]
    result = {}
    for name, values in sources.items():
        ratio = [target / value for target, value in zip(data.target, values)]
        scale = math.exp(family_log_mean(data.rows, training, ratio))
        result[name] = [scale * value * obs["rate"] for value, obs in zip(values, data.observations)]
    return result
