"""Feature packages and mini-batches.

A feature package (`features.pt`) holds:
  rows:          one dict per observation (family_id, topology_hash, target_W, ...)
  observations:  tensors from `features.observation`
  types:         cell-type names indexed by observations[i]["kinds"]
`node_activity.pt` next to it optionally holds per-cell transitions per update
from the delayed label simulation (supervision and evaluation only).
"""

import json
from pathlib import Path

import torch
from torch.nn import functional as F


def propagate(x, pairs, weight, hops=3):
    """Hop features [cells, hops + 1, width] with D^-1/2 A D^-1/2 of the undirected graph."""
    source, target = pairs
    features = [x]
    current = x
    for _ in range(hops):
        current = torch.zeros_like(current).index_add(0, target, current[source] * weight[:, None])
        features.append(current)
    return torch.stack(features, dim=1)


def load_package(folder, allow_reserved=False):
    """Read features.pt (+ node_activity.pt) and refuse reserved families.

    Reserved families come from schema.json ("reserved_families") or, for
    packages from the original project, method_config.json.
    """
    folder = Path(folder)
    package = torch.load(folder / "features.pt", weights_only=False)
    reserved = set()
    if (folder / "schema.json").exists():
        reserved |= set(json.loads((folder / "schema.json").read_text()).get("reserved_families", []))
    if (folder / "method_config.json").exists():
        method = json.loads((folder / "method_config.json").read_text())
        reserved |= set(method.get("evaluation", {}).get("final_test_families", []))
    if not allow_reserved and any(row["family_id"] in reserved for row in package["rows"]):
        raise ValueError("Reserved final families require an explicit final evaluation")
    labels = folder / "node_activity.pt"
    if labels.exists():
        package["node_activity"] = torch.load(labels, weights_only=False)
        if [len(v) for v in package["node_activity"]] != [len(o["tau"]) for o in package["observations"]]:
            raise ValueError("Node activity labels do not match the feature package")
    return package


class Dataset:
    """Observations with a cell-type vocabulary fitted on training indices.

    Types unseen in training share one extra "unknown" column. A stored
    vocabulary reproduces the columns of saved models.
    """

    def __init__(self, package, training, vocabulary=None):
        self.rows = package["rows"]
        self.observations = package["observations"]
        self.types = package["types"]
        if vocabulary is None:
            seen = sorted({int(k) for i in training for k in self.observations[i]["kinds"].unique()})
            vocabulary = {self.types[k]: column for column, k in enumerate(seen)}
        self.vocabulary = vocabulary
        self.type_width = len(vocabulary) + 1
        lookup = torch.full((len(self.types),), len(vocabulary), dtype=torch.long)
        for name, column in vocabulary.items():
            if name in self.types:
                lookup[self.types.index(name)] = column
        self.x, self.kinds = [], []
        for obs in self.observations:
            self.kinds.append(lookup[obs["kinds"].long()])
            self.x.append(torch.cat((obs["base"], obs["zero"], obs["timing"], obs["timed"]), dim=1))
        # labels per update: the prediction is multiplied by the known update rate
        self.target = [row["target_W"] / obs["rate"] for row, obs in zip(self.rows, self.observations)]
        self.activity = package.get("node_activity")
        self.ports = "port" in self.observations[0]

    def batch(self, indices, columns):
        """Disjoint union of several graphs for one forward pass."""
        hops, graphs, tokens, lengths = [], [], [], []
        for position, i in enumerate(indices):
            obs, x = self.observations[i], self.x[i]
            node, token = x[:, columns["node"]], x[:, columns["token"]]
            if columns["encoder_types"]:
                onehot = F.one_hot(self.kinds[i], self.type_width).float()
                node, token = torch.cat((onehot, node), dim=1), torch.cat((onehot, token), dim=1)
            features = propagate(node, obs["hop_pairs"], obs["hop_weight"])
            if not columns["hops"]:
                features[:, 1:] = 0
            hops.append(features)
            graphs.append(torch.full((len(x),), position, dtype=torch.long))
            if columns["path"]:
                tokens.append(torch.cat((token[obs["path_index"].long()], obs["path_timing"]), dim=-1))
                lengths.append(obs["path_lengths"])
        batch = dict(hops=torch.cat(hops), graph=torch.cat(graphs),
                     kinds=torch.cat([self.kinds[i] for i in indices]),
                     config=torch.stack([self.observations[i]["config"] for i in indices]))
        for key in ("tau", "upper", "load"):
            batch[key] = torch.cat([self.observations[i][key] for i in indices])
        if self.activity is not None:
            batch["true_activity"] = torch.cat([self.activity[i] for i in indices])
        if self.ports:
            batch["port"] = torch.stack([self.observations[i]["port"] for i in indices])
            batch["is_output"] = torch.cat([self.observations[i]["zero"][:, 3] for i in indices])
        if columns["path"]:
            batch.update(tokens=torch.cat(tokens), lengths=torch.cat(lengths))
        return batch
