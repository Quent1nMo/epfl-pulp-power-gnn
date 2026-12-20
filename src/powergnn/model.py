"""Physics-anchored power model with a HOGA / path-GRU activity interpolation.

    energy_i   = softplus(w) * C_i + softplus(b[type_i])        (fF-equivalent)
    activity_i = low_i^(1 - phi_i) * high_i^phi_i               (phi_i in (0, 1))
    power      = rate * scale * gain(config) * sum_i energy_i * activity_i

C_i is the fanout pin load (+1 fF on primary outputs), low_i the zero-delay
toggles and high_i the timed transition density of cell i. phi_i comes from a
HOGA encoder over hop-aggregated cell features and, in the path arm, a GRU
over two fanin path suffixes. All bracket arms start exactly at phi = 0.5 with
unit energies, which is the closed-form `bracket_geometric_mean` estimate.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .features import (BASE_COLUMNS, EPSILON, PATH_TIMING_COLUMNS, TIMED_COLUMNS,
                       TIMING_COLUMNS, ZD_COLUMNS)
from .third_party.hoga.model import HOGA

SOFTPLUS_ONE = 0.5413248546129181  # softplus(SOFTPLUS_ONE) == 1


def variant(**changes):
    """Flags of one model arm; the default is HOGA with the timing bracket."""
    return dict(dict(hops=True, timing_summaries=True, timed_bracket=True, path=False,
                     zero_delay=True, wide=False, learn_phi=True, node_loss=True,
                     encoder_types=False, linear_phi=False), **changes)


VARIANTS = {
    # per-type energy table only; interpolation fixed at the geometric mean
    "energy_table": variant(hops=False, learn_phi=False, node_loss=False),
    # interpolation is a logistic-linear function of each cell's own features
    "linear_bracket": variant(hops=False, linear_phi=True),
    # interpolation from each cell's own features (no neighbourhood)
    "cells_bracket": variant(hops=False),
    "hoga_bracket": variant(),
    "hoga_path_bracket": variant(path=True),
    # parameter-matched control for the path arm
    "hoga_bracket_wide": variant(wide=True),
    # cell-type one-hot also visible to the interpolation encoder
    "hoga_bracket_types": variant(encoder_types=True),
    "hoga_path_bracket_types": variant(path=True, encoder_types=True),
    # graph-level power supervision only
    "hoga_bracket_graph_only": variant(node_loss=False),
    # no timing input: zero-delay activity plus a learned additive term
    "hoga_no_timing": variant(timing_summaries=False, timed_bracket=False),
    # no activity input and a per-cell count readout
    "hoga_path_count": variant(timed_bracket=False, path=True, zero_delay=False,
                               node_loss=False, encoder_types=True),
}


def variant_columns(name):
    """Flags of one arm plus its feature columns (indices into Dataset.x)."""
    flags = VARIANTS[name]
    groups, start = {}, 0
    for group, width in (("base", len(BASE_COLUMNS)), ("zero", len(ZD_COLUMNS)),
                         ("timing", len(TIMING_COLUMNS)), ("timed", len(TIMED_COLUMNS))):
        groups[group] = list(range(start, start + width))
        start += width
    token = groups["base"] + (groups["zero"] if flags["zero_delay"] else [])
    token = token + (groups["timed"] if flags["timed_bracket"] else [])
    node = token + (groups["timing"] if flags["timing_summaries"] else [])
    readout = "bracket" if flags["timed_bracket"] else "additive" if flags["zero_delay"] else "count"
    return dict(flags, token=token, node=node, readout=readout)


def path_dimension(columns, type_width):
    types = type_width if columns["encoder_types"] else 0
    return types + len(columns["token"]) + len(PATH_TIMING_COLUMNS) if columns["path"] else 0


class PowerGNN(nn.Module):
    """Cell energy times a learned interpolation of two activity estimates.

    readout "bracket": activity = low^(1-phi) * high^phi (see module docstring).
    readout "additive": activity = zero-delay toggles + learned non-negative term.
    readout "count": one learned positive term per cell from an encoder that
    also sees the cell-type one-hot (no activity anchor).
    With `ports`, three extra energies model the buffers that the physical flow
    puts on every port bit: input-buffer load multiplier, input-buffer energy
    and output-buffer energy.
    """

    def __init__(self, node_dim, config_dim, type_width, path_dim=0, hidden=16,
                 readout="bracket", learn_phi=True, attention_variant="key_hop",
                 normalization="layer", linear_phi=False, ports=False):
        super().__init__()
        if readout not in ("bracket", "additive", "count"):
            raise ValueError("Unknown readout")
        self.readout = readout
        self.port_terms = nn.Parameter(torch.zeros(3)) if ports and readout != "count" else None
        self.encoder = self.path_encoder = self.head = self.linear = None
        if linear_phi:
            self.linear = nn.Linear(node_dim, 1)
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)
        elif learn_phi or readout != "bracket":
            self.encoder = HOGA(in_channels=node_dim, hidden_channels=hidden, out_channels=1,
                                num_layers=1, dropout=0.0, num_hops=4, heads=2, attn_dropout=0.0,
                                attn_type="vanilla", use_bias=True)
            if attention_variant == "key_hop":
                # upstream scores are [node, query hop, key hop, head]; normalize over keys
                for attention in self.encoder.trans:
                    attention.softmax = nn.Softmax(dim=2)
            elif attention_variant != "upstream":
                raise ValueError("Unknown attention variant")
            for index in (1, 2, 3):
                self.encoder.linear[index] = nn.Identity()
            if normalization == "layer":
                # graph sizes span 26 to 11k cells; avoid batch statistics
                self.encoder.bn = nn.LayerNorm(hidden)
            elif normalization != "batch":
                raise ValueError("Unknown normalization")
            if path_dim:
                self.path_encoder = nn.GRU(path_dim, hidden, batch_first=True)
            self.head = nn.Sequential(
                nn.Linear(hidden * (3 if path_dim else 1), hidden), nn.ReLU(), nn.Linear(hidden, 1))
            if readout != "count":
                nn.init.zeros_(self.head[-1].weight)
                nn.init.zeros_(self.head[-1].bias)
        if readout != "count":
            self.type_energy = nn.Embedding(type_width, 1)
            nn.init.zeros_(self.type_energy.weight)
            self.load_gain = nn.Parameter(torch.zeros(()))
        self.config_gain = nn.Sequential(nn.Linear(config_dim, 8), nn.Tanh(), nn.Linear(8, 1))
        nn.init.zeros_(self.config_gain[-1].weight)
        nn.init.zeros_(self.config_gain[-1].bias)
        self.register_buffer("energy_scale", torch.tensor(1.0))

    def cell_terms(self, batch):
        """Per-cell (energy coefficient, effective activity)."""
        output = None
        if self.linear is not None:
            output = self.linear(batch["hops"][:, 0]).squeeze(-1)
        if self.encoder is not None:
            embedding = self.encoder(batch["hops"])[0]
            if self.path_encoder is not None:
                tokens = batch["tokens"]
                count, branches, steps, width = tokens.shape
                encoded, _ = self.path_encoder(tokens.reshape(count * branches, steps, width))
                lengths = batch["lengths"].reshape(-1)
                last = encoded[torch.arange(len(lengths)), lengths - 1]
                embedding = torch.cat((embedding, last.reshape(count, -1)), dim=1)
            output = self.head(embedding).squeeze(-1)
        if self.readout == "count":
            return F.softplus(output), torch.ones_like(output)
        energy = (F.softplus(SOFTPLUS_ONE + self.load_gain) * batch["load"]
                  + F.softplus(SOFTPLUS_ONE + self.type_energy(batch["kinds"]).squeeze(-1)))
        if self.port_terms is not None:
            # an output buffer switches with the cell that drives the port
            energy = energy + F.softplus(SOFTPLUS_ONE + self.port_terms[2]) * batch["is_output"]
        if self.readout == "additive":
            return energy, batch["tau"] + F.softplus(output - 3)
        low = torch.log(batch["tau"] + EPSILON)
        high = torch.log(batch["upper"] + EPSILON)
        phi = torch.sigmoid(output) if output is not None else 0.5
        return energy, torch.exp(low + phi * (high - low))

    def forward(self, batch, with_activity=False):
        """Predicted power per graph at one input update per interval."""
        energy, activity = self.cell_terms(batch)
        total = torch.zeros(len(batch["config"])).index_add(0, batch["graph"], energy * activity)
        if self.port_terms is not None:
            # input buffers toggle with their primary input and drive its fanout
            total = (total + F.softplus(SOFTPLUS_ONE + self.port_terms[0]) * batch["port"][:, 1]
                     + F.softplus(SOFTPLUS_ONE + self.port_terms[1]) * batch["port"][:, 0])
        gain = torch.exp(self.config_gain(batch["config"]).squeeze(-1).clamp(-8, 8))
        power = total * self.energy_scale * gain
        return (power, activity) if with_activity else power
