"""Model construction, training and prediction."""

import math
import random
import time

import torch
from torch import nn

from . import evaluation
from .features import CONFIG_COLUMNS
from .model import PowerGNN, path_dimension, variant_columns


def make_model(name, data, training, hidden=16, target_parameters=None):
    """Model of one arm whose output scale matches the training families at init.

    With `target_parameters`, a "wide" arm picks the hidden width whose parameter
    count is closest to that target. Returns (model, columns, hidden).
    """
    columns = variant_columns(name)
    types = data.type_width if columns["encoder_types"] else 0
    path_dim = path_dimension(columns, data.type_width)

    def create(width):
        return PowerGNN(types + len(columns["node"]), len(CONFIG_COLUMNS), data.type_width,
                        path_dim=path_dim, hidden=width, readout=columns["readout"],
                        learn_phi=columns["learn_phi"], linear_phi=columns["linear_phi"],
                        ports=data.ports)

    if columns["wide"] and target_parameters:
        hidden = min(range(hidden, 129, 2), key=lambda width: abs(
            sum(p.numel() for p in create(width).parameters()) - target_parameters))
    model = create(hidden)
    if training:
        initial = dict(zip(training, predict(model, data, columns, training)))
        ratio = {i: data.rows[i]["target_W"] / initial[i] for i in training}
        model.energy_scale.fill_(math.exp(evaluation.family_log_mean(data.rows, training, ratio)))
    return model, columns, hidden


def predict(model, data, columns, indices, chunk=8, with_activity=False):
    """Power in watts per observation, including the known update rate.

    With `with_activity`, also each graph's weighted cell-activity log error
    against the label simulation's transition counts.
    """
    model.eval()
    order = sorted(indices, key=lambda i: len(data.x[i]))
    result, errors = {}, {}
    with torch.no_grad():
        for start in range(0, len(order), chunk):
            part = order[start:start + chunk]
            batch = data.batch(part, columns)
            values, activity = model(batch, with_activity=True)
            if with_activity:
                error = evaluation.activity_error(activity, batch["true_activity"], batch["load"],
                                                  batch["graph"], len(part))
                errors.update(zip(part, error.tolist()))
            for i, value in zip(part, values.tolist()):
                result[i] = value * data.observations[i]["rate"]
    if with_activity:
        return [result[i] for i in indices], [errors[i] for i in indices]
    return [result[i] for i in indices]


def train_model(name, data, training, seed, steps=400, batch_size=8, hidden=16, learning_rate=3e-3,
                target_parameters=None, monitor=None, log=None, weight_decay=1e-2, node_weight=1.0):
    """Fixed-budget training; final weights are kept (no checkpoint selection).

    Loss: squared log-power error plus, if the arm uses cell supervision and
    labels exist, `node_weight` times the weighted squared log error of cell
    activity (each graph counted equally). AdamW with 5% warmup, cosine decay
    and gradient clip 5. Batches draw a family, then an observation.
    `monitor` indices are only reported, never used for selection.
    """
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model, columns, hidden = make_model(name, data, training, hidden, target_parameters)
    node_supervised = columns["node_loss"] and data.activity is not None
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    warmup = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(
        (step + 1) / warmup, 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))))
    chunks = evaluation.update_chunks(data.rows, training, rng, steps * batch_size, batch_size)
    history, window = [], []
    started = time.monotonic()
    for step, chunk in enumerate(chunks, 1):
        model.train()
        optimizer.zero_grad()
        batch = data.batch(chunk, columns)
        prediction, activity = model(batch, with_activity=True)
        target = torch.tensor([data.target[i] for i in chunk])
        loss = (torch.log(prediction) - torch.log(target)).square().mean()
        if node_supervised:
            loss = loss + node_weight * evaluation.activity_error(
                activity, batch["true_activity"], batch["load"], batch["graph"], len(chunk),
                power=2).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        schedule.step()
        window.append(loss.item())
        if step % max(1, steps // 5) == 0 or step == steps:
            entry = dict(step=step, train_loss=sum(window) / len(window))
            if monitor:
                cells = data.activity is not None and columns["readout"] != "count"
                values = predict(model, data, columns, monitor, with_activity=cells)
                if cells:
                    values, errors = values
                    entry["monitor_cell_activity_error"] = sum(errors) / len(errors)
                entry["monitor_mean_abs_log_error"] = sum(
                    abs(math.log(v / data.rows[i]["target_W"])) for v, i in zip(values, monitor)
                ) / len(monitor)
            history.append(entry)
            window = []
            if log:
                log(f"{name} seed {seed} {entry} {time.monotonic() - started:.0f}s")
    parameters = sum(p.numel() for p in model.parameters())
    return model, columns, dict(seed=seed, hidden=hidden, parameters=parameters, history=history,
                                node_supervised=node_supervised, seconds=time.monotonic() - started)
