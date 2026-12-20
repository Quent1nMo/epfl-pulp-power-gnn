"""Command line: build features, extract cell labels, cross-validate, train, predict.

    powergnn build   --dataset D --out F [--stage mapped|repaired]
    powergnn labels  --features F [--workers 6]
    powergnn cv      --features F --fold k [--variants ...]
    powergnn report  --features F [--tag cv]
    powergnn train   --features F [--variant hoga_path_bracket]
    powergnn predict --features F [--models F/final] [--out predictions.csv]
"""

import argparse
import csv
import json
import math
import multiprocessing
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from . import __version__, data as datamod, evaluation, features, labels as labelmod, netlist, protocol
from .liberty import DEFAULT_PATTERN, load_library
from .model import VARIANTS
from .training import make_model, predict, train_model

DEFAULT_REGISTRY = Path(__file__).with_name("families.json")
BASELINES = ("cell_count", "zero_delay_switch_energy", "timed_density_switch_energy",
             "bracket_geometric_mean", "bracket_with_port_buffers")


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=1) + "\n")


def _registry(path):
    registry = json.loads(Path(path).read_text())
    return registry["family_registry"], registry.get("reserved_families", [])


def _source(dataset, row, *names):
    path = protocol.locate(dataset, row, *names)
    if path is None:
        raise FileNotFoundError(f"No {' or '.join(names)} for {row['artifact']}")
    return path


def command_build(args):
    dataset = Path(args.dataset)
    manifest = json.loads((dataset / "manifest.json").read_text())
    registry, reserved = _registry(args.registry)
    rows = protocol.assign_families(manifest["samples"], registry)
    protocol.validate_labels(rows)
    if not args.include_reserved:
        rows = [row for row in rows if row["family_id"] not in reserved]
    if args.limit:
        rows = rows[:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    library = load_library(args.liberty_dir, args.liberty_pattern)
    types = library.types()
    type_index = {name: i for i, name in enumerate(types)}
    observations, started = [], time.monotonic()
    for number, row in enumerate(rows):
        if row.get("formal_equivalence", "passed") != "passed":
            raise ValueError(f"Unvalidated netlist: {row['artifact']}")
        testbench = _source(dataset, row, "tb_sdf.v").read_text()
        log = protocol.locate(dataset, row, "simulate.log")
        log_text = log.read_text() if log and not args.skip_output_check else None
        if args.stage == "mapped":
            flat = netlist.load_module(_source(dataset, row, "original.json"))
            expected = row.get("repair", {}).get("original", {}).get("cells") \
                if isinstance(row.get("repair"), dict) else None
            if expected is not None and expected != len(flat["cells"]):
                raise ValueError(f"Mapped netlist of {row['artifact']} has an unexpected cell count")
            graph = netlist.mapped_graph(flat, library)
        else:
            flat = netlist.load_module(_source(dataset, row, "repaired.json"))
            graph = json.loads(_source(dataset, row, "graph.json").read_text())
        observations.append(features.observation(flat, graph, testbench, row, library, type_index,
                                                 args.stage, log_text))
        if number % 25 == 0:
            print(number, row["artifact"], f"{time.monotonic() - started:.0f}s", flush=True)
    keep = ("design", "artifact", "family_id", "topology_hash", "target_W", "power_components",
            "profile", "workload_id", "recipe_id", "delay_target_ps", "nodes", "updates", "intervals")
    slim = [{key: row[key] for key in keep if key in row} for row in rows]
    torch.save(dict(rows=slim, observations=observations, types=types), out / "features.pt")
    checks = [dict(artifact=row["artifact"], **obs["check"]) for row, obs in zip(rows, observations)]
    _json(out / "schema.json", dict(
        powergnn_version=__version__, dataset=str(dataset.resolve()), input_stage=args.stage,
        timing_model=netlist.TIMING_MODEL if args.stage == "mapped" else "post-repair graph.json",
        liberty_files=library.files, observations=len(rows),
        families=protocol.family_summary(rows), reserved_families=reserved,
        base_columns=features.BASE_COLUMNS, zero_delay_columns=features.ZD_COLUMNS,
        timing_columns=features.TIMING_COLUMNS, timed_columns=features.TIMED_COLUMNS,
        config_columns=features.CONFIG_COLUMNS, path_timing_columns=features.PATH_TIMING_COLUMNS,
        path_max_steps=features.MAX_STEPS, activity_epsilon=features.EPSILON,
        target="internal_W + switching_W",
        created=datetime.now(timezone.utc).isoformat(timespec="seconds")))
    _json(out / "feature_checks.json", dict(
        observations=len(checks),
        verified_output_values=sum(c["verified_output_values"] for c in checks),
        unknown_constants=sum(c["unknown_constants"] for c in checks),
        truncated_path_fraction=sum(c["truncated_paths"] for c in checks) / (2 * sum(c["nodes"] for c in checks)),
        per_observation=checks))
    print("features written to", out, flush=True)


def _label_job(job):
    dataset, row, node_ids = job
    flat = netlist.load_module(_source(dataset, row, "repaired.json"))
    waveform = _source(dataset, row, "sdf_clean.vcd.gz", "sdf_clean.vcd")
    rate = features.update_rate(row)
    values = labelmod.cell_labels(flat, waveform, node_ids, row.get("intervals", row.get("settled_vectors")), rate)
    return values, str(waveform)


def command_labels(args):
    folder = Path(args.features)
    package = torch.load(folder / "features.pt", weights_only=False)
    schema = json.loads((folder / "schema.json").read_text())
    dataset = Path(args.dataset or schema["dataset"])
    manifest = {row["artifact"]: row for row in json.loads((dataset / "manifest.json").read_text())["samples"]}
    jobs = [(dataset, manifest[row["artifact"]], obs["node_ids"])
            for row, obs in zip(package["rows"], package["observations"])]
    values, checks = [], []
    with multiprocessing.Pool(args.workers) as pool:
        for number, (counts, waveform) in enumerate(pool.imap(_label_job, jobs, chunksize=1)):
            obs = package["observations"][number]
            truth = torch.tensor(counts, dtype=torch.float32)
            values.append(truth)
            checks.append(dict(
                artifact=package["rows"][number]["artifact"], waveform=waveform,
                below_zero_delay_fraction=float((truth < obs["tau"] - 0.02).float().mean()),
                above_timed_density_fraction=float((truth > obs["upper"] * 1.05 + 0.02).float().mean())))
            if number % 25 == 0:
                print(number, checks[-1]["artifact"], flush=True)
    torch.save(values, folder / "node_activity.pt")
    _json(folder / "node_activity_checks.json", dict(
        observations=len(checks), cells=sum(len(v) for v in values),
        provenance="delayed-simulation transitions per update; supervision and evaluation only",
        mean_below_zero_delay_fraction=sum(c["below_zero_delay_fraction"] for c in checks) / len(checks),
        mean_above_timed_density_fraction=sum(c["above_timed_density_fraction"] for c in checks) / len(checks),
        per_observation=checks))
    print("labels written to", folder / "node_activity.pt", flush=True)


def _training_options(parser, steps=400):
    parser.add_argument("--features", required=True, help="Folder with features.pt")
    parser.add_argument("--steps", type=int, default=steps)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--node-weight", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[433, 434, 435])


def command_cv(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    folder = Path(args.features)
    package = datamod.load_package(folder)
    rows = package["rows"]
    held, training = evaluation.split(rows, args.fold, args.folds)
    data = datamod.Dataset(package, training)
    out = folder / args.tag
    out.mkdir(exist_ok=True)
    log_file = (out / f"fold{args.fold}.log").open("a")

    def log(text):
        print(f"fold {args.fold} {text}", flush=True)
        log_file.write(text + "\n")
        log_file.flush()

    result = dict(
        fold=args.fold, folds=args.folds, held_out_families=sorted({rows[i]["family_id"] for i in held}),
        training_observations=len(training), held_out_observations=len(held), held_out_indices=held,
        held_out_rows=[{k: rows[i].get(k) for k in ("artifact", "family_id", "design", "profile", "target_W")}
                       for i in held],
        steps=args.steps, batch_size=args.batch_size, hidden=args.hidden,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay, node_weight=args.node_weight,
        seeds=args.seeds, vocabulary_size=data.type_width - 1, models={}, baselines={})
    for name, values in evaluation.baseline_predictions(data, training).items():
        result["baselines"][name] = dict(
            predictions_W=[values[i] for i in held],
            training=evaluation.metrics([rows[i] for i in training], [values[i] for i in training]),
            held_out=evaluation.metrics([rows[i] for i in held], [values[i] for i in held]))
    if data.activity is not None:
        result["reference_cell_activity"] = evaluation.reference_activity_errors(data, held)
    reference, _, _ = make_model("hoga_path_bracket", data, training, args.hidden)
    path_parameters = sum(p.numel() for p in reference.parameters())
    cells = data.activity is not None
    for name in args.variants:
        runs = []
        for seed in args.seeds:
            model, columns, info = train_model(
                name, data, training, seed, args.steps, args.batch_size, args.hidden, args.learning_rate,
                path_parameters, monitor=held, log=log, weight_decay=args.weight_decay,
                node_weight=args.node_weight)
            with_cells = cells and columns["readout"] != "count"
            for role, indices in (("held_out", held), ("training", training)):
                values = predict(model, data, columns, indices, with_activity=with_cells)
                if with_cells:
                    values, errors = values
                    info[f"{role}_cell_activity"] = evaluation.family_activity_error(
                        [rows[i] for i in indices], errors)
                if role == "held_out":
                    info["predictions_W"] = values
                info[role] = evaluation.metrics([rows[i] for i in indices], values)
            runs.append(info)
            log(f"{name} seed {seed} held-out factor {info['held_out']['family_macro_typical_factor']:.3f} "
                f"train factor {info['training']['family_macro_typical_factor']:.3f} params {info['parameters']}")
        ensemble = [math.exp(sum(math.log(run["predictions_W"][k]) for run in runs) / len(runs))
                    for k in range(len(held))]
        result["models"][name] = dict(seeds=runs, ensemble_predictions_W=ensemble,
                                      ensemble_held_out=evaluation.metrics([rows[i] for i in held], ensemble))
        _json(out / f"fold{args.fold}.json", result)
    log("complete")


def command_report(args):
    """Family-macro held-out factor over all folds: per family, every family held out once."""
    folder = Path(args.features) / args.tag
    folds = [json.loads(path.read_text()) for path in sorted(folder.glob("fold*.json"))]
    if not folds:
        raise FileNotFoundError(f"No fold results in {folder}")
    rows, estimates = [], {}
    for fold in folds:
        rows += fold["held_out_rows"]
        for name, result in fold["baselines"].items():
            estimates.setdefault(("baseline", name), []).extend(result["predictions_W"])
        for name, result in fold["models"].items():
            for run in result["seeds"]:
                estimates.setdefault((name, run["seed"]), []).extend(run["predictions_W"])
            estimates.setdefault((name, "ensemble"), []).extend(result["ensemble_predictions_W"])
    lines = [f"Folds: {len(folds)}, held-out observations: {len(rows)}, "
             f"families: {len({r['family_id'] for r in rows})}", "",
             "| Estimator | Seed | Typical factor | Within 25% | Worst family |", "|---|---|---:|---:|---|"]
    summary = {}
    for (name, seed), values in estimates.items():
        if len(values) != len(rows):
            continue  # not run in every fold
        scores = evaluation.metrics(rows, values)
        worst = max(scores["per_family"].items(), key=lambda item: item[1]["mean_abs_log_error"])
        summary[f"{name}/{seed}"] = {k: v for k, v in scores.items() if k != "per_family"}
        summary[f"{name}/{seed}"]["per_family_factor"] = {
            f: math.exp(v["mean_abs_log_error"]) for f, v in scores["per_family"].items()}
        lines.append(f"| {name} | {seed} | {scores['family_macro_typical_factor']:.3f} | "
                     f"{scores['fraction_within_25_percent']:.2f} | {worst[0]} "
                     f"({math.exp(worst[1]['mean_abs_log_error']):.2f}) |")
    _json(folder / "summary.json", summary)
    (folder / "summary_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def command_train(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    folder = Path(args.features)
    package = datamod.load_package(folder)
    rows = package["rows"]
    training = list(range(len(rows)))
    data = datamod.Dataset(package, training)
    out = folder / args.tag
    out.mkdir(exist_ok=True)
    summary = dict(variant=args.variant, steps=args.steps, batch_size=args.batch_size, hidden=args.hidden,
                   learning_rate=args.learning_rate, weight_decay=args.weight_decay,
                   node_weight=args.node_weight, ports=data.ports, seeds=[],
                   training_observations=len(training), vocabulary=data.vocabulary)
    for seed in args.seeds:
        model, columns, info = train_model(
            args.variant, data, training, seed, args.steps, args.batch_size, args.hidden,
            args.learning_rate, log=lambda text: print(text, flush=True),
            weight_decay=args.weight_decay, node_weight=args.node_weight)
        info["training"] = evaluation.metrics(rows, predict(model, data, columns, training))
        torch.save(model.state_dict(), out / f"{args.variant}_{seed}.pt")
        summary["seeds"].append(info)
        _json(out / "final_models.json", summary)
    print("models saved to", out, flush=True)


def command_predict(args):
    torch.set_num_threads(args.threads)
    folder = Path(args.features)
    models = Path(args.models) if args.models else folder / "final"
    final = json.loads((models / "final_models.json").read_text())
    package = datamod.load_package(folder, allow_reserved=args.allow_reserved)
    rows = package["rows"]
    data = datamod.Dataset(package, [], final["vocabulary"])
    indices = list(range(len(rows)))
    variant = final["variant"]
    per_seed = {}
    for info in final["seeds"]:
        model, columns, _ = make_model(variant, data, [], final["hidden"])
        model.load_state_dict(torch.load(models / f"{variant}_{info['seed']}.pt", weights_only=True))
        per_seed[info["seed"]] = predict(model, data, columns, indices)
    ensemble = [math.exp(sum(math.log(v[i]) for v in per_seed.values()) / len(per_seed)) for i in indices]
    out = Path(args.out) if args.out else models / "predictions.csv"
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["artifact", "family_id", "target_W", "ensemble_W", *[f"seed_{s}_W" for s in per_seed]])
        for i, row in enumerate(rows):
            writer.writerow([row["artifact"], row["family_id"], row["target_W"], ensemble[i],
                             *[v[i] for v in per_seed.values()]])
    scores = evaluation.metrics(rows, ensemble)
    report = dict(features=str(folder), models=str(models), observations=len(rows), seeds=list(per_seed),
                  ensemble={k: v for k, v in scores.items() if k != "per_family"},
                  per_family_factor={f: math.exp(v["mean_abs_log_error"]) for f, v in scores["per_family"].items()})
    _json(out.with_suffix(".json"), report)
    print(json.dumps(report, indent=1), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="powergnn", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Feature package from a dataset")
    build.add_argument("--dataset", required=True, help="Folder with manifest.json")
    build.add_argument("--out", required=True, help="New output folder")
    build.add_argument("--stage", choices=features.STAGES, default="mapped")
    build.add_argument("--registry", default=str(DEFAULT_REGISTRY), help="Family registry JSON")
    build.add_argument("--liberty-dir", help="Liberty folder (default: $POWERGNN_LIBERTY_DIR)")
    build.add_argument("--liberty-pattern", default=DEFAULT_PATTERN, help="Liberty file glob")
    build.add_argument("--include-reserved", action="store_true", help="Keep reserved final families")
    build.add_argument("--skip-output-check", action="store_true")
    build.add_argument("--limit", type=int, help="Only the first N observations (smoke tests)")
    labels = commands.add_parser("labels", help="Per-cell transition labels from the waveforms")
    labels.add_argument("--features", required=True)
    labels.add_argument("--dataset", help="Default: the dataset recorded in schema.json")
    labels.add_argument("--workers", type=int, default=6)
    cv = commands.add_parser("cv", help="Train on all families but one fold, evaluate the fold")
    _training_options(cv)
    cv.add_argument("--fold", type=int, required=True)
    cv.add_argument("--folds", type=int, default=5)
    cv.add_argument("--tag", default="cv")
    cv.add_argument("--variants", nargs="+", default=["energy_table", "hoga_bracket", "hoga_path_bracket"],
                    choices=list(VARIANTS))
    report = commands.add_parser("report", help="Summarize cross-validation folds")
    report.add_argument("--features", required=True)
    report.add_argument("--tag", default="cv")
    train = commands.add_parser("train", help="Train deliverable models on all families")
    _training_options(train)
    train.add_argument("--variant", default="hoga_path_bracket", choices=list(VARIANTS))
    train.add_argument("--tag", default="final")
    predict_parser = commands.add_parser("predict", help="Apply trained models to a feature package")
    predict_parser.add_argument("--features", required=True)
    predict_parser.add_argument("--models", help="Folder with final_models.json (default: <features>/final)")
    predict_parser.add_argument("--out", help="CSV path (default: <models>/predictions.csv)")
    predict_parser.add_argument("--allow-reserved", action="store_true",
                                help="Evaluate reserved families (do this once, with frozen models)")
    predict_parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    dict(build=command_build, labels=command_labels, cv=command_cv, report=command_report,
         train=command_train, predict=command_predict)[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
