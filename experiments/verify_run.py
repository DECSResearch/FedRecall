"""Read-only checks for one completed batch scenario."""

import argparse
import ast
import json
import math
from pathlib import Path
import sys


ACC = "Test Accuracy (%)"
BSR = "Backdoor Success Rate (%)"
VALIDATION = ("Fed Validation Accuracy (%)", "KD Validation Accuracy (%)")
ROUND_COSTS = ("planned_client_epochs", "fallback_client_epochs", "planned_steps",
               "abnormal_steps", "numerical_steps")


def _file(root, relative):
    path = root / relative
    if root not in path.resolve().parents or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing, empty or outside run directory: {relative}")
    return path


def _table(book, name):
    if name not in book.sheetnames:
        raise ValueError(f"results.xlsx is missing {name}")
    rows = book[name].iter_rows(values_only=True)
    header = next(rows, ())
    if not header or None in header or len(set(header)) != len(header):
        raise ValueError(f"{name}: invalid headers {header!r}")
    data = [dict(zip(header, values)) for values in rows]
    if not data:
        raise ValueError(f"{name}: empty sheet")
    return data


def _pairs(rows, key, sheet):
    values = {row[key]: row["Value"] for row in rows}
    if None in values or len(values) != len(rows):
        raise ValueError(f"{sheet}: missing or duplicate {key}")
    return values


def _config(rows, expected):
    actual = _pairs(rows, "Parameter", "Config")
    # The training cell fills these two initially empty paths at runtime.
    resolved = dict(expected)
    resolved["model_path"] = Path("models") / f"{expected['dataset']}_model.pth"
    resolved["history_path"] = (Path(expected["history_dir"]) /
                                f"complete_history_r0-r{expected['rounds'] - 1}.pkl")
    for key, value in resolved.items():
        if key not in actual:
            raise ValueError(f"Config: missing {key}")
        recorded = actual[key]
        if isinstance(value, Path):
            # A report may be verified on a different OS from the original run.
            recorded = Path(recorded.replace("\\", "/"))
        if isinstance(value, (dict, list)):
            # pandas writes Python literals, including integer client IDs.
            recorded = ast.literal_eval(recorded)
            if key == "backdoor_config":
                recorded = {str(cid): params for cid, params in recorded.items()}
        if recorded != value or isinstance(recorded, bool) != isinstance(value, bool):
            raise ValueError(f"Config: {key} differs from parameters.json")


def _number(value, where, upper=math.inf):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= upper:
        raise ValueError(f"{where}: invalid value {value!r}")


def _schedule(config):
    rounds = config["rounds"]
    replay = config.get("federaser_specific_rounds")
    if replay is None:
        interval = config.get("unlearn_interval", 1)
        replay = list(range(interval, rounds + 1, interval))
        cap = config.get("federaser_max_rounds", 10)
        if cap and cap > 0:
            replay = replay[:cap]
    else:
        replay = [i + 1 for i in sorted(set(replay))]
    if not replay or replay[0] < 1 or replay[-1] > rounds:
        raise ValueError(f"Invalid replay rounds: {replay}")
    period = config.get("aggregation_interval", config.get("hybrid_aggregation_interval", 5))
    steps = list(range(1, len(replay) + 1))
    fused = [s for s in steps if s % period == 0 or s == len(replay)]
    recovery = config.get("fedrecover_specific_rounds")
    cap = config.get("fedrecover_max_rounds")
    count = rounds if cap is None else min(rounds, cap)
    if recovery is not None:
        count = len(recovery)
    retrain = config.get("retrain_rounds")
    return replay, {
        "Train": range(1, rounds + 1),
        "Retrain": range(1, (rounds if retrain is None else retrain) + 1),
        "FedEraser": [0] + steps,
        "FedRecover": range(1, count + 1),
        "KD": range(1, config["kd_epochs"] + 1),
        "HybridEraser": fused,
        "Hybrid_Alpha": steps,
    }


def _costs(rows, rounds, config):
    budget = _pairs(rows, "Metric", "FedRecover_Cost")
    for key, value in budget.items():
        _number(value, f"FedRecover_Cost.{key}")
    if not budget.get("retrain_steps"):
        raise ValueError("FedRecover_Cost: expected positive retrain_steps")
    retained = config["num_clients"] - len(set(config["unlearn_clients"]))
    for row in rounds:
        if row["Phase"] not in {"warmup", "final", "correction", "estimate"}:
            raise ValueError(f"FedRecover: invalid phase at round {row['Round']}")
        for col in ("Exact clients", "Abnormal estimates", "Numerical fallbacks", *ROUND_COSTS):
            _number(row[col], f"FedRecover round {row['Round']} {col}")
        planned = 0 if row["Phase"] == "estimate" else retained
        fallback = row["Abnormal estimates"] + row["Numerical fallbacks"]
        if (row["Exact clients"] != planned + fallback or row["Exact clients"] > retained
                or row["planned_client_epochs"] != planned * config["fedrecover_epochs"]
                or row["fallback_client_epochs"] != fallback * config["fedrecover_epochs"]):
            raise ValueError(f"FedRecover: inconsistent costs at round {row['Round']}")
    totals = {key: sum(row[key] for row in rounds) for key in ROUND_COSTS}
    totals["fallback_steps"] = totals["abnormal_steps"] + totals["numerical_steps"]
    totals["total_steps"] = totals["planned_steps"] + totals["fallback_steps"]
    totals["retrain_client_epochs"] = len(rounds) * config["epochs"] * retained
    totals["planned_epochs_per_client"] = totals["planned_client_epochs"] / retained
    totals["fallback_epochs_per_client_mean"] = totals["fallback_client_epochs"] / retained
    for name in ("planned", "abnormal", "numerical", "fallback", "total"):
        totals[name + "_ratio"] = totals[name + "_steps"] / budget["retrain_steps"]
    for key, expected in totals.items():
        if key not in budget or not math.isclose(budget[key], expected):
            raise ValueError(f"FedRecover_Cost: missing or inconsistent {key}")


def _workbook(book, config):
    replay, schedule = _schedule(config)
    tables = {name: _table(book, name) for name in (*schedule, "Config", "FedRecover_Cost")}
    _config(tables["Config"], config)
    metrics = {}
    fused = schedule["HybridEraser"]
    for sheet, steps in schedule.items():
        rows = tables[sheet]
        index = "Epoch" if sheet == "KD" else "Round"
        if [row[index] for row in rows] != list(steps):
            raise ValueError(f"{sheet}: expected {index} sequence {list(steps)}")
        for step, row in zip(steps, rows):
            where = f"{sheet} {index} {step}"
            if sheet in ("FedEraser", "HybridEraser", "Hybrid_Alpha"):
                if row["Training Round"] != (replay[step - 1] if step else 0):
                    raise ValueError(f"{where}: wrong Training Round")
            if sheet in ("HybridEraser", "Hybrid_Alpha"):
                _number(row["Alpha"], f"{where} Alpha", 1)
            if sheet == "Hybrid_Alpha":
                if row["Fused"] is not (step in fused):
                    raise ValueError(f"{where}: wrong Fused flag")
                if config.get("use_dynamic_alpha", True) or config.get("accuracy_only_agg"):
                    for col in VALIDATION:
                        _number(row[col], f"{where} {col}", 100)
                continue
            if sheet == "HybridEraser" and row["Alpha"] != tables["Hybrid_Alpha"][step - 1]["Alpha"]:
                raise ValueError(f"{where}: Alpha differs from Hybrid_Alpha")
            if sheet in ("FedEraser", "HybridEraser"):
                _number(row["Test Loss"], f"{where} Test Loss")
            for col in (ACC, BSR):
                _number(row[col], f"{where} {col}", 100)
        if sheet != "Hybrid_Alpha":
            method = "FedRecall" if sheet == "HybridEraser" else sheet
            metrics[method] = {"ACC": rows[-1][ACC], "BSR": rows[-1][BSR]}
    _costs(tables["FedRecover_Cost"], tables["FedRecover"], config)
    return {"metrics": metrics, "rows": {name: len(rows) for name, rows in tables.items()}}


def _models(root, config):
    import torch
    from model import model_init

    dataset = config["dataset"]
    files = {
        "Train": f"models/{dataset}_model.pth",
        "Retrain": "retrained_model_clean_only.pth",
        "FedEraser": f"models/unlearned/federaser_{dataset}.pth",
        "FedRecover": f"models/unlearned/fedrecover_{dataset}.pth",
        "KD": f"models/unlearned/kd_{dataset}.pth",
        "FedRecall": f"models/unlearned/hybrideraser_{dataset}.pth",
    }
    with torch.random.fork_rng(devices=[]):
        model = model_init(config).cpu()
    for name in files.values():
        try:
            state = torch.load(_file(root, name), map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            for key, tensor in model.state_dict().items():
                if state[key].dtype != tensor.dtype or not torch.isfinite(tensor).all().item():
                    raise ValueError(f"invalid dtype or non-finite tensor {key}")
            del state
        except Exception as error:
            raise ValueError(f"{name}: invalid checkpoint: {error}") from error
    return files


def verify(run_dir, config):
    """Check all six methods against the expanded pre-training config. Raise on failure."""
    from openpyxl import load_workbook

    root = Path(run_dir).resolve()
    log_path = _file(root, "run.log")
    expected = json.loads(json.dumps(config, allow_nan=False))
    saved = json.loads(_file(root, "parameters.json").read_text(encoding="utf-8"))
    if saved != expected:
        raise ValueError("parameters.json differs from the requested configuration")
    if expected.get("bn_policy") == "client_average" and expected.get("model_name") == "resnet18":
        log = log_path.read_text(encoding="utf-8", errors="replace")
        replay, schedule = _schedule(expected)
        # Standalone and hybrid each replay the same retained rounds.
        fusions = [line for line in log.splitlines() if line.startswith("[BN] Fused ")]
        if ("[BN] Refreshed" in log or log.count("[BN] Client average:") != 2 * len(replay)
                or fusions != [f"[BN] Fused client and student buffers at step {step}"
                               for step in schedule["HybridEraser"]]):
            raise ValueError("Unexpected BN averaging, refresh or fusion in the run log")
    book = load_workbook(_file(root, "results.xlsx"), read_only=True)
    try:
        report = _workbook(book, expected)
    finally:
        book.close()
    report["models"] = _models(root, expected)
    return report


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    params = json.loads((args.run_dir / "parameters.json").read_text(encoding="utf-8"))
    print(json.dumps(verify(args.run_dir, params), indent=2, allow_nan=False))
