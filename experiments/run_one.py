"""Run the notebook cells for a scenario prepared by run_queue.py."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time

if __package__:
    from .workspace import CODE, add_paths, resolve_paths, scenarios
else:
    from workspace import CODE, add_paths, resolve_paths, scenarios


def configure_runtime():
    """Set up the parent process before importing PyTorch or notebook modules."""
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("MPLBACKEND", "Agg")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    import torch
    torch.set_num_threads(6)
    if torch.get_num_interop_threads() != 2:
        torch.set_num_interop_threads(2)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def write_json(name, obj):
    dst = Path(name)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with tmp.open("w", encoding="utf-8") as fp:
        json.dump(obj, fp, allow_nan=False, ensure_ascii=False, indent=2)
        fp.flush()
        os.fsync(fp.fileno())
    tmp.replace(dst)


def run_cell(ns, index):
    source = "".join(ns["_cells"][index]["source"])
    if index == 5 and ns["device"].type != "cuda":
        # Keep deterministic algorithms enabled without configuring GPU backends.
        source = "\n".join(line for line in source.splitlines()
                           if not line.startswith(("torch.backends.cuda.", "torch.backends.cudnn.")))
    if index == 15:
        # Persist the inferred threshold and detailed per-client fallback record.
        source = source.replace('    fr_budget = history_fr["budget"]',
                                '    save_fr("fedrecover.json", history_fr)\n    fr_budget = history_fr["budget"]')
    if index in (10, 13, 16):
        # Do label assertions on host before asynchronous device transfers.
        lines = source.splitlines()
        for i, line in enumerate(lines):
            if "x, y = x.to(device), y.to(device)" in line:
                pad = line[:len(line) - len(line.lstrip())]
                lines[i] = (pad + "assert y.dtype == torch.long and 0 <= int(y.min()) and int(y.max()) < classes\n"
                            + pad + "x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)")
            if line.lstrip().startswith(("assert y.dtype ==", "assert y.max().item()")):
                lines[i] = ""
        source = "\n".join(lines)
    exec(compile(source, f"main.ipynb:cell-{index}", "exec"), ns)


def initialize(data_dir, workers, device, *, preflight=False):
    os.environ["FEDRECALL_BATCH"] = "1"
    import torch
    import torchvision
    import sklearn
    ns = {"__name__": "__main__", "device": device, "save_fr": write_json,
          "_cells": json.loads((CODE / "main.ipynb").read_text(encoding="utf-8"))["cells"]}
    for i in (3, 5, 6, 7, 9, 10):
        run_cell(ns, i)
    cfg = ns["config"]
    cfg.update(json.loads(Path("requested.json").read_text(encoding="utf-8"))["config"])
    cfg["backdoor_config"] = {int(k): v for k, v in cfg["backdoor_config"].items()}
    cfg.update(num_workers=workers, data_dir=str(data_dir),
               aggregation_interval=cfg["hybrid_aggregation_interval"], use_dynamic_alpha=True,
               aggregation_alpha=0.5, dynamic_alpha_beta=0.7, dynamic_alpha_window=5, dynamic_alpha_tau=8,
               dynamic_alpha_base_sensitivity=0.6, dynamic_alpha_trend_weight=0.25,
               dynamic_alpha_trend_scale=4.0, dynamic_alpha_smooth=0.8, dynamic_alpha_min=0.05,
               dynamic_alpha_max=0.95, dynamic_alpha_max_step=0.20, dynamic_alpha_gain=1.5,
               dynamic_alpha_bias=0.0)
    ns["classes"] = 47 if cfg["dataset"] == "emnist_balanced" else 10
    assert cfg["seed"] == 42 and cfg["rounds"] == 10 and cfg["unlearn_method"] == "all"
    assert set(cfg["unlearn_clients"]) == set(cfg["backdoor_config"])
    assert len(cfg["unlearn_clients"]) * 5 == cfg["num_clients"]
    assert len(cfg["kd_clean_clients"]) * 5 == cfg["num_clients"]
    assert cfg["fedrecover_warmup_rounds"] > cfg["fedrecover_buffer_size"]
    saved = Path("parameters.json")
    if not preflight and saved.is_file() and json.loads(saved.read_text(encoding="utf-8")) != json.loads(json.dumps(cfg)):
        raise ValueError("Parameter change on resume")
    write_json("parameters.json", cfg)
    print("PARAMETERS", json.dumps(cfg, ensure_ascii=False), flush=True)
    run_cell(ns, 11)
    run_cell(ns, 12)
    use_cuda = device.type == "cuda"
    if not use_cuda:
        for loader in [*ns["train_loaders"], ns["test_loader"], ns["kd_loader"], ns["val_loader"]]:
            if loader is not None:
                loader.pin_memory = False
    write_json("environment.json", {
        "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if use_cuda else None,
        "torchvision": torchvision.__version__,
        "numpy": ns["np"].__version__, "sklearn": sklearn.__version__, "pandas": ns["pd"].__version__,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cublas": os.environ.get("CUBLAS_WORKSPACE_CONFIG") if use_cuda else None,
        "tf32": torch.backends.cuda.matmul.allow_tf32 if use_cuda else None,
        "data_workers": cfg["num_workers"], "intraop": torch.get_num_threads(),
        "interop": torch.get_num_interop_threads(),
        "partition_signature": ns["partition_signature"](ns["partitions"], ns["val_idx"]),
        "client_samples": [len(d) for d in ns["partitions"]], "kd_clients": ns["selected_clean_ids"],
        "kd_samples": len(ns["kd_subset"]), "test_samples": len(ns["test_dataset"]), "val_samples": len(ns["val_subset"]),
    })
    ns["np"].savez_compressed("partitions.npz", validation=ns["val_idx"],
                **{f"client_{i}": d.indices for i, d in enumerate(ns["partitions"])})
    return ns


@contextmanager
def shared_loaders(ns):
    if __package__:
        from .shared_loader import wrap_loaders
    else:
        from shared_loader import wrap_loaders
    loaders = wrap_loaders([*ns["train_loaders"], ns["test_loader"], ns["kd_loader"], ns["val_loader"]])
    ns["train_loaders"] = loaders[:-3]
    ns["test_loader"], ns["kd_loader"], ns["val_loader"] = loaders[-3:]
    try:
        ns["reset_stage"]()
        yield
    finally:
        if ns["num_workers"] > 0:
            loaders[0].close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    parser.add_argument("--scenario", required=True, choices=[job["id"] for job in scenarios()])
    args = parser.parse_args()
    output_dir, data_dir = resolve_paths(args)
    folder = output_dir / "runs" / args.scenario
    if not (folder / "requested.json").is_file():
        parser.error(f"No prepared request in {folder}. Start the run with run_queue.py.")
    os.chdir(folder)
    start = time.monotonic()
    device = configure_runtime()
    ns = initialize(data_dir, args.workers, device)
    with shared_loaders(ns):
        for index, label in [(13, "Train"), (15, "Unlearning"), (16, "Retrain"), (18, "Excel")]:
            print(f"STAGE {label} started after {time.monotonic()-start:.2f}s", flush=True)
            run_cell(ns, index)
            if index == 13:
                write_json("train_metrics.json", dict(accuracy=ns["train_accuracy_list"], bsr=ns["train_bd_sr_list"]))
            if device.type == "cuda":
                ns["torch"].cuda.synchronize(device)
            print(f"STAGE {label} finished after {time.monotonic()-start:.2f}s", flush=True)
    peak = ns["torch"].cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    write_json("runtime.json", dict(seconds=time.monotonic()-start, max_cuda_bytes=peak))
    print("ALL_STAGES_FINISHED", flush=True)


if __name__ == "__main__":
    main()
