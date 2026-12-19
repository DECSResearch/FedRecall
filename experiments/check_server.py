"""Check trigger transforms and loader reproducibility on the available device."""
import argparse
import gc
import os
from pathlib import Path
import time

if __package__:
    from .run_one import configure_runtime, initialize, shared_loaders, write_json
    from .workspace import add_paths, resolve_paths, scenarios
else:
    from run_one import configure_runtime, initialize, shared_loaders, write_json
    from workspace import add_paths, resolve_paths, scenarios


def read_batches(loaders):
    begin = time.monotonic()
    data = []
    for client in (0, len(loaders) - 1, 0):
        data.extend(loaders[client])
    print(f"{len(data)} batches in {time.monotonic()-begin:.3f}s")
    return data


def check_loaders(job, data_dir, workers, device):
    import torch

    write_json("requested.json", job)
    ns = initialize(data_dir, workers, device, preflight=True)
    expected = read_batches(ns["train_loaders"])
    with shared_loaders(ns):
        for stage in range(2):
            if stage:
                ns["reset_stage"]()
            actual = read_batches(ns["train_loaders"])
            if len(expected) != len(actual):
                raise AssertionError(f"{job['id']}: batch counts differ")
            for index, (a, b) in enumerate(zip(expected, actual)):
                if not torch.equal(a[0], b[0]) or not torch.equal(a[1], b[1]):
                    raise AssertionError(f"{job['id']}: mismatch at stage {stage}, batch {index}")
            del actual
    print("Matched reference and reset:", job["id"])


def compare(output_dir, data_dir, workers):
    device = configure_runtime()
    import torch
    from backdoor import BackdoorTransform

    print(f"Checking device={device}, workers={workers}")
    for dataset, shape, size in (("mnist", (1, 28, 28), 5), ("cifar10", (3, 32, 32), 4), ("svhn", (3, 32, 32), 5)):
        transform = BackdoorTransform("square", size, dataset)
        images = torch.randn(12, *shape)
        if not torch.equal(transform.batch(images, device).cpu(), torch.stack([transform(i) for i in images])):
            raise AssertionError(f"{dataset}: batched and individual trigger transforms differ")
    jobs = scenarios()
    original_dir = Path.cwd()
    try:
        for dataset in ("mnist", "cifar10"):
            job = next(j for j in jobs if j["config"]["dataset"] == dataset)
            path = output_dir / "preflight" / job["id"]
            path.mkdir(parents=True, exist_ok=True)
            os.chdir(path)
            check_loaders(job, data_dir, workers, device)
            gc.collect()
    finally:
        os.chdir(original_dir)
    print("PREFLIGHT_OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    args = parser.parse_args()
    output_dir, data_dir = resolve_paths(args)
    compare(output_dir, data_dir, args.workers)
