"""Run the 14 seed-42 scenarios sequentially, verifying each before removing its history."""
import argparse
import csv
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import traceback

if __package__:
    from .run_one import write_json
    from .workspace import CODE, HERE, add_paths, checksum, queue_lock, resolve_paths, scenarios, snapshot_sources
else:
    from run_one import write_json
    from workspace import CODE, HERE, add_paths, checksum, queue_lock, resolve_paths, scenarios, snapshot_sources


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def event(root, *values):
    line = " ".join(map(str, (utc(), *values)))
    print(line, flush=True)
    with (root / "queue.log").open("a", encoding="utf-8") as fp:
        print(line, file=fp)


def read(src):
    return json.loads(src.read_text(encoding="utf-8"))


def history_path(root, folder):
    history = folder / "fl_history" / "complete_history_r0-r9.pkl"
    if (folder.parent != root / "runs" or folder.resolve() != folder or
            history.resolve() != history or not re.fullmatch("E[123]-[0-9]{2}", folder.name)):
        raise ValueError("Unsafe history path")
    return history


def publish(folder, job):
    if __package__:
        from .verify_run import verify
    else:
        from verify_run import verify
    params = read(folder / "parameters.json")
    for k, v in job["config"].items():
        if params.get(k) != v:
            raise ValueError(f"Scene parameters changed: {k}")
    report = verify(folder, params)
    if "ALL_STAGES_FINISHED" not in (folder/"run.log").read_text(encoding="utf-8", errors="replace"):
        raise ValueError("Incomplete run log")
    if not read(folder/"fedrecover.json")["budget"] or not read(folder/"environment.json")["partition_signature"]:
        raise ValueError("Incomplete metadata")
    artifacts = ["requested.json", "parameters.json", "environment.json", "partitions.npz",
                 "run.log", "train_metrics.json", "fedrecover.json", "runtime.json", "results.xlsx",
                 *report["models"].values()]
    report.update(id=job["id"], paper_ids=job["paper_ids"], verified_utc=utc(),
                  sha256={p: checksum(folder/p) for p in artifacts})
    for p in artifacts:
        # Windows requires a writable handle for FlushFileBuffers.
        with (folder/p).open("r+b" if os.name == "nt" else "rb") as f:
            os.fsync(f.fileno())
    write_json(folder/"verified.json", report)
    return report


def cleanup(root, folder, report):
    history = history_path(root, folder)
    if history.exists():
        if not history.is_file() or read(folder/"verified.json") != report:
            raise ValueError("Missing verification record")
        size = history.stat().st_size
        history.unlink()
        event(root, folder.name, "verified, removed history file of", size, "bytes")
    write_json(folder/"complete.json", {"completed_utc":utc(), "history_removed": not history.exists(),
                                      "verified_sha256":checksum(folder/"verified.json")})


def summary(root, jobs):
    # The paper matrix includes 14 unique rows, with 3 shared table columns.
    refs = {}
    methods = ["Train", "FedEraser", "KD", "FedRecall", "FedRecover", "Retrain"]
    for line in (HERE/"paper_matrix.md").read_text(encoding="utf-8").splitlines():
        cells = [s.strip().replace("*","") for s in line.strip("|").split("|")]
        if len(cells)!=10 or not cells[2].isdigit():
            continue
        dataset = cells[1].lower().replace("-","_").replace("cifar_10","cifar10")
        key = (dataset,int(cells[2]),float(cells[3]) if cells[3]!="—" else 0.5)
        refs[key] = {method: list(map(float,pair.split("/"))) for method,pair in zip(methods,cells[4:])}
    tmp = root/"comparison.csv.tmp"
    with tmp.open("w",encoding="utf-8-sig",newline="") as out:
        w=csv.writer(out)
        w.writerow(["scenario","paper_ids","dataset","clients","alpha","seed","method","ACC","BSR",
                    "paper_ACC","paper_BSR","delta_ACC_pp","delta_BSR_pp"])
        for j in jobs:
            cfg=j["config"]
            key=(cfg["dataset"],cfg["num_clients"],cfg["dirichlet_alpha"])
            ref=refs[key]
            path=root/"runs"/j["id"]
            if not (path/"complete.json").exists():
                continue
            for method, pair in read(path/"verified.json")["metrics"].items():
                a,b = pair["ACC"],pair["BSR"]
                ar,br = ref[method]
                w.writerow([j["id"],"|".join(j["paper_ids"]),*key,cfg["seed"],method,a,b,ar,br,
                            round(a-ar,6),round(b-br,6)])
    tmp.replace(root/"comparison.csv")


def run_worker(root, data_dir, workers, folder, job, lock):
    # Keep the reference settings. Only the data cache, output location and loader
    # process count come from the runtime options.
    env = os.environ.copy()
    paths = [str(CODE), str(HERE)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env.update(PYTHONHASHSEED="42", CUBLAS_WORKSPACE_CONFIG=":4096:8", CUDA_LAUNCH_BLOCKING="0",
               MPLBACKEND="Agg", OMP_NUM_THREADS="6", MKL_NUM_THREADS="6", OPENBLAS_NUM_THREADS="2",
               PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONPATH=os.pathsep.join(paths))
    cmd = [sys.executable, "-u", str(HERE / "run_one.py"), "--scenario", job["id"],
           "--output-dir", str(root), "--data-dir", str(data_dir), "--workers", str(workers)]
    # On POSIX the worker can keep the lock alive if its parent is interrupted.
    options = {} if os.name == "nt" else {"pass_fds": (lock.fileno(),)}
    with (folder / "run.log").open("xb") as log:
        subprocess.run(cmd, cwd=folder, env=env, check=True, stdout=log,
                       stderr=subprocess.STDOUT, **options)


def run(root, data_dir, workers, jobs):
    root.mkdir(parents=True, exist_ok=True)
    runs = root / "runs"
    status_file = root / "progress.json"
    sys.path.insert(0, str(CODE))
    with queue_lock(root) as lock:
        if runs.resolve() != runs:
            raise ValueError("The runs directory must be inside the selected workspace")
        runs.mkdir(exist_ok=True)
        data_dir.mkdir(parents=True, exist_ok=True)
        snapshot_sources(root)
        for job in jobs:
            folder = runs / job["id"]
            history_path(root, folder)
            params = folder / "parameters.json"
            if params.is_file() and read(params).get("num_workers") != workers:
                raise ValueError("Worker count changed. Use the original --workers or a fresh --output-dir.")
        summary(root, jobs)
        for i, job in enumerate(jobs):
            folder = runs / job["id"]
            history = history_path(root, folder)
            folder.mkdir(exist_ok=True)
            request = folder / "requested.json"
            if request.exists() and read(request) != job:
                raise ValueError(f"Refusing to overwrite a different experiment in {folder}")
            if not request.exists():
                if any(folder.iterdir()):
                    raise ValueError(f"Unknown contents: {folder}")
                write_json(request, job)
            if (folder / "complete.json").is_file():
                if checksum(folder / "verified.json") != read(folder / "complete.json")["verified_sha256"]:
                    raise ValueError("Verification record changed")
                continue
            status = dict(state="running", scenario=job["id"], completed=i, total=len(jobs),
                          pid=os.getpid(), updated_utc=utc())
            write_json(status_file, status)
            event(root, i + 1, "of", len(jobs), job["id"], job["config"]["dataset"])
            try:
                if not (folder / "runtime.json").is_file():
                    if (folder / "run.log").exists() or history.exists():
                        raise RuntimeError(f"Prior incomplete attempt retained in {folder}. Inspect it before retrying.")
                    free = shutil.disk_usage(root).free
                    estimate = (10 * job["config"]["num_clients"] + 11) * 45_000_000 + 4_000_000_000
                    if free < estimate:
                        event(root, "Low disk space warning. Available bytes", free, "estimated bytes", estimate)
                    run_worker(root, data_dir, workers, folder, job, lock)
                report = publish(folder, job)
                cleanup(root, folder, report)
                summary(root, jobs)
            except BaseException as exc:
                write_json(status_file, {**status, "state": "failed", "error": str(exc), "updated_utc": utc()})
                event(root, job["id"], "failed", traceback.format_exc())
                raise
        write_json(status_file, dict(state="complete", completed=len(jobs), total=len(jobs), updated_utc=utc()))
        event(root, "ALL_VERIFIED")


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    parser.add_argument("--dry-run", action="store_true",
                        help="Show paths and scenarios without loading data, training or creating outputs")
    args = parser.parse_args()
    root, data_dir = resolve_paths(args)
    jobs = scenarios()
    if args.dry_run:
        print(f"Output: {root}\nData: {data_dir}\nWorkers: {args.workers}\nDevice: CUDA if available, otherwise CPU")
        for job in jobs:
            cfg = job["config"]
            print(job["id"], cfg["dataset"], f"N={cfg['num_clients']}", f"alpha={cfg['dirichlet_alpha']}")
        return
    run(root, data_dir, args.workers, jobs)


if __name__ == "__main__":
    main()
