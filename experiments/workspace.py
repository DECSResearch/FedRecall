"""Paths and provenance shared by the batch commands. No ML imports here."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
DEFAULT_OUTPUT = CODE / "outputs"
DEFAULT_DATA = CODE / "data"


def scenarios():
    matrix = json.loads((HERE / "run_matrix_seed42.json").read_text(encoding="utf-8"))
    jobs = matrix["scenarios"]
    if (len(jobs) != 14 or len({j["id"] for j in jobs}) != 14
            or len({p for j in jobs for p in j["paper_ids"]}) != 17
            or any(j["config"]["seed"] != 42 or not re.fullmatch(r"E[123]-[0-9]{2}", j["id"])
                   for j in jobs)):
        raise ValueError("Invalid seed-42 scenario matrix")
    return jobs


def _worker_count(value):
    count = int(value)
    if count < 0:
        raise argparse.ArgumentTypeError("worker count must be non-negative")
    return count


def add_output_dir(parser):
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="Run workspace (default: outputs under the project root)")


def add_paths(parser):
    add_output_dir(parser)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA,
                        help="Torchvision dataset cache (default: data under the project root)")
    parser.add_argument("--workers", type=_worker_count, default=8,
                        help="Data loader processes (default: 8, use 0 for in-process loading)")


def resolve_paths(args):
    # Resolve relative paths before a worker switches into a scenario directory.
    return args.output_dir.expanduser().resolve(), args.data_dir.expanduser().resolve()


def checksum(src):
    with src.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


@contextmanager
def queue_lock(root):
    """Hold an OS lock for the lifetime of the queue, including on Windows."""
    with (root / "queue.lock").open("a+b") as fp:
        try:
            if os.name == "nt":
                import msvcrt
                fp.seek(0)
                msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Cannot lock {root}. Check for another running queue.") from exc
        # Closing the handle releases the lock, including when the process exits.
        yield fp


def source_files():
    """Only package project sources, even if the output directory is inside the checkout."""
    paths = [CODE / name for name in ("main.ipynb", "requirements.txt", "LICENSE", "README.md")]
    paths.extend(CODE.glob("*.py"))
    paths.extend(HERE.glob("*.py"))
    paths.extend((CODE / "tests").glob("test_*.py"))
    paths.extend(HERE / name for name in ("run_matrix_seed42.json", "paper_matrix.md", "server_run_seed42.md"))
    return {p.relative_to(CODE).as_posix(): p for p in sorted(paths, key=lambda f: f.as_posix())
            if p.is_file() and p.resolve().is_relative_to(CODE)}


def snapshot_sources(root):
    """Create the source manifest once. Refuse to mix code versions on resume."""
    manifest = root / "source.sha256"
    files = source_files()
    content = "".join(f"{checksum(path)}  {rel}\n" for rel, path in files.items())
    if manifest.exists():
        if manifest.read_text(encoding="utf-8") != content:
            raise ValueError("The code differs from this run's source snapshot. Use a fresh --output-dir.")
    else:
        with manifest.open("x", encoding="utf-8", newline="\n") as fp:
            fp.write(content)
