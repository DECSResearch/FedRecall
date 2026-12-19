"""Create a portable report from verified batch runs without copying model weights."""
import argparse
import csv
import io
import json
import statistics
import zipfile

if __package__:
    from .workspace import add_output_dir, checksum as digest, scenarios, source_files
else:
    from workspace import add_output_dir, checksum as digest, scenarios, source_files

METHODS = ("Train", "Retrain", "FedEraser", "FedRecover", "KD", "FedRecall")
DETAILS = ("requested.json", "parameters.json", "environment.json", "partitions.npz",
           "run.log", "train_metrics.json", "fedrecover.json", "runtime.json", "results.xlsx")


def report(rows, total, policy):
    groups = list(dict.fromkeys(row["scenario"] for row in rows))
    lines = [
        "# FedRecall 复跑结果",
        "",
        f"BN 策略为 `{policy}`。具体处理见运行说明。",
        "",
        f"固定种子 42。已验收 {len(groups)}/{total} 个独立场景，每个场景的六种方法各计一次。"
        "论文中重复使用的列不重复计入平均值。ACC 和 BSR 的差值为本次结果减论文值，单位为百分点。",
        "",
        "| 方法 | ACC 平均差 | ACC 平均绝对差 | BSR 平均差 | BSR 平均绝对差 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in METHODS:
        nums = []
        for key in ("delta_ACC_pp", "delta_BSR_pp"):
            values = [float(r[key]) for r in rows if r["method"] == name]
            nums.extend([f"{statistics.mean(values):+.3f}", f"{statistics.mean(map(abs, values)):.3f}"])
        lines.append("| " + " | ".join([name, *nums]) + " |")
    lines.extend([
        "",
        "## FedRecall 分场景对照",
        "",
        "| 场景 | 数据集 | 客户端 | α | ACC (%) | 论文 ACC (%) | ACC 差值 | BSR (%) | 论文 BSR (%) | BSR 差值 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        if row["method"] == "FedRecall":
            fields = [row[k] for k in ("scenario", "dataset", "clients", "alpha")]
            for col in ("ACC", "BSR"):
                fields.extend([f"{float(row[col]):.2f}", f"{float(row['paper_' + col]):.2f}",
                               f"{float(row['delta_' + col + '_pp']):+.2f}"])
            lines.append("| " + " | ".join(fields) + " |")
    lines.extend([
        "",
        "[全部方法对照](comparison.csv) · [运行参数](code/experiments/run_matrix_seed42.json) · [运行说明](code/experiments/server_run_seed42.md)",
        "",
        "各组的参数、运行日志、Excel 和模型清单位于对应的 runs 子目录。"
        "权重文件保存在原输出目录的 runs 下。每组 verified.json 中的路径相对于该组目录。",
        "",
    ])
    return "\n".join(lines)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect(root):
    jobs = scenarios()
    table = (root / "comparison.csv").read_bytes()
    rows = list(csv.DictReader(io.StringIO(table.decode("utf-8-sig"))))
    count, extra = divmod(len(rows), len(METHODS))
    if extra or not 0 < count <= len(jobs):
        raise ValueError("Unexpected comparison table size")
    files = []
    contrasts = io.StringIO()
    has_contrasts = False
    comparison = csv.writer(contrasts)
    comparison.writerow(["scenario", "dataset", "clients", "alpha", "ACC_I5", "ACC_I1",
                         "delta_ACC_pp", "BSR_I5", "BSR_I1", "delta_BSR_pp"])
    completed = {r["scenario"] for r in rows}
    if len(completed) != count or not completed.issubset({job["id"] for job in jobs}):
        raise ValueError("Unexpected scenarios in comparison table")
    for job in jobs:
        if job["id"] not in completed:
            continue
        name = job["id"]
        folder = root / "runs" / name
        complete = read_json(folder / "complete.json")
        checked = folder / "verified.json"
        if (not complete["history_removed"] or any((folder / "fl_history").glob("*.pkl"))
                or complete["verified_sha256"] != digest(checked)):
            raise ValueError(f"Invalid completion record for {name}")
        record = read_json(checked)
        scene = [r for r in rows if r["scenario"] == name]
        if (len(scene) != len(METHODS) or {r["method"] for r in scene} != set(METHODS)
                or set(record["models"]) != set(METHODS)
                or len(set(record["models"].values())) != len(METHODS)
                or read_json(folder / "requested.json") != job):
            raise ValueError(f"Inconsistent scenario {name}")
        for row in scene:
            actual = record["metrics"][row["method"]]
            if row["seed"] != "42" or any(float(row[k]) != actual[k] for k in ("ACC", "BSR")):
                raise ValueError(f"Invalid comparison row in {name}")
        for rel in (*DETAILS, *record["models"].values()):
            src = folder / rel
            if folder not in src.resolve().parents or digest(src) != record["sha256"][rel]:
                raise ValueError(f"Checksum mismatch in {name}/{rel}")
        files.extend(folder / rel for rel in (*DETAILS, "complete.json", "verified.json"))
        runtime = read_json(folder / "runtime.json")
        if runtime.get("rerun_method") == "FedRecall":
            has_contrasts = True
            base = root / "interval5/runs" / name
            if digest(base / "verified.json") != runtime["baseline_verified_sha256"]:
                raise ValueError(f"Baseline record changed for {name}")
            original = read_json(base / "verified.json")
            old, new = original["metrics"]["FedRecall"], record["metrics"]["FedRecall"]
            cfg = job["config"]
            comparison.writerow([name, cfg["dataset"], cfg["num_clients"], cfg["dirichlet_alpha"],
                                 *[v for k in ("ACC", "BSR")
                                   for v in (old[k], new[k], round(new[k] - old[k], 6))]])
            for rel in ("run.log", "results.xlsx", "parameters.json"):
                if digest(base / rel) != original["sha256"][rel]:
                    raise ValueError(f"Baseline file changed for {name}/{rel}")
                files.append(base / rel)
            files.append(base / "verified.json")
    target = root / "seed42_results.zip"
    tmp = target.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as out:
        out.writestr("comparison.csv", table)
        if has_contrasts:
            out.writestr("fusion_comparison.csv", contrasts.getvalue().encode("utf-8-sig"))
        policies = {j["config"].get("bn_policy", "legacy") for j in jobs}
        if len(policies) != 1:
            raise ValueError("Mixed BN policies in one report")
        out.writestr("results.md", report(rows, len(jobs), policies.pop()))
        for src in files:
            out.write(src, src.relative_to(root))
        # The code can be on a different drive from the results. Keep stable
        # archive names so the report links work after extraction.
        sources = source_files()
        for line in (root / "source.sha256").read_text(encoding="utf-8").splitlines():
            expected, rel = line.split(maxsplit=1)
            src = sources.get(rel)
            if src is None or digest(src) != expected:
                raise ValueError(f"Source snapshot changed: {rel}")
            out.write(src, f"code/{rel}")
        for rel in ("source.sha256", "queue.log", "progress.json"):
            out.write(root / rel, rel)
        if (root / "hardware.csv").is_file():
            out.write(root / "hardware.csv", "hardware.csv")
    with zipfile.ZipFile(tmp) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive integrity check failed")
    tmp.replace(target)
    if has_contrasts:
        sidecar = root / "fusion_comparison.csv.tmp"
        sidecar.write_text(contrasts.getvalue(), encoding="utf-8-sig", newline="")
        sidecar.replace(root / "fusion_comparison.csv")
    print(f"{count}/{len(jobs)} verified, {len(rows)} models checked, {target.name} {digest(target)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_dir(parser)
    args = parser.parse_args()
    collect(args.output_dir.expanduser().resolve())
