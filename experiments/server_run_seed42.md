# Running FedRecall

Use [main.ipynb](../main.ipynb) for one experiment. The batch queue runs all 14 settings from [run_matrix_seed42.json](run_matrix_seed42.json) in separate processes. In the source code, `HybridEraser` is the FedRecall implementation.

## One experiment

Use Python 3.12 in an isolated environment. Install the [research dependencies](../requirements.txt) from the project root. The last two commands are optional for batch runs.

```sh
python -m pip install -r requirements.txt
python -m pip install jupyterlab ipykernel
python -m jupyter lab main.ipynb
```

Start with a fresh kernel. Leave `SCENARIO_ID = None` to use the editable configuration above it, or set an ID such as `"E1-08"` to load a preset. The preset overrides the corresponding fields in `config`. Run the cells in order. In Colab, place the project in `MyDrive/FedRecall` or set `FEDRECALL_DIR` to the mounted project folder.

| Dataset | 10 clients, α = 0.5 | 25 clients, α = 0.5 | 50 clients, α = 0.5 | 25 clients, α = 0.1 |
|---|---|---|---|---|
| MNIST | E1-01 | E1-02 | E1-03 | E2-01 |
| Fashion-MNIST | E1-04 | E1-05 | E1-06 | E2-03 |
| EMNIST-Balanced | E1-07 | E1-08 | E1-09 | E2-05 |
| SVHN | — | E3-01 | — | — |
| CIFAR-10 | — | E3-02 | — | — |

The notebook defaults to the E1-09 setting. The 25-client, α = 0.5 runs for the first three datasets also supply E2-02, E2-04 and E2-06. Torchvision downloads missing data. Preserve `results.xlsx`, model files and `fl_history/` before starting another notebook run in the same folder. The 50-client runs can generate more than 21 GiB of training history each.

## Reference configuration

The seed-42 runs use a shared initialization and separate random streams for each method. Retrain reuses the retained partitions. KD selects positions in the clean retained client list. FedEraser measures the new update from the pre-step model. The client branch averages retained clients' BatchNorm statistics. FedRecall updates its weight each round and fuses at steps 5 and 10, including the last step.

[Published values](paper_matrix.md) serve as comparison targets. This implementation includes corrections to replay calibration and retraining partitions. It follows the released code's client averaging for BatchNorm. The paper describes an initial refresh. Numerical results can differ from the published tables.

## Batch runs

The launcher uses the first visible CUDA device when PyTorch detects CUDA. It otherwise uses the CPU, including on machines with no NVIDIA GPU. You can select a GPU by setting `CUDA_VISIBLE_DEVICES` before launching Python. Install the PyTorch build appropriate for your platform. The reference run used Python 3.12.3 and the CUDA 13.0 build of the versions in `requirements.txt`.

Preview all 14 scenarios without loading data, starting training or writing files.

```sh
python experiments/run_queue.py --dry-run
```

Start the queue and then build the results archive.

```sh
python experiments/run_queue.py
python experiments/collect_results.py
```

By default, the scripts use `data/` and `outputs/` under the project root. To store them elsewhere, pass absolute paths or paths relative to the directory where you launch Python. Quote paths containing spaces. Use the same output directory for collection.

```sh
python experiments/run_queue.py --data-dir "datasets" --output-dir "runs seed42"
python experiments/collect_results.py --output-dir "runs seed42"
```

The queue runs one scenario at a time. It keeps the reference defaults of eight data loader processes, six intra-op threads and two inter-op threads. Use `--workers 0` to load data in the training process on machines with limited memory. Changing the number of workers can change augmentation and poisoning draws even with seed 42. Use a fresh output directory when changing the worker count. CPU runs can be slow, and the larger scenarios require substantial RAM and free disk space.

An optional preflight checks trigger transforms and data loading. It loads MNIST and CIFAR-10 and can download them. It accepts the same directory and worker options as the queue.

```sh
python experiments/check_server.py
```

### Progress, recovery and reports

Each output directory contains `queue.log`, `progress.json`, `comparison.csv` and an automatically generated `source.sha256`. A lock prevents simultaneous queues from writing to the same output directory.

The queue verifies the six model files and workbook in `runs/<ID>/` before removing that scenario's training history. Repeating the command skips verified scenarios. If training stops partway through a scenario, the queue preserves the unfinished files. Inspect the log before retrying. Use a separate output directory to start over without touching those files.

The collector verifies the saved files and writes `seed42_results.zip` under the output directory. The archive includes the source, configuration, logs, metrics and checksums. It also includes `hardware.csv` when present. Model weights remain in the scenario directories. To recheck one completed run, use its path.

```sh
python experiments/verify_run.py outputs/runs/E1-01
```

## Tests

Install pytest and run `python -m pytest -q tests` from the project root. The tests include small training runs on synthetic data.
