# Experiment logs

| Collection | What it contains | Where to start |
| --- | --- | --- |
| [Old experiment logs](old/) | Saved notebook output, workbook exports and a FedEraser curve from 2025. Coverage varies by run. | [Source list and known gaps](old/README.md) |
| [New experiment logs](new/) | 14 runs with seed 42, each covering six methods. | [Results table](new/README.md) · [Comparison CSV](new/comparison.csv) |

Scores are reported as clean test accuracy (ACC) and backdoor success rate (BSR) in percent. `HybridEraser` is the name used for FedRecall in the logs.

[Published tables](../experiments/paper_matrix.md) · [Run settings](../experiments/run_matrix_seed42.json) · [Checksums](SHA256SUMS)

## File index

| Files | Contents |
| --- | --- |
| `notebook.log`, `run.log` | Notebook output and run transcripts. Notebook cell numbers start at zero. |
| `record.json`, `config.csv` | Historical notebook records and workbook settings. |
| `rounds.csv` | Metrics by round or epoch. Empty fields indicate measures absent from the original sheet. |
| `requested.json`, `parameters.json` | Requested preset and effective run settings. |
| `environment.json` | Software, hardware and data partition details. |
| `train_metrics.json`, `fedrecover.json` | Training metrics and FedRecover measurements. |
| `verified.json` | Final scores and hashes of the original run files. |
| `runtime.json`, `complete.json` | Run timing and completion status. |

The public logs omit machine-specific paths, images and account metadata. `SHA256SUMS` covers the files as distributed here.
