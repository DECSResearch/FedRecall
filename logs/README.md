# Experiment archive

| Collection | What it contains | Where to start |
| --- | --- | --- |
| [Old experiment logs](old/) | Saved notebook output, workbook exports and a FedEraser curve from 2025. Coverage varies by run. | [Source list and known gaps](old/README.md) |
| [New experiment logs](new/) | All 14 seed-42 runs of the revised implementation. Each covers six methods. | [Results table](new/README.md) · [Comparison CSV](new/comparison.csv) |

The [published tables](../experiments/paper_matrix.md) remain a separate reference. Each pair of scores gives clean test accuracy (ACC) and backdoor success rate (BSR) in percent. Higher ACC and lower BSR are preferable. The implementation uses the name `HybridEraser` for FedRecall.

## Comparing versions

The revised code corrects replay calibration and preserves retained data partitions for retraining. It also resets random streams by stage. Some archived configurations used a fusion interval of one. The revised reference runs update the weight every round and fuse at rounds 5 and 10. Several changes affect the same comparison, so the differences in [comparison.csv](new/comparison.csv) cannot be attributed to a single fix.

The revised runs use client-averaged BatchNorm statistics, the standard test sets and a stratified validation split of 5% of training samples. The poisoning ratio is 0.30 for MNIST, Fashion-MNIST, EMNIST-Balanced and SVHN, and 0.25 for CIFAR-10. See the [run settings](../experiments/run_matrix_seed42.json) and [implementation notes](../experiments/server_run_seed42.md#reference-configuration).

## Reading the files

- `run.log` and `notebook.log` contain recorded text. Notebook exports mark zero-based cell numbers. We removed machine-specific paths, normalized line endings and omitted images and account metadata.
- `rounds.csv` contains exported workbook values. Empty fields indicate that the sheet did not record that measure. The original step labels are preserved.
- For the new runs, `parameters.json` contains the effective settings. `requested.json` contains the requested preset. `environment.json` records the software, hardware and partition information. `train_metrics.json` and `fedrecover.json` contain method-specific measurements.
- For completed runs, `verified.json` gives final metrics and the original artifact hashes. `runtime.json` and `complete.json` record timing and completion. Source hashes refer to the original files before redaction. Models, datasets and training histories are outside this log archive.

To verify the distributed files from this directory, run `sha256sum -c SHA256SUMS` on a system with GNU Coreutils. [SHA256SUMS](SHA256SUMS) covers the files in both collections.
