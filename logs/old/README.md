# Old experiment logs

These are the surviving records from the original implementation. The archive is incomplete. The [published tables](../../experiments/paper_matrix.md) remain the reference for the paper. We did not fill gaps in the logs with values from those tables.

## Saved notebook outputs

The dates below are UTC save dates. A notebook can retain output after its configuration changes. The dataset column follows the recorded output. Each `record.json` separates saved settings from observed results and includes the source notebook hash.

| Date | Dataset and clients | Files | Coverage |
| --- | --- | --- | --- |
| Dec 7, 2025 · v1 | SVHN, 25 | [Log](2025-12-07-v1-svhn-25/notebook.log) · [Record](2025-12-07-v1-svhn-25/record.json) | Train matches Table III. Other recorded scores differ. No FedRecover output. |
| Dec 7, 2025 · v2 | Same output as v1 | [Record](2025-12-07-v2-config-only/record.json) | The saved dataset changed to CIFAR-10. All output cells match v1, so the output is stored once. |
| Dec 8, 2025 · v3 | EMNIST-Balanced, 10 | [Log](2025-12-08-v3-emnist-balanced-10/notebook.log) · [Record](2025-12-08-v3-emnist-balanced-10/record.json) | Six training rounds completed. Output stops at the start of round 7. |
| Dec 9, 2025 · v4 | Fashion-MNIST, 50 | [Log](2025-12-09-v4-fashion-mnist-50/notebook.log) · [Record](2025-12-09-v4-fashion-mnist-50/record.json) | The saved configuration had switched to EMNIST. Five final scores match Table I. Retrain stops at the start of round 1. |
| Dec 9, 2025 · v5 | EMNIST-Balanced, 50 | [Log](2025-12-09-v5-emnist-balanced-50/notebook.log) · [Record](2025-12-09-v5-emnist-balanced-50/record.json) | Five final scores match Table I. No Retrain output was saved. |

The [earlier notebook history](notebook-history/) contains eight additional groups of outputs from the same codebase. Repeated saves and reused cells limit which scores can be attributed to a particular run.

## Workbook records

Each export preserves the original round or epoch labels and the stored percentages. The `group` column gives the worksheet name when available. `HybridEraser` is the original name for FedRecall.

| Date | Dataset and clients | Files | Notes |
| --- | --- | --- | --- |
| Oct 14, 2025 | MNIST, 10 | [Rounds](2025-10-14-mnist-10/rounds.csv) · [Config](2025-10-14-mnist-10/config.csv) | Early single-client removal. Only worksheet order was available, so the groups use sheet numbers. |
| Nov 6, 2025 | EMNIST-Balanced, 25 | [Rounds](2025-11-06-emnist-balanced-25/rounds.csv) · [Config](2025-11-06-emnist-balanced-25/config.csv) | Early run with 20 local epochs. |
| Nov 20, 2025 | EMNIST-Balanced, 10 | [Rounds](2025-11-20-emnist-balanced-10/rounds.csv) · [Config](2025-11-20-emnist-balanced-10/config.csv) | Early run with α = 0.1. |
| Dec 8, 2025 | MNIST, 50 | [Rounds](2025-12-08-mnist-50/rounds.csv) · [Config](2025-12-08-mnist-50/config.csv) | Five final scores match Table I. The Retrain result differs. |

**MNIST, 50 clients.** The archived workbook records 97.85% ACC and 0.61% BSR for Retrain. Table I reports 96.89% ACC and 0.71% BSR. We could not identify the run behind the published Retrain entry. Both records are preserved separately.

The [December 1 FedEraser curve](2025-12-01-federaser.csv) contains ten rounds of loss, backdoor success rate and precision. The sheet does not identify the dataset or client count.

[New experiment logs](../new/) · [Archive index](../)
