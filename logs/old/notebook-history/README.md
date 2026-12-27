# Earlier notebook snapshots

These are early development records from the paper-era code. Dates are UTC editor save times. Repeated saves can contain the same outputs, even after the dataset or configuration changed. Each row below represents a distinct set of stream text and may include output from more than one execution.

We grouped 131 snapshots by their recorded stream text. Of these, 42 match the [SVHN notebook](../2025-12-07-v1-svhn-25/) and one matches the [EMNIST-Balanced notebook](../2025-12-09-v5-emnist-balanced-50/). The remaining 88 are grouped below. The configuration comes from the earliest matching snapshot.

| First save (UTC) | Saved dataset | Clients | Copies | Files |
| --- | --- | ---: | ---: | --- |
| 2025-11-08 23:01:14 | MNIST | 10 | 26 | [Log](2025-11-08-230114/notebook.log) · [Configuration](2025-11-08-230114/record.json) |
| 2025-11-20 21:09:00 | SVHN | 10 | 3 | [Log](2025-11-20-210900/notebook.log) · [Configuration](2025-11-20-210900/record.json) |
| 2025-11-20 21:58:44 | SVHN | 10 | 3 | [Log](2025-11-20-215844/notebook.log) · [Configuration](2025-11-20-215844/record.json) |
| 2025-11-21 02:53:04 | SVHN | 10 | 1 | [Log](2025-11-21-025304/notebook.log) · [Configuration](2025-11-21-025304/record.json) |
| 2025-11-21 02:53:30 | SVHN | 10 | 17 | [Log](2025-11-21-025330/notebook.log) · [Configuration](2025-11-21-025330/record.json) |
| 2025-11-25 19:37:20 | CIFAR-10 | 5 | 24 | [Log](2025-11-25-193720/notebook.log) · [Configuration](2025-11-25-193720/record.json) |
| 2025-11-28 16:15:28 | MNIST | 10 | 6 | [Log](2025-11-28-161528/notebook.log) · [Configuration](2025-11-28-161528/record.json) |
| 2025-11-28 23:11:52 | MNIST | 50 | 8 | [Log](2025-11-28-231152/notebook.log) · [Configuration](2025-11-28-231152/record.json) |

The first five groups share the same Retrain text. The November 20 error entry retains its exception type and message. The November 25 snapshot ends during training. The two November 28 snapshots use MNIST configurations with a different KD data split from the later notebooks. These records are excluded from the [published results comparison](../../new/comparison.csv).

[Old experiment logs](../)
