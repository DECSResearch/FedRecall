# New experiment logs

All 14 reference runs finished with seed 42. The three 25-client settings at α = 0.5 shared by Tables I and II appear once. Each score is **ACC / BSR** in percent, rounded to two decimals. Select a run ID for its log, configuration and per-round metrics.

The [comparison CSV](comparison.csv) includes all 84 method results alongside the [published values](../../experiments/paper_matrix.md). The delta columns subtract the published score from the rerun score in percentage points. These are single-seed results.

| Run | Dataset | Clients | α | Train | FedEraser | KD | FedRecall | FedRecover | Retrain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [E1-01](E1-01/) | MNIST | 10 | 0.5 | 98.42 / 99.89 | 98.48 / 0.28 | 97.58 / 0.46 | 98.22 / 0.31 | 98.86 / 0.59 | 98.18 / 0.49 |
| [E1-02](E1-02/) | MNIST | 25 | 0.5 | 95.45 / 99.99 | 97.29 / 0.65 | 95.28 / 0.99 | 97.26 / 0.70 | 98.09 / 4.41 | 97.88 / 0.56 |
| [E1-03](E1-03/) | MNIST | 50 | 0.5 | 97.49 / 99.97 | 96.62 / 0.58 | 96.88 / 0.08 | 97.17 / 0.57 | 97.16 / 1.46 | 97.46 / 0.75 |
| [E1-04](E1-04/) | Fashion-MNIST | 10 | 0.5 | 90.73 / 84.81 | 88.01 / 0.40 | 83.53 / 0.56 | 87.23 / 0.47 | 89.86 / 0.27 | 89.73 / 0.31 |
| [E1-05](E1-05/) | Fashion-MNIST | 25 | 0.5 | 89.03 / 89.52 | 87.46 / 0.53 | 86.03 / 0.32 | 87.41 / 0.53 | 87.96 / 0.77 | 88.28 / 0.70 |
| [E1-06](E1-06/) | Fashion-MNIST | 50 | 0.5 | 87.44 / 82.99 | 85.63 / 0.50 | 86.02 / 0.94 | 86.30 / 0.67 | 86.91 / 0.74 | 87.39 / 0.53 |
| [E1-07](E1-07/) | EMNIST-Balanced | 10 | 0.5 | 87.65 / 98.73 | 86.43 / 0.18 | 83.35 / 0.15 | 84.98 / 0.18 | 87.03 / 0.16 | 87.30 / 0.14 |
| [E1-08](E1-08/) | EMNIST-Balanced | 25 | 0.5 | 86.54 / 99.57 | 83.27 / 0.13 | 84.69 / 0.11 | 84.40 / 0.16 | 85.96 / 0.28 | 86.26 / 0.13 |
| [E1-09](E1-09/) | EMNIST-Balanced | 50 | 0.5 | 84.90 / 99.64 | 74.53 / 0.48 | 84.21 / 0.11 | 83.54 / 0.16 | 84.71 / 2.27 | 84.98 / 0.14 |
| [E2-01](E2-01/) | MNIST | 25 | 0.1 | 93.90 / 96.57 | 93.48 / 1.52 | 84.27 / 0.09 | 94.64 / 0.45 | 78.19 / 0.02 | 96.50 / 0.80 |
| [E2-03](E2-03/) | Fashion-MNIST | 25 | 0.1 | 70.61 / 36.60 | 74.05 / 0.06 | 64.78 / 0.00 | 71.14 / 0.00 | 62.88 / 0.23 | 64.32 / 0.19 |
| [E2-05](E2-05/) | EMNIST-Balanced | 25 | 0.1 | 81.41 / 96.64 | 62.49 / 1.34 | 76.35 / 0.66 | 75.15 / 0.98 | 78.93 / 0.36 | 79.95 / 0.32 |
| [E3-01](E3-01/) | SVHN | 25 | 0.5 | 89.17 / 91.53 | 80.27 / 2.68 | 83.64 / 0.75 | 84.57 / 0.94 | 87.93 / 6.39 | 88.68 / 1.36 |
| [E3-02](E3-02/) | CIFAR-10 | 25 | 0.5 | 75.02 / 36.48 | 42.25 / 0.78 | 68.22 / 1.18 | 70.08 / 1.62 | 55.18 / 1.61 | 76.08 / 1.40 |

## Inspect a run

For example, the 50-client MNIST run includes the [log](E1-03/run.log), [parameters](E1-03/parameters.json), [rounds](E1-03/rounds.csv) and [verified metrics](E1-03/verified.json). In each `rounds.csv`, `Hybrid_Alpha` tracks the mixing weight and validation accuracy every round. `HybridEraser` records the fused model at rounds 5 and 10. KD steps are epochs.

[Queue log](queue.log) · [Verification log](collect.log) · [Archive index](../) · [Old experiment logs](../old/)
