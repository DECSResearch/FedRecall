# Published results

[Tables I–III of FedRecall](https://doi.org/10.1109/SMC63593.2026.11789184) report clean accuracy and backdoor success rate in percent. Each entry is ACC / BSR. Higher ACC and lower BSR are preferable.

The queue reads these rows to produce `comparison.csv`. An em dash means that Table I did not specify α. The [seed-42 matrix](run_matrix_seed42.json) uses 0.5 for those rows. The three shared settings account for 17 table columns across 14 runs.

| Table | Dataset | N | α | Train | FedEraser | KD | FedRecall | FedRecover | Retrain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| I | MNIST | 10 | — | 99.06 / 99.98 | 96.77 / 0.39 | 97.72 / 0.46 | 98.12 / 0.47 | 98.75 / 0.06 | 99.05 / 0.42 |
| I, II | MNIST | 25 | 0.5 | 98.08 / 100.00 | 93.03 / 1.37 | 96.80 / 0.48 | 97.52 / 0.36 | 99.14 / 0.07 | 98.06 / 0.45 |
| I | MNIST | 50 | — | 97.05 / 99.97 | 78.60 / 1.98 | 95.01 / 0.55 | 96.89 / 0.71 | 99.23 / 0.07 | 96.89 / 0.71 |
| I | Fashion-MNIST | 10 | — | 90.33 / 81.29 | 84.50 / 0.58 | 83.56 / 0.54 | 86.15 / 0.60 | 90.33 / 0.46 | 90.44 / 0.21 |
| I, II | Fashion-MNIST | 25 | 0.5 | 87.42 / 85.00 | 81.72 / 0.54 | 83.20 / 0.22 | 86.25 / 0.36 | 81.82 / 0.54 | 89.42 / 0.44 |
| I | Fashion-MNIST | 50 | — | 87.19 / 84.73 | 77.96 / 0.94 | 85.70 / 0.67 | 85.66 / 0.48 | 81.29 / 0.22 | 86.40 / 1.18 |
| I | EMNIST-Balanced | 10 | — | 87.61 / 99.38 | 84.74 / 0.24 | 83.81 / 0.14 | 86.07 / 0.16 | 83.63 / 0.02 | 86.66 / 0.07 |
| I, II | EMNIST-Balanced | 25 | 0.5 | 86.43 / 99.76 | 79.33 / 0.29 | 84.70 / 0.16 | 85.22 / 0.16 | 85.12 / 0.10 | 86.83 / 0.18 |
| I | EMNIST-Balanced | 50 | — | 84.32 / 99.49 | 67.51 / 0.44 | 83.54 / 0.23 | 84.38 / 0.20 | 84.06 / 0.03 | 84.96 / 0.21 |
| II | MNIST | 25 | 0.1 | 95.51 / 99.96 | 81.46 / 2.00 | 93.34 / 1.14 | 95.23 / 0.66 | 58.31 / 0.75 | 85.26 / 1.44 |
| II | Fashion-MNIST | 25 | 0.1 | 81.14 / 83.93 | 64.43 / 0.00 | 73.46 / 0.42 | 79.11 / 0.12 | 45.79 / 1.44 | 68.53 / 8.23 |
| II | EMNIST-Balanced | 25 | 0.1 | 81.31 / 97.26 | 63.73 / 2.05 | 76.80 / 0.54 | 78.24 / 0.73 | 64.47 / 0.15 | 82.03 / 0.38 |
| III | SVHN | 25 | 0.5 | 89.53 / 96.78 | 66.04 / 2.65 | 83.77 / 0.64 | 84.75 / 1.29 | 80.88 / 1.20 | 89.33 / 0.92 |
| III | CIFAR-10 | 25 | 0.5 | 75.48 / 84.86 | 54.22 / 1.68 | 66.16 / 1.79 | 71.78 / 3.30 | 60.72 / 0.01 | 38.87 / 0.16 |
