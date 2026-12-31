<h1 align="center">FedRecall</h1>

<p align="center">
  <strong>Resilient and Resource-Efficient Federated Unlearning under Data Heterogeneity</strong>
</p>

<p align="center">
  Changcun&nbsp;Lei, Muhammad&nbsp;Hamza&nbsp;Karim, Prakash&nbsp;Ranganathan<br>
  <em>IEEE SMC 2026</em>
</p>

<p align="center">
  <a href="https://doi.org/10.1109/SMC63593.2026.11789184">Paper</a> &nbsp;·&nbsp;
  <a href="main.ipynb">Notebook</a> &nbsp;·&nbsp;
  <a href="experiments/paper_matrix.md">Published results</a> &nbsp;·&nbsp;
  <a href="logs/">Experiment logs</a> &nbsp;·&nbsp;
  <a href="#citation">BibTeX</a>
</p>

This repository provides a revised official implementation of FedRecall. It includes post-publication bug fixes and improvements to experimental reproducibility. Consequently, numerical results may differ from those reported in the original paper.

[Old experiment logs](logs/old/) · [New experiment logs](logs/new/) · [Comparison with the paper](logs/new/comparison.csv)

FedRecall performs client-level federated unlearning on non-IID data. One branch [replays updates](federaser.py#L329) from retained clients. A second branch distills the original global model into a student using clean data from a subset of those clients. [FedRecall](hybrideraser.py) adjusts the mixing weight at each step based on both branches’ validation accuracy and recent trends.

## What Changed

FedRecall retains its two-branch architecture and the formula for computing the dynamic fusion weight.

- **Fusion schedule.** We used $I_{\mathrm{agg}} = 1$ in the original experiments, fusing the two branches after every round. The paper lists $I_{\mathrm{agg}} = 5$ in error. The revised runs use $I_{\mathrm{agg}} = 5$. We update the mixing weight every round and fuse the branches at rounds 5 and 10. This gives the revised plots two measurements of the fused model per run, compared with ten in the original plots.

- **Replay calibration.** In the original implementation, FedEraser and the replay branch of FedRecall subtracted the current round's client-averaged weights from themselves. This canceled the update or left small floating-point residuals that could mislead the update direction after normalization. The following simplified code illustrates the issue.

  ```python
  # Original implementation
  delta = sum(weights) / n - sum(w / n for w in weights)  # = 0 in exact arithmetic, but floating-point rounding can leave a tiny residual

  # Corrected implementation
  round_start = previous_round_weights
  delta = sum(w - round_start for w in weights) / n
  ```

- **Retraining and reproducibility.** The original retraining code repartitioned the data when rebuilding the data loaders, so retained clients could receive different samples. Retraining now reuses the retained clients’ original data partitions and the initial weights from the original training run. We also reset the random state before each method and give each data loader its own random number generator.

- **FedRecover (L-BFGS).** We replaced the simplified scalar approximation, which only rescales the input vector, with the compact matrix formulation of L-BFGS for computing Hessian–vector products.

[Original implementation](https://github.com/DECSResearch/FedRecall/tree/bcfc7909c563e816236512352a74ce5017b50d1c)

## Impact on Experimental Results

We reran all 14 experimental settings with seed 42. Each setting contributes equally to the averages below.

- **Overall performance.** FedRecall’s average clean accuracy changed from 86.81% to 85.86%, while its average backdoor success rate decreased from 0.69% to 0.55%. FedRecall retained the highest average clean accuracy among the four unlearning methods, followed by FedRecover (84.26%), KD (83.92%) and FedEraser (82.16%).

- **Comparison with retraining.** In the paper, FedRecall achieved higher clean accuracy than retraining on MNIST (25 clients, α = 0.1), Fashion-MNIST (25 clients, α = 0.1) and CIFAR-10 (25 clients, α = 0.5). In the revised runs, FedRecall exceeded retraining on MNIST (10 clients, α = 0.5) and Fashion-MNIST (25 clients, α = 0.1). These observed advantages over retraining remain consistent with the explanation provided in the original paper.

The revised results continue to support the paper’s conclusions regarding the effectiveness of FedRecall under data heterogeneity.

[Detailed comparison with the published results](logs/new/comparison.csv)

## Quick start

Use a fresh Python 3.12 environment.

```bash
git clone https://github.com/DECSResearch/FedRecall.git
cd FedRecall
python -m pip install -r requirements.txt
python -m pip install jupyterlab ipykernel
python -m jupyter lab main.ipynb
```

For a first run, set `SCENARIO_ID = "E1-01"` in [main.ipynb](main.ipynb) and run the cells in order. This preset trains on MNIST with 10 clients, removes two clients and saves the metrics to `results.xlsx`.

Leaving `SCENARIO_ID = None` uses the notebook’s editable configuration. The default EMNIST-Balanced run has 50 clients and can generate over 21 GiB of training history.

## Experiments

The [14 presets](experiments/run_matrix_seed42.json) use ResNet-18, 10 federated rounds and seed 42. Each experiment removes 20% of clients. We vary the number of clients and the Dirichlet concentration α.

| Dataset | Clients at α = 0.5 | Clients at α = 0.1 |
|:--|:--:|:--:|
| MNIST | 10, 25, 50 | 25 |
| Fashion-MNIST | 10, 25, 50 | 25 |
| EMNIST-Balanced | 10, 25, 50 | 25 |
| SVHN | 25 | — |
| CIFAR-10 | 25 | — |

Each run reports **clean test accuracy** and **backdoor success rate** for the original model, FedEraser, KD, FedRecall, FedRecover and retraining from scratch.

[Tables I–III](experiments/paper_matrix.md) preserve the published results. The [new results table](logs/new/) covers all 14 seed-42 runs. The [archive index](logs/) explains the file formats and [gaps in the historical records](logs/old/).

<details>
<summary><strong>Run all 14 experiments</strong></summary>

Preview the queue without downloading data or starting training.

```bash
python experiments/run_queue.py --dry-run
```

Run the experiments sequentially, then collect the results. Use a fresh output directory for each revision.

```bash
python experiments/run_queue.py --output-dir outputs/seed42
python experiments/collect_results.py --output-dir outputs/seed42
```

The collector writes `outputs/seed42/seed42_results.zip`. Model checkpoints stay in the individual run directories. See the [experiment guide](experiments/server_run_seed42.md) for configuration, resource requirements and recovery.

</details>

## Citation

```bibtex
@inproceedings{lei2026fedrecall,
  title     = {{FedRecall}: Resilient and Resource-Efficient Federated
               Unlearning under Data Heterogeneity},
  author    = {Lei, Changcun and Karim, Muhammad Hamza and Ranganathan, Prakash},
  booktitle = {2026 IEEE International Conference on Systems, Man, and Cybernetics (SMC)},
  pages     = {2130--2136},
  year      = {2026},
  doi       = {10.1109/SMC63593.2026.11789184}
}
```

## License

[MIT License](LICENSE)
