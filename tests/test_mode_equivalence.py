"""Run the notebook's training cells on CPU with real SGD and stochastic inputs."""
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import federaser
import fedrecover
import hybrideraser
import model
from reproducibility import reset_random_state, seed_worker


class AugmentedDataset(TensorDataset):
    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        # Exercise Python and NumPy augmentation in addition to PyTorch dropout.
        return image + .1 * (random.random() + np.random.rand()), int(label)


@pytest.fixture
def cpu_notebook(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda _: None)
    py_state, np_state = random.getstate(), np.random.get_state()
    threads, debug_mode = torch.get_num_threads(), torch.get_deterministic_debug_mode()
    # Restore the notebook's process-wide determinism settings after this test.
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        try:
            notebook = Path(__file__).resolve().parents[1] / "main.ipynb"
            yield ["".join(c["source"]) for c in json.loads(notebook.read_text("utf8"))["cells"]]
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.set_num_threads(threads)
            torch.set_deterministic_debug_mode(debug_mode)


def test_loader_streams_restart_only_at_stage_boundaries(cpu_notebook):
    dataset = TensorDataset(torch.arange(32))
    scope = dict(config={"batch_size": 8, "num_workers": 0}, seed=76,
                 os=os, torch=torch, DataLoader=DataLoader,
                 partitions=[dataset, dataset], kd_subset=dataset, test_dataset=dataset,
                 val_subset=dataset, reset_random_state=reset_random_state, seed_worker=seed_worker)
    exec(cpu_notebook[12], scope)
    client, other = scope["train_loaders"]

    def order(loader):
        return torch.cat([x for (x,) in loader])

    first = order(client)
    second = order(client)
    assert not torch.equal(first, second)
    scope["reset_stage"]()
    assert not torch.equal(first, order(other))
    order(scope["kd_loader"])
    assert torch.equal(first, order(client))
    assert torch.equal(second, order(client))


def test_all_matches_standalone(cpu_notebook, tmp_path, monkeypatch):
    first_train = {}

    class Classifier(nn.Sequential):
        def forward(self, x):
            if self.training and torch.is_grad_enabled() and not first_train:
                first_train.update({k: v.clone() for k, v in self.state_dict().items()})
            return super().forward(x)

    def tiny_model(config):
        return Classifier(nn.Flatten(), nn.Dropout(.2), nn.Linear(64, 2))

    for module in (model, federaser, fedrecover, hybrideraser):
        monkeypatch.setattr(module, "model_init", tiny_model)
    gen = torch.Generator().manual_seed(17)
    train = AugmentedDataset(torch.randn(60, 1, 8, 8, generator=gen), torch.arange(60) % 2)
    train.targets = train.tensors[1]
    test = TensorDataset(torch.randn(8, 1, 8, 8, generator=gen), torch.arange(8) % 2)

    def run(method):
        work = tmp_path / method
        work.mkdir()
        monkeypatch.chdir(work)
        scope = {}
        for cell in (5, 6, 7, 10):
            exec(cpu_notebook[cell], scope)
        scope["config"].update(
            unlearn_method=method, dataset="mnist", seed=76, num_workers=0,
            num_clients=3, unlearn_clients=[0], backdoor_config={}, backdoor_target=1,
            partition_type="iid", dirichlet_alpha=None, val_split_ratio=.2,
            rounds=5, epochs=1, batch_size=8, fedrecover_epochs=1, federaser_epochs=1,
            kd_clean_clients=[0], kd_epochs=2, hybrid_kd_epochs_per_round=1,
            hybrid_aggregation_interval=3,
        )
        scope["load_dataset"] = lambda *args, **kwargs: (train, test)
        for cell in (11, 12, 13):
            exec(cpu_notebook[cell], scope)
        with open(scope["config"]["history_path"], "rb") as f:
            initial = pickle.load(f)["initial_global_weights"]
        for cell in (15, 16):
            first_train.clear()
            exec(cpu_notebook[cell], scope)
            # Hybrid replays the first client round without SGD, so its first
            # gradient-enabled forward is the KD student just like standalone KD.
            if cell == 16 or method in ("kd", "hybrideraser"):
                assert first_train.keys() == initial.keys()
                for name, tensor in first_train.items():
                    assert torch.equal(tensor, torch.as_tensor(initial[name])), (method, cell, name)
        states = {path.name: torch.load(path, map_location="cpu", weights_only=True)
                  for path in work.rglob("*.pth")}
        metrics = {k: v for k, v in scope.items() if k.endswith(("_accuracy_list", "_bd_sr_list"))}
        if method in ("all", "hybrideraser"):
            history = scope["history_hybrid"]
            assert len(history["alpha"]) == 5
            assert history["agg_step"] == [3, 5]
            assert history["agg_alpha"] == [history["alpha"][2], history["alpha"][4]]
            metrics["hybrid_history"] = history
        return states, metrics

    all_states, all_metrics = run("all")
    for method, prefix in (("federaser", "fed"), ("fedrecover", "fr"),
                           ("kd", "kd"), ("hybrideraser", "hybrid")):
        states, metrics = run(method)
        if method == "hybrideraser":
            assert metrics["hybrid_history"] == all_metrics["hybrid_history"]
        for filename in ("mnist_model.pth", f"{method}_mnist.pth", "retrained_model_clean_only.pth"):
            assert states[filename].keys() == all_states[filename].keys()
            for key, tensor in states[filename].items():
                assert torch.equal(tensor, all_states[filename][key]), (method, filename, key)
        for stage in ("train", prefix, "retrain"):
            for suffix in ("accuracy_list", "bd_sr_list"):
                key = f"{stage}_{suffix}"
                assert metrics[key] and metrics[key] == all_metrics[key], (method, key)


def test_restore_and_switch_removal_set(cpu_notebook, tmp_path, monkeypatch):
    """Restoring a run must not train again or retain stale distillation shards."""
    monkeypatch.chdir(tmp_path)
    scope = {}

    def run(*cells):
        for i in cells:
            exec(cpu_notebook[i], scope)

    run(5, 6, 7, 10)
    cfg = scope["config"]
    cfg.update(dataset="mnist", model_name="net_mnist", num_clients=4, batch_size=8,
               partition_type="iid", dirichlet_alpha=.5, num_workers=0, val_split_ratio=.2,
               unlearn_method="federaser", rounds=3, epochs=1, federaser_epochs=1,
               history_dir="custom_history", save_dir="custom_models",
               unlearn_clients=[0], kd_clean_clients=[0], kd_epochs=1,
               backdoor_config={}, perform_retrain=False, federaser_specific_rounds=[0, 2])
    training = TensorDataset(torch.randn(40, 1, 28, 28), torch.arange(40) % 2)
    training.targets = training.tensors[1]
    testing = TensorDataset(torch.randn(8, 1, 28, 28), torch.arange(8) % 2)
    scope["load_dataset"] = lambda *args, **kwargs: (training, testing)
    run(11, 12, 13)
    assert [len(p) for p in scope["partitions"]] == [8] * 4
    assert scope["selected_clean_ids"] == [1]
    paths = [Path(cfg[k]) for k in ("model_path", "history_path")]
    assert [p.parent.name for p in paths] == ["custom_models", "custom_history"]
    saved = [p.stat().st_mtime_ns for p in paths]
    original = scope["global_model"].state_dict()
    initial = scope["shared_init_state"]
    metrics = scope["train_accuracy_list"]

    def forbid_training(*args, **kwargs):
        pytest.fail("Training ran despite skip_training or perform_retrain=False")

    scope["train_local_model"] = forbid_training
    cfg.update(skip_training=True, model_path=None, history_path=None)
    run(11, 12, 13, 15, 16, 18)
    assert saved == [p.stat().st_mtime_ns for p in paths]
    assert not Path("retrained_model_clean_only.pth").exists()
    assert scope["train_accuracy_list"] == metrics
    for name, weight in scope["global_model"].state_dict().items():
        assert torch.equal(weight, original[name])
        assert torch.equal(scope["shared_init_state"][name], initial[name])
    fed = pd.read_excel("results.xlsx", sheet_name="FedEraser")
    assert fed["Round"].tolist() == [0, 1, 2]
    assert fed["Training Round"].tolist() == [0, 1, 3]

    cfg.update(unlearn_method="kd", unlearn_clients=[0, 1])
    run(15)
    assert scope["selected_clean_ids"] == [2]
    assert list(scope["kd_loader"].dataset.datasets) == [scope["partitions"][2]]

    scope["partitions"].reverse()
    with pytest.raises(ValueError, match="partition_signature"):
        run(13)
    scope["partitions"].reverse()
    torch.save(initial, paths[0])
    with pytest.raises(ValueError, match="final aggregate"):
        run(13)
