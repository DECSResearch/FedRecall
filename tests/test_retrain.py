import copy
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

from fedavg import fedavg, get_model_weights, set_model_weights


def test_retrain_reuses_original_loaders(tmp_path, monkeypatch):
    notebook = Path(__file__).resolve().parents[1] / "main.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = next("".join(c["source"]) for c in cells
                  if c["source"] and c["source"][0].startswith("# Retrain "))
    monkeypatch.chdir(tmp_path)
    data = TensorDataset(torch.arange(10).float().view(-1, 1), torch.arange(10) % 2)
    # Clients 1 and 3 are removed. Indices 8 and 9 are held out for validation.
    splits = [[0, 5], [2, 7], [1, 6], [3, 4]]
    loaders = [DataLoader(Subset(data, ids)) for ids in splits]
    original = list(loaders)
    seen = []

    def train_local_model(model, loader, config, device):
        seen.append(loader)
        return get_model_weights(model), len(loader.dataset)

    initial = torch.nn.Linear(1, 2).state_dict()
    scope = dict(torch=torch, F=F, copy=copy, time=time, device="cpu",
                 shared_init_state=initial, reset_stage=lambda: None,
                 config=dict(num_clients=4, unlearn_clients=[1, 3], rounds=2, backdoor_target=1),
                 train_loaders=loaders, test_loader=DataLoader(data, batch_size=10),
                 train_local_model=train_local_model, model_init=lambda config: torch.nn.Linear(1, 2),
                 fedavg=fedavg, set_model_weights=set_model_weights,
                 evaluate_backdoor=lambda *args, **kwargs: 0)
    exec(source, scope)
    assert seen == [original[0], original[2]] * 2
    assert scope["train_loaders"] is loaders
    assert loaders == original
    seen.clear()
    scope["config"]["retrain_rounds"] = 1
    exec(source, scope)
    assert seen == [original[0], original[2]]
