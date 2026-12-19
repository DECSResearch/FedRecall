"""Numerical and end-to-end oracles for Cao et al., Algorithms 1–3."""
import copy
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

import fedrecover
from fedavg import fedavg, get_model_weights, set_model_weights
from fedrecover import FedRecover
from server import Server


def test_compact_product_matches_dense_bfgs():
    S = torch.tensor([[1., 0., 1.], [0., 2., 1.]], dtype=torch.double)
    Y = torch.tensor([[2., 1., 3.], [1., 4., 5.]], dtype=torch.double)
    v = torch.tensor([-1., 1., 0.5], dtype=torch.double)
    # With s=2, Algorithm 2 line 4 uses b_1 to initialize the matrix.
    B = torch.eye(3, dtype=v.dtype) * (Y[0] @ S[0]) / (S[0] @ S[0])
    pairs = list(zip(S, Y))
    for s, y in pairs:
        bs = B @ s
        B += torch.outer(y, y) / (s @ y) - torch.outer(bs, bs) / (s @ bs)
    torch.testing.assert_close(FedRecover.lbfgs(pairs, v), B @ v)
    torch.testing.assert_close(FedRecover.lbfgs(pairs, S[-1]), Y[-1])


def linear():
    return nn.Linear(1, 2, bias=False)


def make_recovery(tmp_path, monkeypatch, model, rounds=7, **overrides):
    monkeypatch.setattr(fedrecover, "model_init", lambda cfg: copy.deepcopy(model))
    monkeypatch.setattr(fedrecover, "evaluate_backdoor", lambda *a, **kw: 0.)
    monkeypatch.setattr(FedRecover, "_evaluate_model", lambda *a: (0., 0.))
    config = dict(lr=0.125, fedrecover_warmup_rounds=2, fedrecover_buffer_size=1,
                  fedrecover_correction_period=3, fedrecover_final_tuning_rounds=1,
                  fedrecover_abnorm_threshold=float("inf"))
    config.update(overrides)
    server = Server({}, str(tmp_path), map_to_mydrive=False)
    server.training_protocol = dict(lr=config["lr"], aggregation="mean")
    if "epochs" in config:
        server.training_protocol["local_epochs"] = config["epochs"]
    else:
        server.training_protocol["local_steps"] = 1
    state = get_model_weights(model)
    server.store_initial_model(state)
    for t in range(rounds):
        # Known gradients 1, 3 and 20 on each coordinate, with 20 removed.
        locals_ = []
        for cid, g in enumerate((1, 3, 20)):
            weights = {k: w - config["lr"] * g if k in dict(model.named_parameters())
                       else w + 1000 for k, w in state.items()}
            server.store_client_updates(cid, weights, 2)
            locals_.append(weights)
        state = fedavg(locals_)
        server.store_aggregation_result(state)
        server.next_round()
    return FedRecover("", server.save_complete_history(), config, device="cpu")


def test_linear_oracle_schedule_and_history(tmp_path, monkeypatch):
    model = linear()
    model.weight.data.zero_()
    f = make_recovery(tmp_path, monkeypatch, model)
    # Retained gradients g_i(w)=2w+c_i. Set the actual retained histories to
    # match this oracle, keeping the original global trajectory distinct.
    for t in range(f.total_rounds):
        w = f._before(t)["weight"]
        for i in [0, 1]:
            f.client_updates_history[t][i]["weights"]["weight"] = w - .125 * (2*w + i + 1)

    def exact(m, cid):
        return 2 * m.weight.detach().flatten() + cid + 1, {}

    monkeypatch.setattr(f, "_exact_gradient", exact)
    weights, h = f.run([2], [0, 1, None], None)
    assert h["phase"] == ["warmup", "warmup", "estimate", "estimate", "correction",
                          "estimate", "final"]
    assert h["round"] == list(range(7))
    assert h["exact_counts"] == {0: 4, 1: 4}
    assert h["client_step_ratio"] == pytest.approx(4/7)
    w = 0.
    for _ in range(7):
        w -= .125 * (2*w + 1.5)
    np.testing.assert_allclose(weights["weight"], w, atol=1e-6)


def test_exact_training_is_independent_one_step(tmp_path, monkeypatch):
    model = linear()
    model.weight.data.zero_()
    f = make_recovery(tmp_path, monkeypatch, model, rounds=1, fedrecover_warmup_rounds=1,
                      fedrecover_final_tuning_rounds=0)
    first = (torch.tensor([[2.]]), torch.tensor([0]))
    second = (torch.tensor([[1.]]), torch.tensor([1]))
    loaders = [[first, second], [second, first], None]
    expected = torch.tensor([[.03125], [-.03125]])
    for retained in [loaders, loaders[1::-1]]:
        result, _ = f.run([2], retained, None)
        torch.testing.assert_close(torch.tensor(result["weight"]), expected)


def test_partial_fix_and_threshold(tmp_path, monkeypatch):
    f = make_recovery(tmp_path, monkeypatch, linear(), rounds=5,
                      fedrecover_abnorm_threshold=1.1, fedrecover_final_tuning_rounds=0)
    assert f._threshold([0, 1], range(5), .125, 0) == pytest.approx(3., abs=1e-5)
    assert f._threshold([0, 1], range(5), .125, .5) == pytest.approx(1., abs=1e-5)
    calls = []

    def product(pairs, v):
        calls.append((pairs[0][0].clone(), pairs[0][1].clone(), v.clone()))
        return torch.zeros_like(v)

    seen = [0, 0]

    def exact(m, cid):
        seen[cid] += 1
        return torch.full_like(m.weight.flatten(), float(seen[cid])), {}

    monkeypatch.setattr(f, "lbfgs", product)
    monkeypatch.setattr(f, "_exact_gradient", exact)
    _, h = f.run([2], [0, 1], None)
    # [1,1] exceeds 1.1 in L2 but not infinity norm. Only cid 1 is abnormal.
    assert h["abnormal_clients"] == [[], [], [1], [1], []]
    assert h["exact_counts"] == {0: 3, 1: 5}
    torch.testing.assert_close(calls[0][0], calls[2][0])  # W did not refresh
    torch.testing.assert_close(calls[0][1], calls[2][1])  # cid 0 estimated
    torch.testing.assert_close(calls[3][1], torch.zeros(2), atol=1e-5, rtol=0)
    assert not torch.equal(calls[0][2], calls[2][2])  # v is the current difference


def test_degenerate_history_requests_exact_gradients(tmp_path, monkeypatch):
    f = make_recovery(tmp_path, monkeypatch, linear(), rounds=3, fedrecover_final_tuning_rounds=0)
    monkeypatch.setattr(f, "_exact_gradient",
                        lambda m, cid: (torch.full_like(m.weight.flatten(), 8.), {}))
    # The exact aggregate equals the original aggregate, so S is identically zero.
    f.initial["weight"].fill(0.)
    f.aggregation_history[0]["weight"].fill(-1.)
    _, h = f.run([2], [0, 1], None)
    assert h["numerical_fallback_clients"][-1] == [0, 1]


def test_no_random_initialization_or_gaps(tmp_path, monkeypatch):
    f = make_recovery(tmp_path, monkeypatch, linear())
    with pytest.raises(ValueError, match="contiguous"):
        f.run([2], [0, 1], None, unlearn_rounds=[0, 2])
    with pytest.raises(ValueError, match="does not match"):
        f.run([2], [0, 1], None, init_state_dict={"weight": torch.ones(2, 1)})
    f.config["fedrecover_buffer_size"] = 2
    with pytest.raises(ValueError, match="warmup_rounds"):
        f.run([2], [0, 1], None)
    f.initial = None
    with pytest.raises(ValueError, match="initial_global_weights"):
        f.run([2], [0, 1], None)

def test_notebook_history_and_batchnorm(tmp_path, monkeypatch):
    # The notebook must run complete epochs even when all methods are selected.
    cells = json.loads((Path(__file__).resolve().parents[1] / "main.ipynb")
                       .read_text(encoding="utf8"))["cells"]
    source = next("".join(c["source"]) for c in cells if "def train_local_model(" in "".join(c["source"]))
    scope = dict(torch=torch, F=F, get_model_weights=get_model_weights)
    exec(source, scope)
    cfg = dict(lr=.01, epochs=10, momentum=.9, unlearn_method="all", fedrecover_epochs=4,
               fedrecover_warmup_rounds=2, fedrecover_final_tuning_rounds=1,
               fedrecover_buffer_size=1, fedrecover_correction_period=3)
    torch.manual_seed(42)
    net = nn.Sequential(nn.BatchNorm1d(2), nn.Linear(2, 2))
    original = copy.deepcopy(net)
    monkeypatch.setattr(fedrecover, "model_init", lambda cfg: copy.deepcopy(original))
    monkeypatch.setattr(fedrecover, "evaluate_backdoor", lambda *a, **kw: 0.)
    loaders = [DataLoader(TensorDataset(torch.randn(8, 2), torch.arange(8) % 2), batch_size=4)
               for _ in range(3)]
    server = Server(cfg, str(tmp_path), map_to_mydrive=False)
    server.store_initial_model(get_model_weights(net))
    server.training_protocol = dict(lr=.01, local_epochs=10, aggregation="mean")
    for _ in range(5):
        locals_ = []
        for cid, data in enumerate(loaders):
            weights, _ = scope["train_local_model"](copy.deepcopy(net), data, cfg, "cpu")
            server.store_client_updates(cid, weights, 4)
            locals_.append(weights)
        state = fedavg(locals_)
        server.store_aggregation_result(state)
        set_model_weights(net, state)
        server.next_round()
    assert net[0].num_batches_tracked.item() == 5 * 10 * 2
    path = server.save_complete_history()
    f = FedRecover("", path, cfg, device="cpu")
    for k in ("0.num_batches_tracked", "0.running_mean", "0.running_var"):
        assert k not in f.param_names
    torch.testing.assert_close(f._vector(f.initial),
                               torch.nn.utils.parameters_to_vector(original.parameters()))
    checkpoint = tmp_path / "recovered.pth"
    state, h = f.run([2], loaders, loaders[0], save_model_path=str(checkpoint))
    assert 0 < h["threshold"] < 100
    assert np.isfinite(h["test_loss"]).all()
    assert state["0.num_batches_tracked"] == 4 * 2 * sum(len(ids) == 2 for ids in h["exact_clients"])
    assert state["0.num_batches_tracked"].dtype == np.int64
    original.load_state_dict(torch.load(checkpoint, weights_only=True))
    assert (original[0].running_var > 0).all()
    with open(path, "rb") as data:
        assert pickle.load(data)["training_protocol"] == f.protocol
    with pytest.raises(ValueError, match="matching"):
        f.run([2], loaders, loaders[0], lr=.02)


@pytest.mark.parametrize("fallback", [False, True])
def test_ten_round_budget_and_extra_steps(tmp_path, monkeypatch, fallback):
    model = linear()
    f = make_recovery(tmp_path, monkeypatch, model, rounds=10, epochs=10,
                      fedrecover_epochs=4, fedrecover_warmup_rounds=3,
                      fedrecover_buffer_size=2, fedrecover_correction_period=5,
                      fedrecover_abnorm_threshold=.2 if fallback else math.inf)
    # Client 0 has one batch and
    # client 1 has three, so an extra call does not have a fixed step cost.
    loaders = [DataLoader(TensorDataset(torch.ones(n, 1), torch.arange(n) % 2), batch_size=2)
               for n in (2, 6)]
    calls = []

    def hv(pairs, v):
        calls.append(1)
        if fallback and len(calls) == 1:
            raise FloatingPointError()
        return torch.zeros_like(v)

    monkeypatch.setattr(f, "lbfgs", hv)
    _, history = f.run([2], loaders, None)
    assert history["phase"] == ["warmup"] * 3 + ["estimate"] * 4 + [
        "correction", "estimate", "final"]
    b = history["budget"]
    assert b["planned_epochs_per_client"] == 20
    assert b["planned_client_epochs"] == 40
    assert b["retrain_steps"] == 400
    assert b["planned_steps"] == 80
    assert b["planned_ratio"] == .20
    assert b["numerical_steps"] == (4 if fallback else 0)
    assert b["abnormal_steps"] == (60 if fallback else 0)
    assert b["fallback_client_epochs"] == (24 if fallback else 0)
    assert b["total_steps"] == (144 if fallback else 80)
    assert history["client_step_ratio"] == (.36 if fallback else .20)

