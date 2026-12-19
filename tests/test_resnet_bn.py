"""Exercise both public paths with ResNet-18, synthetic EMNIST images and real SGD/KD."""
import pickle
import random

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from fedavg import get_model_weights
from federaser import FedEraser, is_bn_buffer, refresh_bn_stats
from hybrideraser import HybridEraser
from model import model_init
from server import Server


def test_restore_float32_bn_counter(tmp_path):
    model = torch.nn.BatchNorm1d(2)
    model.num_batches_tracked.fill_(43)
    path = tmp_path / "bn.pt"
    torch.save(model.state_dict(), path)
    server = Server({}, str(tmp_path), map_to_mydrive=False)
    server.current_round = 1
    server.initial_global_weights = get_model_weights(model)
    server.training_protocol = {"partition_signature": "synthetic"}
    weights = get_model_weights(model)
    server.aggregation_history[0] = weights
    for count in (43, 43.5, 44):
        server.aggregation_history[0]["num_batches_tracked"] = np.float32(count)
        history = server.save_complete_history()
        if count == 43:
            server.restore_training(history, path, model, server.training_protocol, 1)
        else:
            with pytest.raises(ValueError, match="final aggregate"):
                server.restore_training(history, path, model, server.training_protocol, 1)


def test_refresh_is_bounded_repeatable_and_isolated():
    class Augmented(TensorDataset):
        def __getitem__(self, i):
            x, y = super().__getitem__(i)
            return x + random.random() + np.random.rand() + torch.rand_like(x), y

    dataset = Augmented(torch.arange(80.).view(40, 2), torch.zeros(40))
    bn = torch.nn.BatchNorm1d(2, momentum=0.2).eval()
    bn.running_mean.fill_(-100)
    bn.num_batches_tracked.fill_(73)
    parameters = {k: v.detach().clone() for k, v in bn.named_parameters()}
    py, np_rng, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    refresh_bn_stats(bn, dataset, torch.device("cpu"), batch_size=4, seed=13, max_batches=3)
    assert random.getstate() == py
    np.testing.assert_equal(np.random.get_state(), np_rng)
    assert torch.equal(torch.get_rng_state(), cpu)
    assert not bn.training and bn.momentum == 0.2
    assert bn.num_batches_tracked.item() == 3
    assert (bn.running_mean > 0).all()
    for k, v in bn.named_parameters():
        assert torch.equal(v, parameters[k]) and v.grad is None
    first = {k: v.clone() for k, v in bn.named_buffers()}
    bn.running_mean.fill_(100)
    bn.running_var.fill_(0)
    refresh_bn_stats(bn, dataset, torch.device("cpu"), batch_size=4, seed=13, max_batches=3)
    for k, v in bn.named_buffers():
        assert torch.equal(v, first[k])


def test_resnet18_replay_and_fusion(tmp_path):
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = dict(dataset="emnist_balanced", model_name="resnet18", aggregation_interval=1,
                  batch_size=2, seed=42)
    model = model_init(config)
    initial = get_model_weights(model)
    bn_keys = [k for k in initial if is_bn_buffer(k)]
    assert len(bn_keys) == 60
    # History buffers are deliberately unrelated to the retained data.
    kept = dict(initial)
    for k in bn_keys:
        kept[k] = np.full_like(initial[k], 73)
    aggregate = dict(initial)
    aggregate["fc.bias"] = initial["fc.bias"] + 0.01
    # A nonzero step in the first convolution makes stale BN means observable.
    aggregate["conv1.weight"] = initial["conv1.weight"] + 0.003
    removed = dict(initial)
    removed["fc.bias"] = initial["fc.bias"] + 0.03
    removed["conv1.weight"] = initial["conv1.weight"] + 0.009
    clients = {0: {"weights": removed}, 1: {"weights": kept}, 2: {"weights": kept}}
    history = dict(initial_global_weights=initial, current_round=2,
                   client_updates_history={0: clients, 1: clients},
                   aggregation_history={0: aggregate, 1: aggregate})
    with (tmp_path / "rounds.pkl").open("wb") as f:
        pickle.dump(history, f)
    torch.save(model.state_dict(), tmp_path / "model.pt")
    args = dict(model_path=str(tmp_path / "model.pt"), history_path=str(tmp_path / "rounds.pkl"),
                save_dir=str(tmp_path), config=config, device=device)
    x = torch.randn(4, 1, 28, 28)
    x[2:] += 3
    y = torch.arange(4)
    loader = DataLoader(TensorDataset(x - 3, y), batch_size=2)
    kd = DataLoader(TensorDataset(x + 5, y), batch_size=2)
    # An unusable removed loader ensures it is never used for refresh or training.
    loaders = [None, DataLoader(TensorDataset(x[:2], y[:2]), batch_size=2),
               DataLoader(TensorDataset(x[2:], y[2:]), batch_size=2)]

    def check_refreshed(state):
        # Equal batch sizes make the first BN mean independent of shuffle order.
        weight = torch.as_tensor(state["conv1.weight"], device=device)
        expected = torch.nn.functional.conv2d(x.to(device), weight, padding=1).mean((0, 2, 3))
        actual = torch.as_tensor(state["bn1.running_mean"], device=device)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        for key in bn_keys:
            if key.endswith("num_batches_tracked"):
                assert torch.as_tensor(state[key]).item() == 2

    config["reestimate_bn"] = False
    standalone = FedEraser(**args)
    retained = standalone.retained_loaders([0], loaders)
    frozen = standalone.replay_round(0, standalone.initial_weights(), retained, 0.01, 1, first=True)
    for k in bn_keys:
        np.testing.assert_array_equal(frozen[k], standalone.initial_global_weights[k])
    del standalone
    config["reestimate_bn"] = True
    standalone = FedEraser(**args)
    first = standalone.replay_round(0, standalone.initial_weights(), retained, 0.01, 1, first=True)
    check_refreshed(first)
    saved = tmp_path / "erased.pt"
    result, metrics = standalone.run([0], 2, 0.01, 1, loaders, loader, str(saved), None, 2)
    assert metrics["round"] == [-1, 0, 1]
    assert np.isfinite(metrics["test_loss"]).all()
    assert not np.array_equal(result["fc.bias"], kept["fc.bias"])
    assert not np.array_equal(result["conv1.weight"], first["conv1.weight"])
    check_refreshed(result)
    restored = torch.load(saved, map_location="cpu", weights_only=True)
    for k in bn_keys:
        torch.testing.assert_close(restored[k], torch.as_tensor(result[k]))
    del standalone, restored, result, frozen, first

    del config["reestimate_bn"]
    config["bn_policy"] = "pooled_refresh"
    hybrid = HybridEraser(**args, kd_epochs_per_round=1, use_dynamic_alpha=True)
    fused, metrics = hybrid.run([0], loaders, loader, loader, kd, 2, 2, 0.01, 1, 2, 1)
    assert metrics["fed_round"] == metrics["agg_round"] == [0, 1]
    assert np.isfinite(metrics["test_loss"]).all()
    check_refreshed(fused.state_dict())
    student = hybrid.student_model.state_dict()
    for key, tensor in fused.state_dict().items():
        assert torch.equal(tensor, student[key]), key
