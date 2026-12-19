import pickle

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import federaser
import hybrideraser
from server import Server


def weights(value):
    return {"weight": np.array([[value]], dtype=np.float32)}


def bn_state(value):
    return {
        "bn.weight": np.array([value], dtype=np.float32),
        "bn.bias": np.array([-value], dtype=np.float32),
        "bn.running_mean": np.array([value], dtype=np.float32),
        "bn.running_var": np.array([value + 1], dtype=np.float32),
        "bn.num_batches_tracked": np.array(value, dtype=np.int64),
    }


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    def model_init(config):
        model = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.constant_(model.weight, 10)
        return model

    monkeypatch.setattr(federaser, "model_init", model_init)
    monkeypatch.setattr(hybrideraser, "model_init", model_init)
    monkeypatch.setattr(federaser, "evaluate_backdoor", lambda *args, **kwargs: 0)
    monkeypatch.setattr(federaser.FedEraser, "evaluate_model", lambda *args: (0, 0))
    monkeypatch.setattr(hybrideraser.HybridEraser, "_evaluate_performance", lambda *args: (0, 0, 0))

    server = Server({}, save_dir=str(tmp_path), map_to_mydrive=False)
    initial = weights(1)
    server.store_initial_model(initial)
    initial["weight"][:] = 100  # A CPU model can mutate its NumPy views.
    # First output is 4. The author's next step length is |12 - 16| = 4.
    for kept, removed in [(4, 10), (12, 20)]:
        server.store_client_updates(0, weights(kept), 1)
        server.store_client_updates(1, weights(removed), 1)
        server.store_aggregation_result(weights((kept + removed) / 2))
        server.next_round()
    path = tmp_path / "model.pth"
    torch.save(model_init({}).state_dict(), path)
    return dict(model_path=str(path), history_path=server.save_complete_history(),
                config={"dataset": "mnist", "aggregation_interval": 1},
                device=torch.device("cpu"), save_dir=str(tmp_path))


@pytest.mark.parametrize("legacy", [False, True])
def test_federaser_round_inputs(experiment, legacy):
    if legacy:
        path = experiment["history_path"]
        with open(path, "rb") as f:
            history = pickle.load(f)
        del history["initial_global_weights"]
        with open(path, "wb") as f:
            pickle.dump(history, f)
    eraser = federaser.FedEraser(**experiment)
    starts = []

    def train(global_model, **kwargs):
        starts.append(global_model["weight"].item())
        return [weights(starts[-1] + 1)]

    eraser.train_clients_one_step = train
    result, _ = eraser.run([1], batch_size=1, lr=0.1, epochs=1, train_loaders=[[], []],
                           test_loader=[], save_model_path=None, unlearn_rounds=None, max_rounds=2)
    assert starts == [4]  # First round is replayed without SGD, even for legacy histories.
    assert result["weight"].item() == 8


def test_hybrid_uses_previous_fused_model(experiment):
    hybrid = hybrideraser.HybridEraser(**experiment, kd_epochs_per_round=1,
                                      use_dynamic_alpha=False, aggregation_alpha=0.5)
    starts = []

    def train(global_model, **kwargs):
        starts.append(global_model["weight"].item())
        return [weights(starts[-1] - 1)]

    hybrid.branch.train_clients_one_step = train
    # One output class gives zero KD gradient, isolating calibration and fusion.
    loader = DataLoader(TensorDataset(torch.ones(1, 1), torch.zeros(1, dtype=torch.long)))
    result, _ = hybrid.run([1], [loader, loader], loader, loader, loader, max_rounds=2,
                           batch_size=1, lr=0.1, local_epochs=1, kd_temperature=1, kd_alpha=1)
    assert starts == [2.5]  # (retained 4 + original initialization 1) / 2
    assert result.weight.item() == 0.5  # (2.5 - 4 + 2.5) / 2


def test_zero_update_and_batchnorm(experiment):
    experiment["config"]["bn_policy"] = "frozen"
    eraser = federaser.FedEraser(**experiment)
    start = {**weights(0.1), "bn.running_mean": np.array([0], dtype=np.float32)}
    clients = [{**weights(0.1), "bn.running_mean": np.array([i], dtype=np.float32)}
               for i in range(40)]
    result = eraser.unlearning_step_once([weights(4)] * 40, clients, weights(1), start)
    np.testing.assert_array_equal(result["weight"], start["weight"])
    np.testing.assert_array_equal(result["bn.running_mean"], start["bn.running_mean"])


def test_replay_selection_and_participants(experiment):
    eraser = federaser.FedEraser(**experiment)
    assert eraser.retained_loaders([1], {0: "kept", 1: None}) == {0: "kept"}
    with pytest.raises(ValueError, match="Unknown client"):
        eraser.retained_loaders([5], [[], []])
    with pytest.raises(ValueError, match="Missing loaders"):
        eraser.retained_loaders([1], [None, []])
    eraser.config["unlearn_interval"] = 2
    assert eraser.replay_rounds(None, None) == [1]
    assert eraser.replay_rounds([1, 0], None) == [0, 1]
    eraser.client_updates_history[0][2] = {"weights": weights(8), "sample_size": 99}
    loaders = {0: "kept", 2: "only in first round"}
    first = eraser.replay_round(0, weights(1), loaders, 0.1, 1, first=True)
    assert first["weight"].item() == 6

    def train(global_model, train_loaders, **kwargs):
        assert train_loaders == ["kept"]
        return [weights(5)]

    eraser.train_clients_one_step = train
    second = eraser.replay_round(1, first, loaders, 0.1, 1, first=False)
    assert second["weight"].item() == 2


@pytest.mark.parametrize("settings", [
    {"bn_policy": "frozen"}, {"bn_policy": "pooled_refresh"},
    {"reestimate_bn": False}, {"reestimate_bn": True},
])
def test_bn_affine_and_branch_buffers(experiment, settings):
    experiment["config"].update(settings)
    hybrid = hybrideraser.HybridEraser(**experiment)
    state = bn_state
    result = hybrid.branch.unlearning_step_once([state(7)], [state(4)], state(2), state(3))
    fused = hybrid._aggregate_weights(result, state(12), 0.5)
    for key in state(3):
        if federaser.is_bn_buffer(key):
            np.testing.assert_array_equal(result[key], state(3)[key])
            np.testing.assert_array_equal(fused[key], state(3)[key])
            assert fused[key].dtype == state(3)[key].dtype
        else:
            np.testing.assert_array_equal(result[key], state(8)[key])
            np.testing.assert_array_equal(fused[key], state(10)[key])


@pytest.mark.parametrize("settings", [{}, {"bn_policy": "client_average"},
                                     {"bn_policy": "client_average", "reestimate_bn": True}])
def test_client_average_replay_and_calibration(experiment, settings, monkeypatch):
    experiment["config"].update(settings)
    eraser = federaser.FedEraser(**experiment)
    monkeypatch.setattr(federaser, "refresh_bn_stats", lambda *a, **kw: pytest.fail("extra BN pass"))
    # Unequal sample sizes must not affect the client mean. Client 1 is removed.
    eraser.client_updates_history[0] = {
        cid: {"weights": bn_state(value), "sample_size": size}
        for cid, value, size in [(0, 2, 1), (1, 100, 7), (2, 3, 99)]
    }
    first = eraser.replay_round(0, bn_state(0), {0: object(), 2: object()}, 0.1, 1, first=True)
    assert first["bn.running_mean"].item() == 2.5
    assert first["bn.running_var"].item() == 3.5
    assert first["bn.num_batches_tracked"].item() == 2  # np.round uses ties to even
    assert first["bn.num_batches_tracked"].dtype == np.float32

    eraser.client_updates_history[1] = {cid: {"weights": bn_state(7)} for cid in (0, 2)}
    eraser.aggregation_history[1] = bn_state(2)
    eraser.train_clients_one_step = lambda **kw: [bn_state(4), bn_state(7)]
    result = eraser.replay_round(1, bn_state(3), {0: object(), 2: object()}, 0.1, 1, first=False)
    assert result["bn.running_mean"].item() == 5.5
    assert result["bn.running_var"].item() == 6.5
    assert result["bn.num_batches_tracked"].item() == 6
    assert result["bn.num_batches_tracked"].dtype == np.float32
    # Affine parameters still use the old step length (5) and the new direction.
    assert result["bn.weight"].item() == 8
    assert result["bn.bias"].item() == -8


def test_client_average_syncs_fused_bn_without_data_pass(experiment, monkeypatch):
    def model_init(config):
        net = torch.nn.Sequential()
        net.add_module("bn", torch.nn.BatchNorm1d(1))
        return net

    monkeypatch.setattr(federaser, "model_init", model_init)
    monkeypatch.setattr(hybrideraser, "model_init", model_init)
    monkeypatch.setattr(federaser, "refresh_bn_stats", lambda *a, **kw: pytest.fail("extra BN pass"))
    model = model_init({})
    torch.save(model.state_dict(), experiment["model_path"])
    hybrid = hybrideraser.HybridEraser(**experiment, kd_epochs_per_round=1,
                                      use_dynamic_alpha=False, aggregation_alpha=0.25)
    hybrid.shared_init_weights = federaser.get_model_weights(model)
    hybrid.branch.client_updates_history[0][0]["weights"] = bn_state(7)
    kd = DataLoader(TensorDataset(torch.tensor([[2.], [4.]]), torch.zeros(2, dtype=torch.long)),
                    batch_size=2)
    # No accessible retained data. Only the normal KD forward can update the student.
    fused, _ = hybrid.run([1], [object(), None], kd, kd, kd, 1, 2, 0.1, 1, 1., 1.)
    for branch in (fused, hybrid.student_model):
        assert branch.bn.running_mean.item() == pytest.approx(0.25 * 7 + 0.75 * 0.3)
        assert branch.bn.running_var.item() == pytest.approx(0.25 * 8 + 0.75 * 1.1)
        assert branch.bn.num_batches_tracked.item() == 2  # round(0.25 * 7 + 0.75 * 1)


def test_failure_propagates(experiment):
    eraser = federaser.FedEraser(**experiment)
    del eraser.aggregation_history[1]
    with pytest.raises(ValueError, match="Global model for round 1"):
        eraser.run([1], 1, 0.1, 1, [[], []], [], None, None, 2)
