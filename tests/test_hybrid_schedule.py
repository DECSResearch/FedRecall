"""Algorithm 2 updates weights every step and fuses every fifth step and at the end."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import hybrideraser


@pytest.mark.parametrize("steps, interval, dynamic, fusions", [
    pytest.param(10, None, True, [5, 10], id="default-fuse-every-five-steps"),
    pytest.param(4, 1, True, [1, 2, 3, 4], id="explicit-fuse-every-step"),
    (3, 2, True, [2, 3]),
    (4, 2, True, [2, 4]),
    (3, 5, True, [3]),
    (3, 2, False, [2, 3]),
])
def test_hybrid_schedule(tmp_path, monkeypatch, steps, interval, dynamic, fusions):
    def linear(config):
        return torch.nn.Linear(1, 2, bias=False)

    # Symmetric logits [w, -w] keep the two branch trajectories scalar.
    teacher = linear({})
    with torch.no_grad():
        teacher.weight.copy_(torch.tensor([[-1.], [1.]]))
    rounds = list(range(1, 2 * steps, 2))  # Replay positions differ from history IDs.
    branch = SimpleNamespace(
        global_model=teacher,
        initial_weights=lambda _: {"weight": np.zeros((2, 1), dtype=np.float32)},
        replay_rounds=lambda requested, maximum: rounds,
        retained_loaders=lambda removed, loaders: {0: loaders[0]},
        replay_round=lambda idx, start, *args, **kwargs: {
            "weight": start["weight"] + np.array([[2.], [-2.]], dtype=np.float32)
        },
    )
    monkeypatch.setattr(hybrideraser, "FedEraser", lambda **kwargs: branch)
    monkeypatch.setattr(hybrideraser, "model_init", linear)
    schedule_kwargs = {} if interval is None else {"aggregation_interval": interval}
    hybrid = hybrideraser.HybridEraser(
        "", "", {"dataset": "mnist"}, device="cpu", save_dir=str(tmp_path),
        kd_epochs_per_round=1, use_dynamic_alpha=dynamic, aggregation_alpha=0.25,
        **schedule_kwargs,
    )
    calls = []

    def controller(t, fed_acc, kd_acc):
        calls.append((t, fed_acc, kd_acc))
        return t / 16

    # Record the first parameter as a test metric to check the returned model.
    hybrid._compute_dynamic_alpha = controller
    hybrid._evaluate_performance = lambda model, loader=None: (model.weight[0, 0].item(), 7., 0.)
    val = DataLoader(TensorDataset(torch.ones(1, 1), torch.tensor([0])))
    test = DataLoader(TensorDataset(torch.ones(1, 1), torch.tensor([1])))
    workbook = tmp_path / "hybrid.xlsx"
    result, history = hybrid.run(
        clients_to_remove=[], train_loaders=[val], test_loader=test,
        val_loader=val if dynamic else None, kd_loader=val, max_rounds=steps,
        batch_size=1, lr=1., local_epochs=1, kd_temperature=1., kd_alpha=1.,
        output_excel_path=str(workbook),
    )

    assert history["agg_step"] == fusions
    assert history["agg_round"] == [rounds[t - 1] for t in fusions]
    assert history["round"] == history["agg_round"]
    fed = kd = 0.
    expected_calls, alphas, fused = [], [], []
    for t in range(1, steps + 1):
        fed += 2.
        # One real SGD step at T=1, lr=1 subtracts the class-0 probability gap.
        kd -= 1 / (1 + np.exp(-2 * kd)) - 1 / (1 + np.exp(2))
        assert history["fed_loss"][t - 1] == pytest.approx(fed, abs=1e-6)
        assert history["kd_loss"][t - 1] == pytest.approx(kd, abs=1e-6)
        if dynamic:
            expected_calls.append((t, 100., 100. if kd >= 0 else 0.))
        alpha = t / 16 if dynamic else 0.25
        alphas.append(alpha)
        if t in fusions:
            fed = kd = alpha * fed + (1 - alpha) * kd
            fused.append(fed)

    assert calls == expected_calls
    assert history["fed_val_accuracy"] == ([c[1] for c in calls] if dynamic else [None] * steps)
    assert history["kd_val_accuracy"] == ([c[2] for c in calls] if dynamic else [None] * steps)
    assert history["alpha"] == alphas
    assert history["agg_alpha"] == [alphas[t - 1] for t in fusions]
    assert history["agg_loss"] == pytest.approx(fused, abs=1e-6)
    assert result.weight[0, 0].item() == pytest.approx(fed, abs=1e-6)
    assert history["test_loss"][-1] == history["agg_loss"][-1] == result.weight[0, 0].item()
    torch.testing.assert_close(result.weight, hybrid.student_model.weight)

    sheets = pd.read_excel(workbook, sheet_name=None)
    schedule, merged = sheets["Hybrid_Alpha"], sheets["Hybrid_Aggregation"]
    assert schedule["Round"].tolist() == list(range(1, steps + 1))
    assert schedule["Training Round"].tolist() == [i + 1 for i in rounds]
    assert schedule["Alpha"].tolist() == pytest.approx(alphas)
    assert schedule.loc[schedule["Fused"], "Round"].tolist() == fusions
    assert merged["Round"].tolist() == fusions
    assert merged["Training Round"].tolist() == [rounds[t - 1] + 1 for t in fusions]
    assert merged["Alpha"].tolist() == pytest.approx(history["agg_alpha"])
    assert merged["Test Loss"].tolist() == pytest.approx(fused, abs=1e-6)
