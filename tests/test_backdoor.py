"""Check attack configuration and the trigger seen by KD during evaluation."""
from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import kd
from backdoor import BackdoorTransform, backdoor_eval_kwargs, evaluate_backdoor


def test_backdoor_defaults():
    assert backdoor_eval_kwargs({}) == {
        "trigger_pattern": "square", "trigger_size": 5, "target_label": 7,
        "dataset_name": None, "trigger_color": "white",
    }


@pytest.mark.parametrize("pattern", [None, "sqaure", "dba_dice6_bar7"])
def test_unsupported_trigger_is_rejected(pattern):
    with pytest.raises(ValueError, match="Unsupported trigger pattern"):
        BackdoorTransform(pattern)


@pytest.mark.parametrize("bars", [4, 6])
def test_combined_trigger_matches_individual_bars(bars):
    image = torch.zeros(3, 32, 32)
    combined = BackdoorTransform(f"dba_dice{bars}_all", 3, "svhn")(image)
    parts = image
    for i in range(1, bars + 1):
        parts = BackdoorTransform(f"dba_dice6_bar{i}", 3, "svhn")(parts)
    torch.testing.assert_close(combined, parts)
    assert torch.count_nonzero(combined[0]) == bars * 3
    assert torch.count_nonzero(image) == 0


def test_kd_uses_configured_rgb_trigger_for_baseline_and_epochs(monkeypatch):
    config = dict(dataset="cifar10", backdoor_pattern="cross", backdoor_size=3,
                  backdoor_target=1, kd_lr=0.01, kd_alpha=1., kd_temperature=1.,
                  kd_epochs=1, debug_print_baseline=True)
    loader = DataLoader(TensorDataset(torch.zeros(2, 3, 8, 8), torch.tensor([0, 1])), batch_size=2)
    # Class 1 requires red > 2.5. Normalized CIFAR white is ~2.06, the fallback is 3.
    model = nn.Sequential(nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(3, 2))
    with torch.no_grad():
        model[-1].weight.zero_()
        model[-1].weight[1, 0] = 1.
        model[-1].bias.copy_(torch.tensor([2.5, 0.]))
    assert evaluate_backdoor(model, loader, "cpu", target_label=1) == 100.

    seen = []

    def record(*args, **kwargs):
        seen.append(kwargs)
        return evaluate_backdoor(*args, **kwargs)

    monkeypatch.setattr(kd, "evaluate_backdoor", record)
    _, history = kd.knowledge_distillation(model, deepcopy(model), loader, loader, "cpu", config)
    expected = dict(trigger_pattern="cross", trigger_size=3, target_label=1,
                    dataset_name="cifar10", trigger_color="white")
    assert seen == [expected, expected]
    assert history["backdoor_success_rate"] == [0.]
