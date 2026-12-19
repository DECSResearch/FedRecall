"""Small synthetic checks for the training, validation and KD partitions."""
import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from backdoor import BackdoorAttack
from data_preprocess import Cutout, create_dirichlet_splits, select_kd_clients, validation_split


def test_dirichlet_preserves_seeded_notebook_split(monkeypatch):
    # Nonconsecutive labels and unsorted original indices, with 1, 4, 9, 10 held out.
    labels = np.array([3, 7] * 8)
    pool = [5, 14, 2, 7, 11, 6, 0, 3, 8, 13, 15, 12]
    rng = np.random.RandomState(17)
    monkeypatch.setattr(np.random, "shuffle", rng.shuffle)
    monkeypatch.setattr(np.random, "dirichlet", rng.dirichlet)
    parts = create_dirichlet_splits(range(16), 3, .5, indices=pool, labels=labels)
    # Original notebook shuffles each class before drawing the proportions.
    assert [p.indices for p in parts] == [[6, 0, 8, 11, 3], [14, 12, 7], [2, 5, 15, 13]]
    assert sorted(i for p in parts for i in p.indices) == sorted(pool)


def test_dirichlet_retries_empty_client(monkeypatch):
    data = TensorDataset(torch.arange(8))
    data.targets = torch.tensor([3, 7] * 4)
    draws = iter([[[.1, .9]] * 2, [[.5, .5]] * 2])
    monkeypatch.setattr(np.random, "dirichlet", lambda *args: next(draws))
    monkeypatch.setattr(np.random, "shuffle", lambda ids: None)
    parts = create_dirichlet_splits(data, 2, .5)
    assert [p.indices for p in parts] == [[0, 2, 1, 3], [4, 6, 5, 7]]


def test_kd_positions_skip_removed_and_poisoned_clients():
    parts = [TensorDataset(torch.zeros(1, 1, 8, 8), torch.tensor([0])) for _ in range(4)]
    parts[2] = BackdoorAttack().poison_dataset(parts[2])
    assert select_kd_clients(parts, [0], [1, 0]) == [3, 1]
    assert select_kd_clients(parts, [0, 1, 3], [0]) == []
    with pytest.raises(ValueError, match="Duplicate"):
        select_kd_clients(parts, [0], [0, 0])


def test_validation_uses_training_samples_and_test_transform_only():
    class Samples:
        def __init__(self, values, transform):
            self.values, self.transform = values, transform

        def __getitem__(self, i):
            return self.transform(self.values[i])

    train = Samples([1, 2, 3], lambda x: x + 100)
    test = Samples([10, 20, 30], lambda x: x * 2)
    val = validation_split(train, test, [2, 0])
    assert [val[0], val[1]] == [6, 2]
    assert train[2] == 103


def test_cutout_applies_each_hole_without_changing_input(monkeypatch):
    coords = iter([2, 2, 5, 5])
    monkeypatch.setattr(np.random, "randint", lambda _: next(coords))
    image = torch.ones(3, 7, 7)
    expected = image.clone()
    expected[:, 1:4, 1:4] = 0
    expected[:, 4:7, 4:7] = 0
    torch.testing.assert_close(Cutout(2, 3)(image), expected)
    torch.testing.assert_close(Cutout(0, 3)(image), torch.ones_like(image))
    assert torch.all(image == 1)
