"""Reuse CPU workers across the notebook's sequential map-style loaders.

Each logical iterator starts a new epoch on the same physical DataLoader.
Finish or abandon an iterator before opening the next one, including when
switching clients. The next reset discards any prefetched batches left over.
"""

import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, default_collate, get_worker_info


class _BatchRoutes:
    """Only the main process sees this mutable sampler and the loader RNGs."""

    def select(self, index, source):
        # Match DataLoader's base-seed draw before the batch sampler starts
        # consuming the same generator for the epoch's shuffle.
        self.index = index
        self.seed = torch.empty((), dtype=torch.int64).random_(
            generator=source.generator
        ).item()
        self.batches = source.batch_sampler

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        index, seed = self.index, self.seed
        for batch_index, indices in enumerate(self.batches):
            yield index, seed, batch_index, indices


class _BatchDataset(Dataset):
    """One dispatched index represents a whole original minibatch."""

    def __init__(self, datasets):
        self.datasets = datasets

    def __getitem__(self, route):
        index, base_seed, batch_index, indices = route
        worker = get_worker_info()
        if worker is None or worker.id != batch_index % worker.num_workers:
            raise RuntimeError("Shared loading requires ordered round-robin worker dispatch")
        if batch_index < worker.num_workers:
            # Reproduce the fresh PyTorch worker seed and reproducibility.seed_worker.
            # Seed the CPU generator only, without touching CUDA from a worker.
            seed = base_seed + worker.id
            torch.random.default_generator.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed % 2**32)
        dataset = self.datasets[index]
        return default_collate([dataset[i] for i in indices])


def _already_collated(batch):
    return batch


class _LogicalLoader:
    # No worker RNG state survives logically from one epoch to the next.
    persistent_workers = False

    def __init__(self, index, source, pool):
        self._index = index
        self._pool = pool
        self.num_workers = pool.num_workers
        self.pin_memory = pool.pin_memory
        self.dataset = source.dataset
        self.generator = source.generator
        self.batch_sampler = source.batch_sampler

    def __len__(self):
        return len(self.batch_sampler)

    def __iter__(self):
        self._pool.sampler.select(self._index, self)
        return iter(self._pool)

    def close(self):
        # The notebook globals contain reference cycles. Shut down this shared
        # iterator while its queues and pinning thread are still reachable.
        if self._pool._iterator is not None:
            self._pool._iterator._shutdown_workers()
            self._pool._iterator = None


def wrap_loaders(loaders):
    """Preserve loader order, independent generators, samplers and optional None entries."""
    sources = tuple(loaders)
    first = next((source for source in sources if source is not None), None)
    if first is None or first.num_workers == 0:
        # In-process loading already shares the main process's random streams.
        return list(sources)
    for source in sources:
        if source is None:
            continue
        if source.num_workers != first.num_workers or source.pin_memory != first.pin_memory:
            raise ValueError("Shared loaders must agree on worker count and memory pinning")
        if source.generator is None or source.batch_sampler is None:
            raise ValueError("Shared loading needs an explicit generator and a batch sampler")
    datasets = tuple(source.dataset if source is not None else None for source in sources)
    pool = DataLoader(
        _BatchDataset(datasets),
        sampler=_BatchRoutes(),
        batch_size=None,
        collate_fn=_already_collated,
        num_workers=first.num_workers,
        persistent_workers=True,
        pin_memory=first.pin_memory,
        prefetch_factor=2,
        generator=torch.Generator().manual_seed(42),
    )
    return [
        _LogicalLoader(index, source, pool) if source is not None else None
        for index, source in enumerate(sources)
    ]
