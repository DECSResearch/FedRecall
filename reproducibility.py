"""Random streams for the training and unlearning stages in main.ipynb."""

import hashlib
import random
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


def partition_signature(partitions, validation_indices) -> str:
    """Fingerprint original sample IDs, including split boundaries and ordering."""
    digest = hashlib.sha256()

    def record(indices):
        ids = np.asarray(indices, dtype="<i8")
        digest.update(len(ids).to_bytes(8, "little"))
        digest.update(ids.tobytes())

    record(validation_indices)
    for part in partitions:
        ids = np.asarray(part.indices, dtype=np.int64)
        parent = part.dataset
        while isinstance(parent, Subset):
            ids = np.asarray(parent.indices)[ids]
            parent = parent.dataset
        record(ids)
    return digest.hexdigest()


def seed_worker(worker_id: int) -> None:
    """PyTorch derives this seed from the loader's generator on each new iterator."""
    seed = torch.initial_seed()
    random.seed(seed)
    np.random.seed(seed % 2**32)


def reset_random_state(seed: int, loaders: Iterable[DataLoader] = ()) -> None:
    """Restart a stage with the same process and per-loader streams as a standalone run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # Seeds the CPU and all CUDA devices.

    # Keep the generator objects shared by each DataLoader and its RandomSampler.
    # Replacing loader.generator would leave the sampler on the previous stream.
    for index, loader in enumerate(loaders, start=1):
        if loader.persistent_workers or loader.generator is None:
            raise ValueError("Each loader needs a dedicated generator and non-persistent workers")
        loader.generator.manual_seed(seed + index)
