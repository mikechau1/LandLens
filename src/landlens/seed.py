"""Global seeding and DataLoader reproducibility helpers."""

import os
import random
from typing import Any

import numpy as np
import torch

from landlens._validation import check_seed

CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def set_seed(seed: int, deterministic: bool = True) -> int:
    """Seed Python, NumPy and PyTorch (CPU + all CUDA devices) and set determinism flags.

    Notes:
        * ``PYTHONHASHSEED`` only affects spawned child processes (``spawn`` start
          method only; ``fork`` workers inherit the parent's hash seed). Hash
          randomisation of the current interpreter is fixed at startup.
        * ``CUBLAS_WORKSPACE_CONFIG`` must be set before the first cuBLAS call to make
          CUDA matmuls deterministic; we ``setdefault`` it so a user value wins. Call
          ``set_seed`` at the very start of a run, before any CUDA work.
        * ``warn_only=True``: ops without a deterministic implementation (e.g.
          ``adaptive_avg_pool2d_backward_cuda`` in ResNet) warn instead of raising.
    """
    check_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # lazy & safe without CUDA

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_CONFIG)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.use_deterministic_algorithms(False)
    return seed


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: derive NumPy/random seeds from torch's per-worker seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)  # noqa: NPY002
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """CPU ``torch.Generator`` for DataLoader shuffling / sampler reproducibility."""
    check_seed(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def seeded_loader_kwargs(seed: int) -> dict[str, Any]:
    """Return keyword arguments for deterministic PyTorch ``DataLoader`` construction."""
    return {"worker_init_fn": seed_worker, "generator": make_generator(seed)}
