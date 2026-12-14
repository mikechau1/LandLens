import os
import random

import numpy as np
import pytest
import torch

from landlens.seed import (
    CUBLAS_WORKSPACE_CONFIG,
    make_generator,
    seed_worker,
    seeded_loader_kwargs,
    set_seed,
)


def test_set_seed_reproduces_python_numpy_torch_draws() -> None:
    set_seed(5)
    py_a = random.random()
    np_a = np.random.rand(3)  # noqa: NPY002
    pt_a = torch.rand(3)

    set_seed(5)
    py_b = random.random()
    np_b = np.random.rand(3)  # noqa: NPY002
    pt_b = torch.rand(3)

    assert py_a == py_b
    assert np.array_equal(np_a, np_b)
    assert torch.equal(pt_a, pt_b)

    set_seed(6)
    assert random.random() != py_a
    assert not np.array_equal(np.random.rand(3), np_a)  # noqa: NPY002
    assert not torch.equal(torch.rand(3), pt_a)


def test_set_seed_sets_env_and_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    returned = set_seed(3)
    assert returned == 3
    assert os.environ["PYTHONHASHSEED"] == "3"
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == CUBLAS_WORKSPACE_CONFIG
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.is_deterministic_algorithms_warn_only_enabled()


def test_set_seed_respects_existing_cublas_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    set_seed(42, deterministic=True)
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"


def test_set_seed_non_deterministic_mode() -> None:
    set_seed(11, deterministic=False)
    assert torch.backends.cudnn.deterministic is False
    assert torch.backends.cudnn.benchmark is True
    assert not torch.are_deterministic_algorithms_enabled()


@pytest.mark.parametrize("bad_seed", [-1, 2**32, 1.5, True, "1"])
def test_set_seed_rejects_invalid(bad_seed: object) -> None:
    with pytest.raises(ValueError, match="seed must be an int"):
        set_seed(bad_seed)  # type: ignore[arg-type]


def test_make_generator_reproducible() -> None:
    a = torch.randperm(10, generator=make_generator(1))
    b = torch.randperm(10, generator=make_generator(1))
    c = torch.randperm(10, generator=make_generator(2))
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_seed_worker_seeds_numpy_and_random() -> None:
    torch.manual_seed(99)
    seed_worker(0)
    py_a = random.random()
    np_a = np.random.rand(4)  # noqa: NPY002

    torch.manual_seed(99)
    seed_worker(0)
    py_b = random.random()
    np_b = np.random.rand(4)  # noqa: NPY002

    assert py_a == py_b
    assert np.array_equal(np_a, np_b)


def test_seeded_loader_kwargs_keys() -> None:
    kwargs = seeded_loader_kwargs(7)
    assert set(kwargs.keys()) == {"worker_init_fn", "generator"}
    assert kwargs["worker_init_fn"] is seed_worker
    assert isinstance(kwargs["generator"], torch.Generator)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA device")
def test_set_seed_reproduces_cuda_draws() -> None:
    set_seed(5)
    a = torch.rand(8, device="cuda")
    set_seed(5)
    b = torch.rand(8, device="cuda")
    set_seed(6)
    c = torch.rand(8, device="cuda")

    assert torch.equal(a, b)
    assert not torch.equal(a, c)
