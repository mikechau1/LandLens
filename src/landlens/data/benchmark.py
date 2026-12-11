"""DataLoader and model training-step throughput benchmarking utilities."""

import time
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class LoaderThroughput:
    """Measured DataLoader throughput and first-batch latency."""

    num_images: int
    num_batches: int
    seconds: float
    images_per_sec: float
    first_batch_seconds: float


def _resolve_device(device: torch.device | str) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_loader_throughput(
    loader: DataLoader[Any],
    *,
    device: torch.device | str = "cpu",
    max_batches: int | None = None,
    warmup_batches: int = 1,
) -> LoaderThroughput:
    """Measure steady-state ``images_per_sec`` and first-batch latency of ``loader``."""
    if max_batches is not None and (isinstance(max_batches, bool) or max_batches < 1):
        raise ValueError(f"max_batches must be None or an int >= 1, got {max_batches!r}")
    if isinstance(warmup_batches, bool) or warmup_batches < 0:
        raise ValueError(f"warmup_batches must be an int >= 0, got {warmup_batches!r}")

    target = _resolve_device(device)
    is_cuda = target.type == "cuda"

    _sync_device(target)
    t_start = time.perf_counter()
    first_batch_seconds = 0.0
    t_steady_start: float | None = None

    total_batches = 0
    total_images = 0
    measured_batches = 0
    measured_images = 0

    for images, labels in loader:
        images = images.to(target, non_blocking=is_cuda)
        labels = labels.to(target, non_blocking=is_cuda)
        _sync_device(target)
        now = time.perf_counter()

        batch_size = int(images.shape[0])
        total_batches += 1
        total_images += batch_size

        if total_batches == 1:
            first_batch_seconds = now - t_start

        if total_batches <= warmup_batches:
            if total_batches == warmup_batches:
                t_steady_start = now
            continue

        if t_steady_start is None:
            t_steady_start = t_start

        measured_batches += 1
        measured_images += batch_size
        if max_batches is not None and measured_batches >= max_batches:
            break

    if total_batches == 0:
        raise ValueError("DataLoader yielded zero batches")

    t_end = time.perf_counter()
    if measured_batches > 0 and t_steady_start is not None:
        elapsed = max(t_end - t_steady_start, 1e-9)
        num_batches = measured_batches
        num_images = measured_images
    else:
        elapsed = max(t_end - t_start, 1e-9)
        num_batches = total_batches
        num_images = total_images

    return LoaderThroughput(
        num_images=num_images,
        num_batches=num_batches,
        seconds=elapsed,
        images_per_sec=num_images / elapsed,
        first_batch_seconds=first_batch_seconds,
    )


def measure_model_throughput(
    model: nn.Module,
    *,
    batch_size: int,
    image_size: int,
    num_classes: int = 10,
    device: torch.device | str = "cpu",
    steps: int = 20,
    warmup: int = 5,
) -> float:
    """Measure forward + backward + SGD step ``images_per_sec`` on synthetic tensors."""
    if isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    if isinstance(image_size, bool) or image_size < 1:
        raise ValueError(f"image_size must be >= 1, got {image_size!r}")
    if isinstance(num_classes, bool) or num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes!r}")
    if isinstance(steps, bool) or steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps!r}")
    if isinstance(warmup, bool) or warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup!r}")

    target = _resolve_device(device)
    model = model.to(target)
    model.train()

    inputs = torch.randn(batch_size, 3, image_size, image_size, device=target)
    targets = torch.randint(0, num_classes, (batch_size,), device=target)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    def _run_step() -> None:
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

    for _ in range(warmup):
        _run_step()
    _sync_device(target)

    t0 = time.perf_counter()
    for _ in range(steps):
        _run_step()
    _sync_device(target)
    elapsed = max(time.perf_counter() - t0, 1e-9)
    return (steps * batch_size) / elapsed
