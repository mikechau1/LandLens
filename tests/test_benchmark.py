"""Unit tests for DataLoader/model throughput benchmarks and benchmark CLI."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from landlens.data.benchmark import (
    LoaderThroughput,
    measure_loader_throughput,
    measure_model_throughput,
)
from landlens.data.eurosat import CLASS_NAMES
from landlens.data.splits import (
    build_split_spec,
    default_image_dir,
    save_split_spec,
    scan_manifest,
)
from landlens.data.stats import compute_train_stats, save_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "benchmark_dataloader.py"


def _load_script_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("benchmark_dataloader_script", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _tiny_loader(num_samples: int = 32, batch_size: int = 8) -> DataLoader:
    x = torch.randn(num_samples, 3, 16, 16)
    y = torch.arange(num_samples) % 10
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)


def _tiny_model(num_classes: int = 10) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(4, num_classes),
    )


def test_measure_loader_throughput_steady_state_and_warmup_zero() -> None:
    loader = _tiny_loader(num_samples=40, batch_size=8)  # 5 batches

    res = measure_loader_throughput(loader, device="cpu", max_batches=3, warmup_batches=1)
    assert isinstance(res, LoaderThroughput)
    assert res.num_batches == 3
    assert res.num_images == 24
    assert res.seconds > 0.0
    assert res.images_per_sec == pytest.approx(24 / res.seconds)
    assert res.first_batch_seconds >= 0.0

    # warmup_batches=0 measures from batch 1
    res0 = measure_loader_throughput(
        loader, device=torch.device("cpu"), max_batches=2, warmup_batches=0
    )
    assert res0.num_batches == 2
    assert res0.num_images == 16

    # Full pass (max_batches=None)
    res_all = measure_loader_throughput(loader, device="cpu", max_batches=None, warmup_batches=1)
    assert res_all.num_batches == 4
    assert res_all.num_images == 32


def test_measure_loader_throughput_rejects_zero_measured_after_warmup() -> None:
    loader = _tiny_loader(num_samples=8, batch_size=8)  # 1 batch
    with pytest.raises(ValueError, match="leaving 0 measured batches"):
        measure_loader_throughput(loader, device="cpu", max_batches=5, warmup_batches=2)
    # Explicit warmup_batches=0 succeeds for single-batch loaders
    res = measure_loader_throughput(loader, device="cpu", max_batches=5, warmup_batches=0)
    assert res.num_batches == 1
    assert res.num_images == 8


def test_measure_loader_throughput_excludes_iterator_teardown_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Iterator cleanup / worker teardown after the last batch must not inflate elapsed time."""
    from landlens.data import benchmark as bench_mod

    clock = {"t": 0.0}

    def _fake_clock() -> float:
        return clock["t"]

    class _SlowTeardownLoader:
        num_workers = 0
        prefetch_factor = None

        def __iter__(self):
            try:
                for _ in range(2):
                    clock["t"] += 1.0
                    yield torch.zeros(4, 3, 8, 8), torch.zeros(4, dtype=torch.long)
            finally:
                clock["t"] += 10.0  # simulated worker shutdown delay

    monkeypatch.setattr(bench_mod.time, "perf_counter", _fake_clock)
    res = measure_loader_throughput(
        _SlowTeardownLoader(),  # type: ignore[arg-type]
        device="cpu",
        max_batches=1,
        warmup_batches=1,
    )
    assert res.seconds == pytest.approx(1.0)
    assert res.images_per_sec == pytest.approx(4.0)


def test_measure_loader_throughput_validation_and_auto_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loader = _tiny_loader(num_samples=16, batch_size=8)

    with pytest.raises(ValueError, match="max_batches"):
        measure_loader_throughput(loader, max_batches=0)
    with pytest.raises(ValueError, match="max_batches"):
        measure_loader_throughput(loader, max_batches=True)
    with pytest.raises(ValueError, match="warmup_batches"):
        measure_loader_throughput(loader, warmup_batches=-1)
    with pytest.raises(ValueError, match="warmup_batches"):
        measure_loader_throughput(loader, warmup_batches=True)

    empty_loader = DataLoader(
        TensorDataset(torch.empty(0, 3, 8, 8), torch.empty(0, dtype=torch.long))
    )
    with pytest.raises(ValueError, match="zero batches"):
        measure_loader_throughput(empty_loader)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    res = measure_loader_throughput(loader, device="auto", max_batches=1, warmup_batches=0)
    assert res.num_batches == 1


def test_measure_loader_throughput_cuda_sync_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    sync_calls: list[torch.device] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: sync_calls.append(dev))
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *args, **kwargs: self)

    loader = _tiny_loader(num_samples=16, batch_size=8)
    res = measure_loader_throughput(loader, device="cuda:0", max_batches=1, warmup_batches=1)
    assert res.num_batches == 1
    assert len(sync_calls) >= 3


def test_measure_model_throughput_cpu_and_validation() -> None:
    model = _tiny_model(num_classes=10)
    ips = measure_model_throughput(
        model,
        batch_size=4,
        image_size=16,
        num_classes=10,
        device="cpu",
        steps=2,
        warmup=1,
    )
    assert ips > 0.0

    with pytest.raises(ValueError, match="batch_size"):
        measure_model_throughput(model, batch_size=0, image_size=16)
    with pytest.raises(ValueError, match="image_size"):
        measure_model_throughput(model, batch_size=4, image_size=0)
    with pytest.raises(ValueError, match="num_classes"):
        measure_model_throughput(model, batch_size=4, image_size=16, num_classes=1)
    with pytest.raises(ValueError, match="steps"):
        measure_model_throughput(model, batch_size=4, image_size=16, steps=0)
    with pytest.raises(ValueError, match="warmup"):
        measure_model_throughput(model, batch_size=4, image_size=16, warmup=-1)


def _make_cli_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    data_root = tmp_path / "data"
    img_dir = default_image_dir(data_root)
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = img_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(10):
            arr = np.full((64, 64, 3), (cls_idx * 20 + i) % 256, dtype=np.uint8)
            arr[0, 0, :] = (255 - cls_idx * 10) % 256
            Image.fromarray(arr, mode="RGB").save(
                cls_dir / f"{cls_name}_{i:04d}.jpg",
                format="JPEG",
            )
    manifest = scan_manifest(img_dir)
    spec = build_split_spec(manifest, seed=42)
    split_path = tmp_path / "split.json"
    save_split_spec(spec, split_path)
    stats = compute_train_stats(spec, manifest, img_dir, split_file=split_path.as_posix())
    stats_path = tmp_path / "stats.json"
    save_stats(stats, stats_path)
    return data_root, split_path, stats_path


def test_benchmark_cli_main_runs_and_writes_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script = _load_script_module()
    data_root, split_path, stats_path = _make_cli_fixture(tmp_path)
    json_out = tmp_path / "out" / "bench.json"

    rc = script.main(
        [
            "--config",
            str(REPO_ROOT / "configs" / "base.yaml"),
            "--data-root",
            str(data_root),
            "--split-path",
            str(split_path),
            "--stats-path",
            str(stats_path),
            "--workers",
            "0",
            "--image-sizes",
            "64",
            "--max-batches",
            "2",
            "--warmup-batches",
            "1",
            "--model-steps",
            "1",
            "--model-warmup",
            "0",
            "--device",
            "cpu",
            "-o",
            "train.batch_size=8",
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "Benchmarking EuroSAT DataLoader" in captured.out
    assert "ratio=" in captured.out

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["device"] == "cpu"
    assert payload["batch_size"] == 8
    assert len(payload["results"]) == 1
    assert payload["results"][0]["image_size"] == 64
    assert payload["results"][0]["num_workers"] == 0
    assert payload["results"][0]["images_per_sec"] > 0.0
    assert payload["results"][0]["model_images_per_sec"] > 0.0

    # Also verify --model-steps 0 skips model timing
    rc_nomodel = script.main(
        [
            "--config",
            str(REPO_ROOT / "configs" / "base.yaml"),
            "--data-root",
            str(data_root),
            "--split-path",
            str(split_path),
            "--stats-path",
            str(stats_path),
            "--workers",
            "0",
            "--image-sizes",
            "64",
            "--max-batches",
            "2",
            "--model-steps",
            "0",
            "--device",
            "cpu",
            "-o",
            "train.batch_size=8",
        ]
    )
    assert rc_nomodel == 0

    # Error handling returns exit code 2
    rc_err = script.main(
        [
            "--config",
            str(tmp_path / "nonexistent.yaml"),
        ]
    )
    assert rc_err == 2
    assert "Error:" in capsys.readouterr().err

    rc_data_err = script.main(
        [
            "--config",
            str(REPO_ROOT / "configs" / "base.yaml"),
            "--data-root",
            str(tmp_path / "missing_root"),
            "--workers",
            "0",
            "--image-sizes",
            "64",
            "--model-steps",
            "0",
            "--device",
            "cpu",
        ]
    )
    assert rc_data_err == 2
    assert "Error:" in capsys.readouterr().err

    # Invalid numeric flags exit 2 cleanly before running model benchmark
    assert script.main(["--max-batches", "0"]) == 2
    assert script.main(["--warmup-batches", "-1"]) == 2
    assert script.main(["--repeats", "0"]) == 2


def test_benchmark_cli_cuda_unavailable_exits_2(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script = _load_script_module()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    rc = script.main(["--device", "cuda", "--model-steps", "0"])
    assert rc == 2
    assert "CUDA is not available" in capsys.readouterr().err

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    rc_ord = script.main(["--device", "cuda:3", "--model-steps", "0"])
    assert rc_ord == 2
    assert "ordinal 3" in capsys.readouterr().err
