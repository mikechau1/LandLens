"""Tests for scripts/probe_input_size.py (latency path only; fine-tuning needs the dataset)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "probe_input_size_script", REPO_ROOT / "scripts" / "probe_input_size.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_latency_probe_reports_maps_and_writes_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_script()
    out = tmp_path / "probe.json"

    code = mod.main(
        [
            "--sizes",
            "32",
            "64",
            "--iters",
            "2",
            "--warmup",
            "1",
            "--threads",
            "1",
            "--skip-accuracy",
            "--json-out",
            str(out),
        ]
    )

    assert code == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert [row["image_size"] for row in result["latency"]] == [32, 64]
    assert result["latency"][1]["gradcam_map"] == {"layer3": [4, 4], "layer4": [2, 2]}
    for row in result["latency"]:
        assert 0 < row["forward_ms"]["p50"] <= row["forward_ms"]["p95"]
        assert row["forward_backward_ms"]["p50"] > 0
    assert result["accuracy"] == []
    assert result["summary"] == {}
    assert "latency size=64" in capsys.readouterr().out


def test_rejects_tiny_sizes(capsys: pytest.CaptureFixture[str]) -> None:
    assert _load_script().main(["--sizes", "16", "--skip-accuracy"]) == 2
    assert "--sizes" in capsys.readouterr().err
