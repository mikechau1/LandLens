import importlib.util
import sys
from pathlib import Path

import pytest

from landlens.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_print_config_module():
    script_path = REPO_ROOT / "scripts" / "print_config.py"
    spec = importlib.util.spec_from_file_location("print_config_script", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_print_config_round_trips_stdout(
    configs_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_print_config_module()
    code = mod.main(
        [
            "--config",
            str(configs_dir / "resnet18.yaml"),
            "-o",
            "seed=1",
            "-o",
            "logging.tag=lr3e-4-bs64",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "# run_name: resnet18_aug-on_frac-100_seed-1_tag-lr3e-4-bs64" in out
    assert "# run_dir:" in out

    saved = tmp_path / "printed.yaml"
    saved.write_text(out, encoding="utf-8")
    reloaded = load_config(saved)
    assert reloaded == load_config(
        configs_dir / "resnet18.yaml",
        overrides=["seed=1", "logging.tag=lr3e-4-bs64"],
    )


def test_print_config_unknown_key_exits_2(
    configs_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_print_config_module()
    code = mod.main(
        [
            "--config",
            str(configs_dir / "base.yaml"),
            "-o",
            "optimizer.learning_rate=1",
        ]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "did you mean 'lr'" in err


def test_print_config_oversized_int_exits_2(
    configs_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_print_config_module()
    huge = "9" * 400
    code = mod.main(
        [
            "--config",
            str(configs_dir / "base.yaml"),
            "-o",
            f"optimizer.lr={huge}",
        ]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "optimizer.lr" in err
