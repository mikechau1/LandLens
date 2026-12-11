import math

import pytest

from landlens.naming import (
    format_run_name,
    iter_ablation_grid,
    parse_run_name,
)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (("resnet18", True, 1.0, 0), "resnet18_aug-on_frac-100_seed-0"),
        (("smallcnn", False, 0.1, 2), "smallcnn_aug-off_frac-10_seed-2"),
        (
            ("resnet18", True, 0.5, 1, "lr3e-4-bs64"),
            "resnet18_aug-on_frac-50_seed-1_tag-lr3e-4-bs64",
        ),
    ],
)
def test_format_run_name(args: tuple, expected: str) -> None:
    assert format_run_name(*args) == expected


def test_round_trip_ablation_grid() -> None:
    for spec in iter_ablation_grid():
        formatted = format_run_name(*spec)
        assert formatted == spec.run_name
        assert parse_run_name(formatted) == spec


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "small_cnn"},
        {"model": "ResNet"},
        {"model": ""},
        {"augment": 1},
        {"data_fraction": 0},
        {"data_fraction": 1.01},
        {"data_fraction": 0.333},
        {"data_fraction": math.nan},
        {"data_fraction": True},
        {"data_fraction": 10**400},
        {"data_fraction": 1e308},
        {"seed": -1},
        {"seed": 2**32},
        {"seed": 1.0},
        {"tag": "A"},
        {"tag": "a_b"},
        {"tag": "-a"},
        {"tag": "v1."},
        {"tag": "v1-"},
    ],
)
def test_format_run_name_rejects_invalid(kwargs: dict) -> None:
    base = {
        "model": "resnet18",
        "augment": True,
        "data_fraction": 1.0,
        "seed": 0,
        "tag": None,
    }
    base.update(kwargs)
    with pytest.raises(ValueError, match="must"):
        format_run_name(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_name",
    [
        "resnet18_aug-on_frac-0_seed-0",
        "resnet18_aug-on_frac-100_seed-01",
        "resnet18_aug-on_frac-101_seed-0",
        "resnet18_aug-on_frac-100_seed-0_tag-v1.",
        "resnet18_aug-on_frac-100_seed-0_tag-v1-",
        "garbage",
    ],
)
def test_parse_run_name_rejects_invalid(bad_name: str) -> None:
    with pytest.raises(ValueError, match="Not a valid run name"):
        parse_run_name(bad_name)


def test_ablation_grid_has_36_unique_runs() -> None:
    specs = list(iter_ablation_grid())
    names = [s.run_name for s in specs]
    assert len(specs) == 36
    assert len(set(names)) == 36
    assert sum(1 for s in specs if s.model == "smallcnn") == 18
    assert sum(1 for s in specs if s.model == "resnet18") == 18
    assert sum(1 for s in specs if s.augment) == 18
    assert sum(1 for s in specs if not s.augment) == 18
