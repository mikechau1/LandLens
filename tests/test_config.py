import dataclasses
from pathlib import Path

import pytest

from landlens.config import Config, ConfigError, load_config, save_config
from landlens.naming import parse_run_name

SHIPPED_CONFIGS = [
    "base.yaml",
    "smallcnn.yaml",
    "resnet18.yaml",
    "ablation_example.yaml",
    "smoke.yaml",
]


def test_base_yaml_matches_dataclass_defaults(configs_dir: Path) -> None:
    assert load_config(configs_dir / "base.yaml") == Config()


@pytest.mark.parametrize("filename", SHIPPED_CONFIGS)
def test_all_shipped_configs_load(configs_dir: Path, filename: str) -> None:
    cfg = load_config(configs_dir / filename)
    spec = parse_run_name(cfg.run_name)
    assert spec.model == cfg.model.name
    assert spec.augment is cfg.augmentation.enabled
    assert spec.data_fraction == pytest.approx(cfg.data.train_fraction)
    assert spec.seed == cfg.seed
    assert spec.tag == cfg.logging.tag


def test_base_inheritance_chain(configs_dir: Path) -> None:
    cfg = load_config(configs_dir / "ablation_example.yaml")
    assert cfg.model.name == "resnet18"
    assert cfg.model.pretrained is True
    assert cfg.optimizer.lr == pytest.approx(3e-4)
    assert cfg.augmentation.enabled is False
    assert cfg.data.train_fraction == pytest.approx(0.1)
    assert cfg.seed == 1
    assert cfg.logging.experiment == "ablation"
    assert cfg.run_name == "resnet18_aug-off_frac-10_seed-1"


def test_overrides_types(configs_dir: Path) -> None:
    cfg = load_config(
        configs_dir / "base.yaml",
        overrides=[
            "train.epochs=5",
            "augmentation.enabled=false",
            "optimizer.lr=3e-4",
            "logging.tag=lr3e-4",
            "train.early_stopping_patience=5",
        ],
    )
    assert type(cfg.train.epochs) is int
    assert cfg.train.epochs == 5
    assert cfg.augmentation.enabled is False
    assert type(cfg.optimizer.lr) is float
    assert cfg.optimizer.lr == pytest.approx(0.0003)
    assert type(cfg.logging.tag) is str
    assert cfg.logging.tag == "lr3e-4"
    assert type(cfg.train.early_stopping_patience) is int
    assert cfg.train.early_stopping_patience == 5


def test_scientific_notation_in_yaml_file(tmp_path: Path) -> None:
    cfg_file = tmp_path / "sci.yaml"
    cfg_file.write_text("optimizer: {lr: 1e-3}\n", encoding="utf-8")
    cfg = load_config(cfg_file)
    assert type(cfg.optimizer.lr) is float
    assert cfg.optimizer.lr == pytest.approx(0.001)


@pytest.mark.parametrize("override", ["logging.tag=", "logging.tag=null"])
def test_override_to_null(configs_dir: Path, override: str) -> None:
    cfg = load_config(configs_dir / "base.yaml", overrides=["logging.tag=v1", override])
    assert cfg.logging.tag is None


def test_unknown_key_rejected_with_suggestion(configs_dir: Path) -> None:
    with pytest.raises(ConfigError, match="did you mean 'lr'"):
        load_config(configs_dir / "base.yaml", overrides=["optimizer.learning_rate=1"])
    with pytest.raises(ConfigError, match="did you mean 'epochs'"):
        load_config(configs_dir / "base.yaml", overrides=["train.epocs=5"])


@pytest.mark.parametrize(
    "override",
    [
        "train.epochs=1.5",
        "train.epochs=true",
        "augmentation.enabled=1",
        "model.name=vgg",
        "data.split_ratios=[0.5,0.5]",
        "optimizer.lr=abc",
        "optimizer.lr=.inf",
    ],
)
def test_wrong_type_rejected(configs_dir: Path, override: str) -> None:
    with pytest.raises(ConfigError):
        load_config(configs_dir / "base.yaml", overrides=[override])


@pytest.mark.parametrize(
    "override",
    [
        "data.train_fraction=0",
        "data.train_fraction=1.5",
        "data.train_fraction=0.333",
        "optimizer.lr=0",
        "train.batch_size=0",
        "train.warmup_epochs=30",
        "train.device=gpu",
        "seed=-1",
        "logging.experiment=Bad Name",
        "logging.tag=Has_Underscore",
        "data.split_ratios=[0.7,0.2,0.2]",
    ],
)
def test_validation_rules(configs_dir: Path, override: str) -> None:
    with pytest.raises(ConfigError):
        load_config(configs_dir / "base.yaml", overrides=[override])


def test_smallcnn_cannot_be_pretrained(configs_dir: Path) -> None:
    with pytest.raises(ConfigError, match="smallcnn"):
        load_config(configs_dir / "smallcnn.yaml", overrides=["model.pretrained=true"])


@pytest.mark.parametrize("bad_override", ["train.epochs", "=5", "a..b=1", "_base_=base.yaml"])
def test_malformed_override(configs_dir: Path, bad_override: str) -> None:
    with pytest.raises(ConfigError):
        load_config(configs_dir / "base.yaml", overrides=[bad_override])


def test_circular_base_detected(tmp_path: Path) -> None:
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    a.write_text("_base_: b.yaml\nseed: 1\n", encoding="utf-8")
    b.write_text("_base_: a.yaml\nseed: 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="circular"):
        load_config(a)


def test_non_mapping_yaml_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "list.yaml"
    bad.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(bad)


def test_save_load_round_trip(configs_dir: Path, tmp_path: Path) -> None:
    cfg = load_config(
        configs_dir / "resnet18.yaml",
        overrides=["seed=2", "data.train_fraction=0.5", "logging.tag=lr3e-4-bs64"],
    )
    out = tmp_path / "resolved" / "config.yaml"
    save_config(cfg, out)
    raw_text = out.read_text(encoding="utf-8")
    assert "!!python/tuple" not in raw_text
    assert load_config(out) == cfg


def test_config_is_frozen() -> None:
    cfg = Config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.seed = 1  # type: ignore[misc]


def test_run_dir_and_checkpoint_dir(configs_dir: Path) -> None:
    cfg = load_config(configs_dir / "ablation_example.yaml")
    assert cfg.run_dir == Path("runs/ablation") / cfg.run_name
    assert cfg.checkpoint_dir == Path("checkpoints/ablation") / cfg.run_name


def test_with_overrides_does_not_mutate() -> None:
    original = Config()
    updated = original.with_overrides("seed=7", "train.epochs=5", "logging.tag=quick")
    assert original.seed == 0
    assert original.train.epochs == 30
    assert original.logging.tag is None
    assert updated.seed == 7
    assert updated.train.epochs == 5
    assert updated.logging.tag == "quick"


def test_duplicate_yaml_keys_rejected(tmp_path: Path) -> None:
    top_dup = tmp_path / "top_dup.yaml"
    top_dup.write_text("seed: 1\nseed: 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"duplicate YAML key 'seed'"):
        load_config(top_dup)

    nested_dup = tmp_path / "nested_dup.yaml"
    nested_dup.write_text("optimizer:\n  lr: 1.0e-3\n  lr: 3.0e-4\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r":3:.*duplicate YAML key 'lr'"):
        load_config(nested_dup)


def test_base_child_override_allowed_with_unique_key_loader(tmp_path: Path) -> None:
    parent = tmp_path / "parent.yaml"
    child = tmp_path / "child.yaml"
    parent.write_text("seed: 1\noptimizer: {lr: 1.0e-3}\n", encoding="utf-8")
    child.write_text("_base_: parent.yaml\nseed: 2\noptimizer: {lr: 3.0e-4}\n", encoding="utf-8")
    cfg = load_config(child)
    assert cfg.seed == 2
    assert cfg.optimizer.lr == pytest.approx(3e-4)


def test_oversized_integer_rejected_as_config_error(configs_dir: Path) -> None:
    huge = "9" * 400
    with pytest.raises(ConfigError, match="finite float"):
        load_config(configs_dir / "base.yaml", overrides=[f"optimizer.lr={huge}"])
    with pytest.raises(ConfigError, match="finite float"):
        load_config(configs_dir / "base.yaml", overrides=[f"data.train_fraction={huge}"])


@pytest.mark.parametrize("reserved", ["con", "nul", "prn", "aux", "com1", "lpt9"])
def test_windows_reserved_experiment_name_rejected(configs_dir: Path, reserved: str) -> None:
    with pytest.raises(ConfigError, match="reserved Windows device name"):
        load_config(configs_dir / "base.yaml", overrides=[f"logging.experiment={reserved}"])


def test_eurosat_num_classes_must_be_10(configs_dir: Path) -> None:
    with pytest.raises(ConfigError, match="must be 10"):
        load_config(configs_dir / "base.yaml", overrides=["model.num_classes=5"])


def test_null_section_and_unknown_section_rejected(tmp_path: Path, configs_dir: Path) -> None:
    null_sec = tmp_path / "null_sec.yaml"
    null_sec.write_text("augmentation: null\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="expected a mapping"):
        load_config(null_sec)
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(configs_dir / "base.yaml", overrides=["foo.bar=1"])


def test_absolute_base_path_loads(tmp_path: Path, configs_dir: Path) -> None:
    base_abs = (configs_dir / "base.yaml").resolve()
    child = tmp_path / "abs_child.yaml"
    child.write_text(f"_base_: {base_abs.as_posix()}\nseed: 9\n", encoding="utf-8")
    assert load_config(child).seed == 9


def test_yaml_merge_anchor_supported_and_unhashable_key_rejected(tmp_path: Path) -> None:
    merge_cfg = tmp_path / "merge_key.yaml"
    merge_cfg.write_text(
        "seed: 4\noptimizer:\n  <<: {name: sgd, lr: 1.0e-2}\n  lr: 5.0e-3\n",
        encoding="utf-8",
    )
    cfg = load_config(merge_cfg)
    assert cfg.optimizer.name == "sgd"
    assert cfg.optimizer.lr == pytest.approx(5e-3)

    unhashable = tmp_path / "unhashable.yaml"
    unhashable.write_text("[1, 2]: value\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="unhashable YAML mapping key"):
        load_config(unhashable)

    dup_in_merge = tmp_path / "dup_in_merge.yaml"
    dup_in_merge.write_text("optimizer: {<<: {lr: 0.01, lr: 0.02}}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"duplicate YAML key 'lr'"):
        load_config(dup_in_merge)
