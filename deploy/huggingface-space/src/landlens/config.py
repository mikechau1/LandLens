"""Typed YAML experiment configuration with ``_base_`` inheritance and CLI overrides."""

import copy
import dataclasses
import difflib
import math
import re
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NoReturn, Union, get_args, get_origin, get_type_hints

import yaml

from landlens._validation import check_seed
from landlens.naming import TAG_RE, format_run_name, fraction_to_percent

BASE_KEY = "_base_"

_DEVICE_RE = re.compile(r"^(auto|cpu|cuda(:\d+)?)$")
_EXPERIMENT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_WINDOWS_RESERVED_NAMES = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)

_VALID_MODELS = ("smallcnn", "resnet18")
_VALID_DATASETS = ("eurosat_rgb",)
_DATASET_NUM_CLASSES: dict[str, int] = {"eurosat_rgb": 10}
_VALID_NORMALIZATIONS = ("train_stats", "imagenet")
_VALID_OPTIMIZERS = ("adamw", "adam", "sgd")
_VALID_SCHEDULERS = ("none", "cosine", "step")


class ConfigError(ValueError):
    """Raised when loading, merging, coercing, or validating a LandLens config fails."""


def _fail(path: str, msg: str) -> NoReturn:
    raise ConfigError(f"{path}: {msg}")


def _check_int(value: Any, path: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(path, f"expected int, got {value!r}")
    if min_value is not None and value < min_value:
        _fail(path, f"must be >= {min_value}, got {value!r}")
    return value


def _check_float(
    value: Any,
    path: str,
    *,
    min_value: float | None = None,
    min_exclusive: bool = False,
    max_value: float | None = None,
    max_exclusive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        _fail(path, f"expected a finite float, got {value!r}")
    try:
        val = float(value)
    except OverflowError:
        _fail(path, f"expected a finite float, got {value!r}")
    if not math.isfinite(val):
        _fail(path, f"expected a finite float, got {value!r}")
    if min_value is not None:
        if min_exclusive and not val > min_value:
            _fail(path, f"must be > {min_value}, got {value!r}")
        if not min_exclusive and not val >= min_value:
            _fail(path, f"must be >= {min_value}, got {value!r}")
    if max_value is not None:
        if max_exclusive and not val < max_value:
            _fail(path, f"must be < {max_value}, got {value!r}")
        if not max_exclusive and not val <= max_value:
            _fail(path, f"must be <= {max_value}, got {value!r}")
    return val


def _check_nonempty_str(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(path, f"must be a non-empty string, got {value!r}")
    return value


def _check_seed_field(value: Any, path: str) -> int:
    try:
        return check_seed(value, path)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


@dataclass(frozen=True)
class ModelConfig:
    """Model architecture configuration."""

    name: Literal["smallcnn", "resnet18"] = "resnet18"
    pretrained: bool = True
    num_classes: int = 10
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.name not in _VALID_MODELS:
            _fail("model.name", f"expected one of {list(_VALID_MODELS)}, got {self.name!r}")
        if not isinstance(self.pretrained, bool):
            _fail("model.pretrained", f"expected bool, got {self.pretrained!r}")
        if self.name == "smallcnn" and self.pretrained:
            _fail("model.pretrained", "smallcnn cannot be pretrained")
        _check_int(self.num_classes, "model.num_classes", min_value=2)
        _check_float(
            self.dropout,
            "model.dropout",
            min_value=0.0,
            max_value=1.0,
            max_exclusive=True,
        )


@dataclass(frozen=True)
class DataConfig:
    """Dataset, split, and loader configuration."""

    dataset: Literal["eurosat_rgb"] = "eurosat_rgb"
    root: str = "data"
    image_size: int = 64
    split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15)
    split_seed: int = 42
    train_fraction: float = 1.0
    normalization: Literal["train_stats", "imagenet"] = "train_stats"
    num_workers: int = 4

    def __post_init__(self) -> None:
        if self.dataset not in _VALID_DATASETS:
            _fail("data.dataset", f"expected one of {list(_VALID_DATASETS)}, got {self.dataset!r}")
        _check_nonempty_str(self.root, "data.root")
        _check_int(self.image_size, "data.image_size", min_value=8)
        if not isinstance(self.split_ratios, tuple) or len(self.split_ratios) != 3:
            _fail("data.split_ratios", f"expected a 3-tuple of floats, got {self.split_ratios!r}")
        for idx, ratio in enumerate(self.split_ratios):
            _check_float(
                ratio,
                f"data.split_ratios[{idx}]",
                min_value=0.0,
                min_exclusive=True,
                max_value=1.0,
                max_exclusive=True,
            )
        if not math.isclose(sum(self.split_ratios), 1.0, abs_tol=1e-6):
            _fail(
                "data.split_ratios",
                f"must sum to 1.0 (within 1e-6), got {sum(self.split_ratios)!r}",
            )
        _check_seed_field(self.split_seed, "data.split_seed")
        try:
            fraction_to_percent(self.train_fraction)
        except ValueError as exc:
            raise ConfigError(f"data.train_fraction: {exc}") from exc
        if self.normalization not in _VALID_NORMALIZATIONS:
            _fail(
                "data.normalization",
                f"expected one of {list(_VALID_NORMALIZATIONS)}, got {self.normalization!r}",
            )
        _check_int(self.num_workers, "data.num_workers", min_value=0)


@dataclass(frozen=True)
class AugmentationConfig:
    """Training-time image augmentation settings."""

    enabled: bool = True
    hflip: bool = True
    vflip: bool = True
    rot90: bool = True

    def __post_init__(self) -> None:
        for field_name in ("enabled", "hflip", "vflip", "rot90"):
            value = getattr(self, field_name)
            if not isinstance(value, bool):
                _fail(f"augmentation.{field_name}", f"expected bool, got {value!r}")


@dataclass(frozen=True)
class OptimizerConfig:
    """Optimizer hyperparameters."""

    name: Literal["adamw", "adam", "sgd"] = "adamw"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    momentum: float = 0.9
    betas: tuple[float, float] = (0.9, 0.999)

    def __post_init__(self) -> None:
        if self.name not in _VALID_OPTIMIZERS:
            _fail(
                "optimizer.name",
                f"expected one of {list(_VALID_OPTIMIZERS)}, got {self.name!r}",
            )
        _check_float(self.lr, "optimizer.lr", min_value=0.0, min_exclusive=True)
        _check_float(self.weight_decay, "optimizer.weight_decay", min_value=0.0)
        _check_float(
            self.momentum,
            "optimizer.momentum",
            min_value=0.0,
            max_value=1.0,
            max_exclusive=True,
        )
        if not isinstance(self.betas, tuple) or len(self.betas) != 2:
            _fail("optimizer.betas", f"expected a 2-tuple of floats, got {self.betas!r}")
        for idx, beta in enumerate(self.betas):
            _check_float(
                beta,
                f"optimizer.betas[{idx}]",
                min_value=0.0,
                max_value=1.0,
                max_exclusive=True,
            )


@dataclass(frozen=True)
class TrainConfig:
    """Training schedule and hardware settings."""

    epochs: int = 30
    batch_size: int = 64
    scheduler: Literal["none", "cosine", "step"] = "cosine"
    warmup_epochs: int = 0
    label_smoothing: float = 0.0
    device: str = "auto"
    amp: bool = False
    early_stopping_patience: int | None = None

    def __post_init__(self) -> None:
        _check_int(self.epochs, "train.epochs", min_value=1)
        _check_int(self.batch_size, "train.batch_size", min_value=1)
        if self.scheduler not in _VALID_SCHEDULERS:
            _fail(
                "train.scheduler",
                f"expected one of {list(_VALID_SCHEDULERS)}, got {self.scheduler!r}",
            )
        _check_int(self.warmup_epochs, "train.warmup_epochs", min_value=0)
        if self.warmup_epochs >= self.epochs:
            _fail(
                "train.warmup_epochs",
                f"must be < train.epochs ({self.epochs}), got {self.warmup_epochs!r}",
            )
        _check_float(
            self.label_smoothing,
            "train.label_smoothing",
            min_value=0.0,
            max_value=1.0,
            max_exclusive=True,
        )
        if not isinstance(self.device, str) or not _DEVICE_RE.fullmatch(self.device):
            _fail("train.device", f"must match {_DEVICE_RE.pattern}, got {self.device!r}")
        if not isinstance(self.amp, bool):
            _fail("train.amp", f"expected bool, got {self.amp!r}")
        if self.early_stopping_patience is not None:
            _check_int(
                self.early_stopping_patience,
                "train.early_stopping_patience",
                min_value=1,
            )


@dataclass(frozen=True)
class LoggingConfig:
    """Experiment grouping, tagging, and output directories."""

    experiment: str = "default"
    tag: str | None = None
    runs_dir: str = "runs"
    checkpoints_dir: str = "checkpoints"
    log_every_n_steps: int = 50

    def __post_init__(self) -> None:
        if not isinstance(self.experiment, str) or not _EXPERIMENT_RE.fullmatch(self.experiment):
            _fail(
                "logging.experiment",
                f"must match {_EXPERIMENT_RE.pattern}, got {self.experiment!r}",
            )
        if self.experiment.lower() in _WINDOWS_RESERVED_NAMES:
            _fail(
                "logging.experiment",
                f"{self.experiment!r} is a reserved Windows device name",
            )
        if self.tag is not None and (
            not isinstance(self.tag, str) or not TAG_RE.fullmatch(self.tag)
        ):
            _fail("logging.tag", f"must match {TAG_RE.pattern}, got {self.tag!r}")
        _check_nonempty_str(self.runs_dir, "logging.runs_dir")
        _check_nonempty_str(self.checkpoints_dir, "logging.checkpoints_dir")
        _check_int(self.log_every_n_steps, "logging.log_every_n_steps", min_value=1)


def _tuples_to_lists(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _tuples_to_lists(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [_tuples_to_lists(v) for v in obj]
    if isinstance(obj, list):
        return [_tuples_to_lists(v) for v in obj]
    return obj


@dataclass(frozen=True)
class Config:
    """Top-level LandLens experiment configuration."""

    seed: int = 0
    deterministic: bool = True
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def __post_init__(self) -> None:
        _check_seed_field(self.seed, "seed")
        if not isinstance(self.deterministic, bool):
            _fail("deterministic", f"expected bool, got {self.deterministic!r}")
        expected_classes = _DATASET_NUM_CLASSES.get(self.data.dataset)
        if expected_classes is not None and self.model.num_classes != expected_classes:
            _fail(
                "model.num_classes",
                f"must be {expected_classes} for dataset {self.data.dataset!r}, "
                f"got {self.model.num_classes!r}",
            )

    @property
    def run_name(self) -> str:
        return format_run_name(
            self.model.name,
            self.augmentation.enabled,
            self.data.train_fraction,
            self.seed,
            self.logging.tag,
        )

    @property
    def run_dir(self) -> Path:
        return Path(self.logging.runs_dir) / self.logging.experiment / self.run_name

    @property
    def checkpoint_dir(self) -> Path:
        return Path(self.logging.checkpoints_dir) / self.logging.experiment / self.run_name

    def to_dict(self) -> dict[str, Any]:
        return _tuples_to_lists(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Config":
        if not isinstance(data, Mapping):
            _fail("config", f"expected a mapping, got {type(data).__name__}")
        return _build(cls, data, "")

    def with_overrides(self, *overrides: str) -> "Config":
        return self.from_dict(apply_overrides(self.to_dict(), overrides))


def _coerce(value: Any, tp: Any, path: str) -> Any:
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, Mapping):
            _fail(path, f"expected a mapping, got {type(value).__name__}")
        return _build(tp, value, path)
    origin = get_origin(tp)
    if origin is Literal:
        allowed = get_args(tp)
        if not isinstance(value, str) or value not in allowed:
            _fail(path, f"expected one of {list(allowed)}, got {value!r}")
        return value
    if origin in (Union, types.UnionType):
        args = get_args(tp)
        if value is None:
            if type(None) in args:
                return None
            _fail(path, "must not be null")
        errors: list[str] = []
        for arg in args:
            if arg is type(None):
                continue
            try:
                return _coerce(value, arg, path)
            except ConfigError as exc:
                errors.append(str(exc))
        raise ConfigError("; ".join(errors))
    if origin is tuple:
        args = get_args(tp)
        if not isinstance(value, list | tuple) or len(value) != len(args):
            _fail(path, f"expected a list of length {len(args)}, got {value!r}")
        return tuple(
            _coerce(v, a, f"{path}[{i}]") for i, (v, a) in enumerate(zip(value, args, strict=True))
        )
    if tp is bool:
        if not isinstance(value, bool):
            _fail(path, f"expected bool, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            _fail(path, f"expected int, got {value!r}")
        return value
    if tp is float:
        # str accepted to work around PyYAML (YAML 1.1) loading "3e-4" as a string.
        if isinstance(value, bool):
            _fail(path, f"expected float, got {value!r}")
        try:
            result = float(value) if isinstance(value, int | float | str) else None
        except (ValueError, OverflowError):
            result = None
        if result is None or not math.isfinite(result):
            _fail(path, f"expected a finite float, got {value!r}")
        return result
    if tp is str:
        if not isinstance(value, str):
            _fail(path, f"expected str, got {value!r}")
        return value
    raise TypeError(f"Unsupported config field type at {path}: {tp!r}")


_KEY_ALIASES: dict[str, str] = {
    "learning_rate": "lr",
    "wd": "weight_decay",
    "bs": "batch_size",
    "data_fraction": "train_fraction",
    "fraction": "train_fraction",
    "aug": "enabled",
}


def _build(cls: type, data: Mapping[str, Any], path: str) -> Any:
    hints = get_type_hints(cls)
    names = [f.name for f in dataclasses.fields(cls) if f.init]
    unknown = sorted(str(k) for k in data if k not in names)
    if unknown:
        hints_txt = []
        for key in unknown:
            close = difflib.get_close_matches(key, names, n=1)
            suggestion = close[0] if close else _KEY_ALIASES.get(key)
            if suggestion not in names:
                suggestion = None
            hints_txt.append(
                f"{key!r}" + (f" (did you mean {suggestion!r}?)" if suggestion else "")
            )
        _fail(path or "config", f"unknown key(s): {', '.join(hints_txt)}")
    kwargs = {k: _coerce(v, hints[k], f"{path}.{k}" if path else k) for k, v in data.items()}
    return cls(**kwargs)


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge two mappings without mutating either input."""
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(dict(value) if isinstance(value, Mapping) else value)
    return merged


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate mapping keys with line/column diagnostics."""


def _validate_mapping_node(
    loader: _UniqueKeySafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> None:
    seen_keys: set[Any] = set()
    seen_merge = False
    for key_node, value_node in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            if seen_merge:
                mark = key_node.start_mark
                raise ConfigError(
                    f"{mark.name}:{mark.line + 1}:{mark.column + 1}: duplicate YAML merge key '<<'"
                )
            seen_merge = True
            if isinstance(value_node, yaml.MappingNode):
                _validate_mapping_node(loader, value_node, deep=deep)
            elif isinstance(value_node, yaml.SequenceNode):
                for item_node in value_node.value:
                    if isinstance(item_node, yaml.MappingNode):
                        _validate_mapping_node(loader, item_node, deep=deep)
            continue
        key = loader.construct_object(key_node, deep=deep)
        try:
            is_dup = key in seen_keys
            seen_keys.add(key)
        except TypeError as exc:
            mark = key_node.start_mark
            raise ConfigError(
                f"{mark.name}:{mark.line + 1}:{mark.column + 1}: "
                f"unhashable YAML mapping key {key!r}"
            ) from exc
        if is_dup:
            mark = key_node.start_mark
            raise ConfigError(
                f"{mark.name}:{mark.line + 1}:{mark.column + 1}: duplicate YAML key {key!r}"
            )


def _construct_unique_mapping(
    loader: _UniqueKeySafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    _validate_mapping_node(loader, node, deep=deep)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _safe_load_unique(text: str, source_name: str) -> Any:
    loader = _UniqueKeySafeLoader(text)
    loader.name = source_name
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


def _load_raw_yaml_chain(path: Path, seen: tuple[Path, ...]) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in seen:
        cycle = " -> ".join(str(p) for p in (*seen, resolved))
        raise ConfigError(f"circular {BASE_KEY} reference detected: {cycle}")
    try:
        text = resolved.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config file {resolved}: {exc}") from exc
    try:
        loaded = _safe_load_unique(text, str(resolved))
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {resolved}: {exc}") from exc
    if loaded is None:
        data: dict[str, Any] = {}
    elif isinstance(loaded, Mapping):
        data = dict(loaded)
    else:
        raise ConfigError(
            f"{resolved}: expected a YAML mapping at top level, got {type(loaded).__name__}"
        )

    if BASE_KEY in data:
        base_rel = data.pop(BASE_KEY)
        if not isinstance(base_rel, str) or not base_rel.strip():
            raise ConfigError(f"{resolved}: {BASE_KEY} must be a non-empty relative path string")
        base_path = resolved.parent / base_rel
        base_data = _load_raw_yaml_chain(base_path, (*seen, resolved))
        return deep_merge(base_data, data)
    return data


def load_raw_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file, recursively resolving ``_base_`` with cycle detection."""
    return _load_raw_yaml_chain(Path(path), ())


def apply_overrides(data: Mapping[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply dotted ``key=value`` overrides to a deep copy of ``data``.

    Note: values are parsed with ``yaml.safe_load`` (YAML 1.1), where unquoted
    ``on``, ``off``, ``yes``, and ``no`` load as booleans, and numeric-looking
    strings such as ``10`` load as ints. Quote them when targeting a string
    field (e.g. ``logging.tag="'10'"``).
    """
    result: dict[str, Any] = copy.deepcopy(dict(data))
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"Override {item!r} must look like 'section.key=value'")
        key_path, raw_value = item.split("=", 1)
        parts = key_path.split(".")
        if not key_path or any(not p or p == BASE_KEY for p in parts):
            raise ConfigError(f"Override {item!r} must look like 'section.key=value'")
        if not raw_value.strip():
            parsed_value: Any = None
        else:
            try:
                parsed_value = yaml.safe_load(raw_value)
            except yaml.YAMLError as exc:
                raise ConfigError(f"Override {item!r} has invalid YAML value: {exc}") from exc

        cursor: dict[str, Any] = result
        for part in parts[:-1]:
            existing = cursor.setdefault(part, {})
            if not isinstance(existing, dict):
                raise ConfigError(
                    f"Override {item!r}: cannot traverse non-mapping key {part!r} "
                    f"(got {type(existing).__name__})"
                )
            cursor = existing
        cursor[parts[-1]] = parsed_value
    return result


def config_from_dict(data: Mapping[str, Any]) -> Config:
    """Build and validate a ``Config`` from a nested mapping."""
    return Config.from_dict(data)


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> Config:
    """Load a YAML config (resolving ``_base_``), apply overrides, and validate."""
    raw = load_raw_yaml(path)
    if overrides:
        raw = apply_overrides(raw, overrides)
    return Config.from_dict(raw)


def save_config(cfg: Config, path: str | Path) -> Path:
    """Write a resolved ``Config`` to a YAML file and return the written path."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        yaml.safe_dump(cfg.to_dict(), sort_keys=False),
        encoding="utf-8",
    )
    return out_path
