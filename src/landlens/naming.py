"""Run-naming convention: {model}_aug-{on|off}_frac-{pct}_seed-{n}[_tag-{tag}].

The standard 36-run ablation grid uses ``frac`` in ``{10, 50, 100}`` (``ABLATION_FRACTIONS``),
while ``format_run_name`` and ``parse_run_name`` accept any integer percentage in ``[1, 100]``
to support tuning and exploratory runs.
"""

import itertools
import math
import re
from collections.abc import Iterable, Iterator
from typing import NamedTuple

from landlens._validation import check_seed

MODEL_SLUG_RE = re.compile(r"^[a-z0-9]+$")
# Disallow trailing '.' or '-' so tag-suffixed run directory names remain safe on Windows.
TAG_RE = re.compile(r"^[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?$")
RUN_NAME_RE = re.compile(
    r"^(?P<model>[a-z0-9]+)_aug-(?P<aug>on|off)_frac-(?P<frac>100|[1-9][0-9]?)"
    r"_seed-(?P<seed>0|[1-9][0-9]*)(?:_tag-(?P<tag>[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?))?$"
)

ABLATION_MODELS: tuple[str, ...] = ("smallcnn", "resnet18")
ABLATION_AUGMENT: tuple[bool, ...] = (True, False)
ABLATION_FRACTIONS: tuple[float, ...] = (0.1, 0.5, 1.0)
ABLATION_SEEDS: tuple[int, ...] = (0, 1, 2)


class RunSpec(NamedTuple):
    """Structured representation of a LandLens experiment run name."""

    model: str
    augment: bool
    data_fraction: float
    seed: int
    tag: str | None = None

    @property
    def run_name(self) -> str:
        return format_run_name(self.model, self.augment, self.data_fraction, self.seed, self.tag)


def fraction_to_percent(data_fraction: float) -> int:
    """Convert ``data_fraction`` (e.g. 0.1 -> 10). Must be finite, in (0, 1], and an integer %."""
    if isinstance(data_fraction, bool) or not isinstance(data_fraction, int | float):
        raise ValueError(f"data_fraction must be a number, got {data_fraction!r}")
    try:
        frac = float(data_fraction)
    except OverflowError as exc:
        raise ValueError(f"data_fraction must be finite, got {data_fraction!r}") from exc
    if not math.isfinite(frac) or not 0.0 < frac <= 1.0:
        raise ValueError(
            f"data_fraction must be an integer percentage in (0, 1], got {data_fraction!r}"
        )
    pct = round(frac * 100)
    if not 1 <= pct <= 100 or not math.isclose(frac * 100, pct, abs_tol=1e-6):
        raise ValueError(
            f"data_fraction must be an integer percentage in (0, 1], got {data_fraction!r}"
        )
    return pct


def format_run_name(
    model: str,
    augment: bool,
    data_fraction: float,
    seed: int,
    tag: str | None = None,
) -> str:
    """Format a validated run name string."""
    if not isinstance(model, str) or not MODEL_SLUG_RE.fullmatch(model):
        raise ValueError(f"model must match {MODEL_SLUG_RE.pattern}, got {model!r}")
    if not isinstance(augment, bool):
        raise ValueError(f"augment must be bool, got {augment!r}")
    pct = fraction_to_percent(data_fraction)
    check_seed(seed)
    name = f"{model}_aug-{'on' if augment else 'off'}_frac-{pct}_seed-{seed}"
    if tag is not None:
        if not isinstance(tag, str) or not TAG_RE.fullmatch(tag):
            raise ValueError(f"tag must match {TAG_RE.pattern}, got {tag!r}")
        name += f"_tag-{tag}"
    return name


def parse_run_name(name: str) -> RunSpec:
    """Parse a run name string back into a ``RunSpec``."""
    match = RUN_NAME_RE.fullmatch(name)
    if match is None:
        raise ValueError(f"Not a valid run name: {name!r}")
    seed = check_seed(int(match["seed"]))
    return RunSpec(
        model=match["model"],
        augment=match["aug"] == "on",
        data_fraction=int(match["frac"]) / 100,
        seed=seed,
        tag=match["tag"],
    )


def iter_ablation_grid(
    models: Iterable[str] = ABLATION_MODELS,
    augment: Iterable[bool] = ABLATION_AUGMENT,
    fractions: Iterable[float] = ABLATION_FRACTIONS,
    seeds: Iterable[int] = ABLATION_SEEDS,
) -> Iterator[RunSpec]:
    """Yield RunSpecs in model -> augment -> fraction -> seed order (36 by default)."""
    for m, a, f, s in itertools.product(models, augment, fractions, seeds):
        yield RunSpec(m, a, f, s)
