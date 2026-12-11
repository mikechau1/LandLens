"""Unit, property, and invariant tests for nested 10%/50%/100% training subsets (M2-05)."""

from __future__ import annotations

import dataclasses
import itertools
import json
from pathlib import Path

import pytest

from landlens.data.splits import (
    DEFAULT_SPLIT_PATH,
    DEFAULT_SUBSET_PERCENTS,
    Manifest,
    SplitError,
    _rank_key,
    build_split_spec,
    dumps_split_spec,
    load_split_spec,
    nested_subsets,
    save_split_spec,
    scan_manifest,
    stratified_split,
    subset_count,
)


def _make_manifest(class_sizes: dict[str, int]) -> Manifest:
    classes = tuple(sorted(class_sizes.keys()))
    paths: list[str] = []
    labels: list[int] = []
    for cls_idx, cls_name in enumerate(classes):
        for i in range(class_sizes[cls_name]):
            paths.append(f"{cls_name}/{cls_name}_{i:04d}.jpg")
            labels.append(cls_idx)
    return Manifest(classes=classes, paths=tuple(paths), labels=tuple(labels))


def _make_synthetic_dataset(
    root: Path,
    class_sizes: dict[str, int] | None = None,
) -> Path:
    if class_sizes is None:
        class_sizes = {"AnnualCrop": 300, "Forest": 250, "Pasture": 200}
    image_dir = root / "eurosat" / "2750"
    for cls_name, count in class_sizes.items():
        cls_dir = image_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            (cls_dir / f"{cls_name}_{i:04d}.jpg").write_bytes(b"")
    return image_dir


# ---------------------------------------------------------------------------
# subset_count exactness, monotonicity, and validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "percent", "expected"),
    [
        # EuroSAT train class sizes (2100, 1750, 1400)
        (2100, 10, 210),
        (2100, 50, 1050),
        (2100, 100, 2100),
        (1750, 10, 175),
        (1750, 50, 875),
        (1750, 100, 1750),
        (1400, 10, 140),
        (1400, 50, 700),
        (1400, 100, 1400),
        # Exact round-half-up boundaries
        (10, 15, 2),  # 1.5 -> 2
        (10, 25, 3),  # 2.5 -> 3
        (10, 35, 4),  # 3.5 -> 4
        # Floor at 1 for small n
        (1, 1, 1),
        (5, 10, 1),
        (5, 1, 1),
    ],
)
def test_subset_count_exact_values(n: int, percent: int, expected: int) -> None:
    assert subset_count(n, percent) == expected


def test_subset_count_monotonicity_property() -> None:
    sizes = [*range(1, 51), 100, 1400, 1750, 2100]
    for n in sizes:
        counts = [subset_count(n, pct) for pct in range(1, 101)]
        assert counts[0] >= 1
        assert counts[-1] == n
        for prev, curr in itertools.pairwise(counts):
            assert prev <= curr


@pytest.mark.parametrize(
    ("n", "percent"),
    [
        (0, 10),
        (-3, 10),
        (True, 10),
        (10, 0),
        (10, -5),
        (10, 101),
        (10, False),
        (10, 10.0),  # type: ignore[arg-type]
    ],
)
def test_subset_count_invalid_raises(n: int, percent: int) -> None:
    with pytest.raises(SplitError):
        subset_count(n, percent)


# ---------------------------------------------------------------------------
# nested_subsets behavior, strict nesting, stream independence, and errors
# ---------------------------------------------------------------------------


def test_nested_subsets_exact_counts_strict_nesting_and_disjoint_from_val_test() -> None:
    manifest = _make_manifest(
        {"AnnualCrop": 300, "Forest": 250, "Pasture": 200},
    )
    splits = stratified_split(manifest, ratios=(0.70, 0.15, 0.15), seed=42)
    subsets = nested_subsets(manifest, splits["train"], percents=DEFAULT_SUBSET_PERCENTS, seed=42)

    # 100% is omitted (equals full train)
    assert list(subsets.keys()) == [10, 50]

    s10 = set(subsets[10])
    s50 = set(subsets[50])
    s100 = set(splits["train"])
    val_s = set(splits["val"])
    test_s = set(splits["test"])

    # Strict nesting: 10% ⊂ 50% ⊂ 100%
    assert s10 < s50 < s100
    assert s10.isdisjoint(val_s)
    assert s10.isdisjoint(test_s)
    assert s50.isdisjoint(val_s)
    assert s50.isdisjoint(test_s)

    # Strictly ascending sorted tuples
    assert list(subsets[10]) == sorted(subsets[10])
    assert list(subsets[50]) == sorted(subsets[50])

    # Exact per-class sizes: train has (210, 175, 140)
    # 10%: (21, 18, 14) -> total 53 (note 17.5 rounds half up to 18)
    # 50%: (105, 88, 70) -> total 263 (note 87.5 rounds half up to 88)
    for pct, expected_counts in [(10, (21, 18, 14)), (50, (105, 88, 70))]:
        actual = tuple(
            sum(1 for idx in subsets[pct] if manifest.labels[idx] == cls_idx)
            for cls_idx in range(len(manifest.classes))
        )
        assert actual == expected_counts


def test_nested_subsets_determinism_seed_sensitivity_and_stream_independence() -> None:
    manifest = _make_manifest({"AnnualCrop": 100, "Forest": 100})
    splits = stratified_split(manifest, seed=42)

    sub_a = nested_subsets(manifest, splits["train"], percents=(10, 50, 100), seed=42)
    sub_b = nested_subsets(manifest, splits["train"], percents=(50, 100, 10), seed=42)
    sub_other_seed = nested_subsets(manifest, splits["train"], percents=(10, 50, 100), seed=99)

    assert sub_a == sub_b
    assert sub_a != sub_other_seed

    # Stream independence: "subset" rank order must NOT match "split" rank order
    cls0_train = [i for i in splits["train"] if manifest.labels[i] == 0]
    split_ranked = sorted(cls0_train, key=lambda i: _rank_key(manifest.paths[i], 42, "split"))
    subset_ranked = sorted(cls0_train, key=lambda i: _rank_key(manifest.paths[i], 42, "subset"))
    assert split_ranked != subset_ranked
    # Specifically, the 10% subset picks prefix of subset_ranked, not split_ranked
    cls0_sub10 = {i for i in sub_a[10] if manifest.labels[i] == 0}
    k = subset_count(len(cls0_train), 10)
    assert cls0_sub10 == set(subset_ranked[:k])
    assert cls0_sub10 != set(split_ranked[:k])


def test_nested_subsets_error_paths() -> None:
    manifest = _make_manifest({"A": 20, "B": 20})
    splits = stratified_split(manifest, seed=42)
    train = splits["train"]

    with pytest.raises(SplitError, match="seed"):
        nested_subsets(manifest, train, seed=-1)
    with pytest.raises(SplitError, match="non-empty"):
        nested_subsets(Manifest(classes=(), paths=(), labels=()), train)
    with pytest.raises(SplitError, match="equal length"):
        nested_subsets(Manifest(classes=("A",), paths=("A/0.jpg",), labels=()), train)
    with pytest.raises(SplitError, match="percents must be non-empty"):
        nested_subsets(manifest, train, percents=())
    with pytest.raises(SplitError, match="Each percent"):
        nested_subsets(manifest, train, percents=(0, 50))
    with pytest.raises(SplitError, match="Each percent"):
        nested_subsets(manifest, train, percents=(True, 50))
    with pytest.raises(SplitError, match="Duplicate percent"):
        nested_subsets(manifest, train, percents=(10, 10))
    with pytest.raises(SplitError, match="invalid manifest index"):
        nested_subsets(manifest, (*train, 999))
    with pytest.raises(SplitError, match="invalid manifest index"):
        nested_subsets(manifest, (True, *train[1:]))
    with pytest.raises(SplitError, match="duplicate index"):
        nested_subsets(manifest, (*train, train[0]))
    # Train missing all samples of class B
    only_a = tuple(i for i in train if manifest.labels[i] == 0)
    with pytest.raises(SplitError, match="0 samples for class"):
        nested_subsets(manifest, only_a)


# ---------------------------------------------------------------------------
# SplitSpec.train_subset, serialization, and subset validation failures
# ---------------------------------------------------------------------------


def test_train_subset_lookup_and_errors(tmp_path: Path) -> None:
    image_dir = _make_synthetic_dataset(tmp_path, {"A": 40, "B": 40})
    spec = build_split_spec(scan_manifest(image_dir), percents=(10, 50, 100), seed=42)

    assert spec.train_subset(1.0) == spec.indices("train")
    assert spec.train_subset(0.5) == spec.subsets[50]
    assert spec.train_subset(0.1) == spec.subsets[10]

    with pytest.raises(SplitError, match=r"available percents: \[10, 50, 100\]"):
        spec.train_subset(0.25)
    with pytest.raises(SplitError, match="data_fraction"):
        spec.train_subset(0.0)
    with pytest.raises(SplitError, match="data_fraction"):
        spec.train_subset(0.125)


def test_empty_subsets_round_trip(tmp_path: Path) -> None:
    image_dir = _make_synthetic_dataset(tmp_path, {"A": 20, "B": 20})
    spec = build_split_spec(scan_manifest(image_dir), percents=(100,), seed=42)
    assert spec.subsets == {}
    assert spec.train_subset(1.0) == spec.indices("train")

    out_path = tmp_path / "no_subsets.json"
    save_split_spec(spec, out_path)
    text = out_path.read_text(encoding="utf-8")
    assert '  "subsets": {}' in text
    assert load_split_spec(out_path) == spec


def test_validate_rejects_corrupted_subsets(tmp_path: Path) -> None:
    image_dir = _make_synthetic_dataset(tmp_path, {"A": 40, "B": 40})
    valid = build_split_spec(scan_manifest(image_dir), percents=(10, 50, 100), seed=42)

    # Non-nested: swap one class-A element in subsets[10] with a class-A train index outside subsets[50]
    train_a = [i for i in valid.splits["train"] if valid.label_of(i) == 0]
    sub50_a = {i for i in valid.subsets[50] if valid.label_of(i) == 0}
    sub10_a = [i for i in valid.subsets[10] if valid.label_of(i) == 0]
    outside_sub50_a = next(i for i in train_a if i not in sub50_a)
    non_nested_10 = tuple(
        sorted([i for i in valid.subsets[10] if i != sub10_a[0]] + [outside_sub50_a])
    )

    # Contains a val index (same class to specifically trigger containment check)
    val_a = next(i for i in valid.splits["val"] if valid.label_of(i) == 0)
    leaked_10 = tuple(sorted([i for i in valid.subsets[10] if i != sub10_a[0]] + [val_a]))

    # Wrong per-class count (move one index from class A to class B inside train)
    train_b = [i for i in valid.splits["train"] if valid.label_of(i) == 1]
    extra_b = next(i for i in train_b if i not in set(valid.subsets[10]))
    wrong_cls_count_10 = tuple(
        sorted([i for i in valid.subsets[10] if i != sub10_a[0]] + [extra_b])
    )

    bad_cases = [
        ("subsets not mapping", dataclasses.replace(valid, subsets=[])),  # type: ignore[arg-type]
        (
            "subsets key 100",
            dataclasses.replace(valid, subsets={**valid.subsets, 100: valid.splits["train"]}),
        ),
        ("subsets key 0", dataclasses.replace(valid, subsets={0: ()})),
        ("subsets key bool", dataclasses.replace(valid, subsets={True: valid.subsets[10]})),
        (
            "non-nested 10 not in 50",
            dataclasses.replace(valid, subsets={10: non_nested_10, 50: valid.subsets[50]}),
        ),
        (
            "subset leaks val index",
            dataclasses.replace(valid, subsets={10: leaked_10, 50: valid.subsets[50]}),
        ),
        (
            "subset wrong class count",
            dataclasses.replace(valid, subsets={10: wrong_cls_count_10, 50: valid.subsets[50]}),
        ),
    ]

    for label, broken in bad_cases:
        with pytest.raises(SplitError, match=r".+"):
            broken.validate()
        assert label


def test_load_split_spec_rejects_malformed_subsets_json(tmp_path: Path) -> None:
    image_dir = _make_synthetic_dataset(tmp_path, {"A": 20, "B": 20})
    valid = build_split_spec(scan_manifest(image_dir), percents=(10, 50, 100), seed=42)
    base_payload = json.loads(dumps_split_spec(valid))

    mutations = [
        {"subsets": "not-a-dict"},
        {"subsets": {"abc": []}},
        {"subsets": {"010": list(valid.subsets[10])}},
        {"subsets": {"10": "not-a-list"}},
    ]
    for i, patch in enumerate(mutations):
        p = tmp_path / f"bad_sub_{i}.json"
        p.write_text(json.dumps({**base_payload, **patch}), encoding="utf-8")
        with pytest.raises(SplitError):
            load_split_spec(p)


# ---------------------------------------------------------------------------
# Committed EuroSAT subset invariants (runs once splits/eurosat_70_15_15.json exists)
# ---------------------------------------------------------------------------


def test_committed_eurosat_subset_invariants() -> None:
    assert DEFAULT_SPLIT_PATH.is_file(), f"Required committed split missing: {DEFAULT_SPLIT_PATH}"
    spec = load_split_spec()
    with pytest.raises(TypeError):
        spec.subsets[10] = ()  # type: ignore[index]
    s10 = spec.train_subset(0.1)
    s50 = spec.train_subset(0.5)
    s100 = spec.train_subset(1.0)

    assert len(s10) == 1_890
    assert len(s50) == 9_450
    assert len(s100) == 18_900
    assert s100 == spec.indices("train")

    set10, set50, set100 = set(s10), set(s50), set(s100)
    assert set10 < set50 < set100
    assert set10.isdisjoint(spec.indices("val"))
    assert set10.isdisjoint(spec.indices("test"))
    assert set50.isdisjoint(spec.indices("val"))
    assert set50.isdisjoint(spec.indices("test"))

    # Every class matches exact EuroSAT 10% / 50% counts
    for cls_idx, total in enumerate(spec.class_counts):
        train_c = int(total * 0.70)
        c10 = sum(1 for i in s10 if spec.label_of(i) == cls_idx)
        c50 = sum(1 for i in s50 if spec.label_of(i) == cls_idx)
        assert c10 == subset_count(train_c, 10)
        assert c50 == subset_count(train_c, 50)
