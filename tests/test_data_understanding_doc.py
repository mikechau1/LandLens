"""Consistency, link, and EDA-number checks for CRISP-DM Phase 2 (Data Understanding) docs."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CRISP_DM_DIR = REPO_ROOT / "docs" / "crisp-dm"
DATA_UNDERSTANDING_DOC = CRISP_DM_DIR / "02-data-understanding.md"
CRISP_DM_README = CRISP_DM_DIR / "README.md"
EDA_SUMMARY_PATH = CRISP_DM_DIR / "artifacts" / "eda_summary.json"
DUPLICATES_PATH = CRISP_DM_DIR / "artifacts" / "duplicate_groups.json"
CLASS_NAMES_PATH = REPO_ROOT / "src" / "landlens" / "data" / "class_names.json"

_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_IMAGE_LINK_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_EXTERNAL_SCHEMES = ("http://", "https://", "mailto:", "#")

_EXPECTED_SECTIONS: tuple[str, ...] = (
    "## 1. Executive Summary",
    "## 2. Data Source & Provenance",
    "## 3. Licensing & Citation",
    "## 4. Data Description",
    "## 5. Exploratory Data Analysis",
    "## 6. Data Quality Assessment",
    "## 7. Visually Similar Classes & Expected Confusions",
    "## 8. Geographic Bias, Sensor Limits & Dataset Limitations",
    "## 9. Implications for Modeling & Data Preparation",
    "## 10. Reproducibility & Open Questions",
    "## 11. References",
)

_EXPECTED_FIGURES: tuple[str, ...] = (
    "figures/02-class-distribution.png",
    "figures/02-sample-grid.png",
    "figures/02-channel-histograms.png",
    "figures/02-duplicate-examples.png",
    "figures/02-class-similarity.png",
)


def _strip_fenced_code_blocks(markdown: str) -> str:
    """Remove triple-backtick fenced blocks so code examples are not parsed as links."""
    return re.sub(r"```.*?```", "", markdown, flags=re.DOTALL)


def _parse_class_inventory_table(markdown: str) -> tuple[dict[str, tuple[str, int, str]], int]:
    """Parse the Section 4 class inventory table into ``{class_name: (display, count, share)}``."""
    section_start = markdown.find("### Class Inventory")
    assert section_start != -1, (
        "Missing '### Class Inventory' subsection in 02-data-understanding.md"
    )
    section_end = markdown.find("\n---", section_start)
    section_text = markdown[section_start : section_end if section_end != -1 else len(markdown)]

    class_rows: dict[str, tuple[str, int, str]] = {}
    total_count: int | None = None

    row_pattern = re.compile(
        r"^\|\s*`(?P<label>\d+)`\s*\|\s*`(?P<cls>[A-Za-z]+)`\s*\|\s*(?P<display>[^|]+?)\s*"
        r"\|\s*(?P<count>[\d,]+)\s*\|\s*(?P<share>[\d.]+%)\s*\|$"
    )
    total_pattern = re.compile(
        r"^\|\s*\|\s*\*\*Total\*\*\s*\|\s*\|\s*\*\*(?P<total>[\d,]+)\*\*\s*\|\s*\*\*100\.0%\*\*\s*\|$"
    )

    for raw_line in section_text.splitlines():
        line = raw_line.strip()
        if match := row_pattern.match(line):
            cls_name = match.group("cls")
            display_name = match.group("display").strip()
            count = int(match.group("count").replace(",", ""))
            share = match.group("share")
            assert cls_name not in class_rows, f"Duplicate class row in table: {cls_name}"
            class_rows[cls_name] = (display_name, count, share)
        elif total_match := total_pattern.match(line):
            total_count = int(total_match.group("total").replace(",", ""))

    assert total_count is not None, "Missing **Total** row in Section 4 Class Inventory table"
    return class_rows, total_count


def test_data_understanding_doc_exists_utf8_lf_and_sections() -> None:
    assert DATA_UNDERSTANDING_DOC.is_file(), (
        f"Missing CRISP-DM Phase 2 doc: {DATA_UNDERSTANDING_DOC}"
    )
    raw_bytes = DATA_UNDERSTANDING_DOC.read_bytes()
    assert b"\r" not in raw_bytes, "02-data-understanding.md must use LF line endings only"
    text = raw_bytes.decode("utf-8")
    assert text.endswith("\n"), "02-data-understanding.md must end with a trailing newline"

    positions = [text.find(heading) for heading in _EXPECTED_SECTIONS]
    for heading, pos in zip(_EXPECTED_SECTIONS, positions, strict=True):
        assert pos != -1, f"Missing required section heading: {heading}"
    assert positions == sorted(positions), "Required section headings must appear in numeric order"


def test_data_understanding_doc_relative_links_and_figures_resolve() -> None:
    text = _strip_fenced_code_blocks(DATA_UNDERSTANDING_DOC.read_text(encoding="utf-8"))
    links = _MARKDOWN_LINK_RE.findall(text)
    relative_links = [target for target in links if not target.startswith(_EXTERNAL_SCHEMES)]
    assert relative_links, "Expected relative Markdown links in 02-data-understanding.md"

    missing: list[str] = []
    for target in relative_links:
        path_part = target.split("#", maxsplit=1)[0]
        if not path_part:
            continue
        resolved = (DATA_UNDERSTANDING_DOC.parent / path_part).resolve()
        if not resolved.exists():
            missing.append(f"{target} -> {resolved}")

    assert not missing, f"Broken relative Markdown link(s) in 02-data-understanding.md: {missing}"

    embedded_images = set(_IMAGE_LINK_RE.findall(text))
    for expected_fig in _EXPECTED_FIGURES:
        assert expected_fig in embedded_images, (
            f"Expected embedded figure {expected_fig!r} in 02-data-understanding.md"
        )


def test_data_understanding_class_table_matches_eda_summary_and_class_names() -> None:
    doc_text = DATA_UNDERSTANDING_DOC.read_text(encoding="utf-8")
    summary = json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8"))
    class_meta = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))

    parsed_rows, parsed_total = _parse_class_inventory_table(doc_text)

    expected_counts: dict[str, int] = summary["class_counts"]
    expected_display = dict(
        zip(class_meta["class_names"], class_meta["display_names"], strict=True)
    )

    assert list(parsed_rows.keys()) == summary["class_names"]
    assert parsed_total == summary["num_images"] == 27_000
    assert sum(count for _, count, _ in parsed_rows.values()) == parsed_total

    for cls_name, expected_count in expected_counts.items():
        display_name, actual_count, actual_share = parsed_rows[cls_name]
        assert actual_count == expected_count, (
            f"Class {cls_name} count mismatch: doc has {actual_count}, summary has {expected_count}"
        )
        assert display_name == expected_display[cls_name], (
            f"Class {cls_name} display name mismatch: "
            f"doc has {display_name!r}, class_names.json has {expected_display[cls_name]!r}"
        )
        expected_share = f"{100.0 * expected_count / parsed_total:.1f}%"
        assert actual_share == expected_share, (
            f"Class {cls_name} share mismatch: doc has {actual_share!r}, expected {expected_share!r}"
        )


def test_data_understanding_key_eda_numbers_match_artifacts() -> None:
    doc_text = DATA_UNDERSTANDING_DOC.read_text(encoding="utf-8")
    summary = json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8"))
    duplicates = json.loads(DUPLICATES_PATH.read_text(encoding="utf-8"))

    manifest_sha = summary["manifest_sha256"]
    assert manifest_sha == duplicates["manifest_sha256"]
    assert manifest_sha in doc_text, "Document must include exact manifest_sha256"

    # Class balance and full-dataset EDA channel statistics
    ratio = summary["class_balance"]["imbalance_ratio"]
    assert f"{ratio:.1f}\u00d7" in doc_text
    assert summary["channel_stats"]["scope"] in doc_text

    for channel, value in zip(("R", "G", "B"), summary["channel_stats"]["mean"], strict=True):
        assert f"{value:.4f}" in doc_text, f"Missing EDA mean[{channel}] ({value:.4f}) in doc"
        assert f"{value:.6f}" in doc_text, f"Missing exact EDA mean[{channel}] ({value:.6f}) in doc"

    # Check exact 6 d.p. std and round-half-up 4 d.p. std (0.115550 -> 0.1156)
    from decimal import ROUND_HALF_UP, Decimal

    for channel, value in zip(("R", "G", "B"), summary["channel_stats"]["std"], strict=True):
        rounded_4 = str(Decimal(f"{value:.6f}").quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
        assert rounded_4 in doc_text, f"Missing EDA std[{channel}] ({rounded_4}) in doc"
        assert f"{value:.6f}" in doc_text, f"Missing exact EDA std[{channel}] ({value:.6f}) in doc"

    # Data quality and flat tile breakdown (specific labeled assertions)
    quality = summary["quality"]
    assert f"**{quality['flat_tile_count']:,}**" in doc_text
    assert f"`{quality['flat_tiles_by_class']['SeaLake']:,}`" in doc_text
    assert f"`{quality['flat_tiles_by_class']['Forest']:,}`" in doc_text

    # Exact & near-duplicate counts and R4 cross-split overlap (specific labeled phrases)
    dup_info = summary["duplicates"]
    assert dup_info["exact_group_count"] == 0
    assert dup_info["exact_tile_count"] == 0
    assert f"**`{dup_info['combined_group_count']}`** near-duplicate groups" in doc_text
    assert f"**`{dup_info['combined_tile_count']:,}`** tiles" in doc_text
    assert (
        f"**`{dup_info['confirmed_near_pair_count']:,}`** confirmed near-duplicate pairs"
        in doc_text
    )
    assert f"**`{dup_info['near_candidate_pair_count']:,}`** candidate pairs" in doc_text

    largest_group_size = max(len(g) for g in duplicates["groups"])
    assert f"| **{largest_group_size:,}** |" in doc_text

    overlap = dup_info.get("cross_split_overlap")
    if overlap is not None:
        assert f"**`{overlap['groups_spanning_splits']}`** `SeaLake` groups" in doc_text
        assert f"**`{overlap['tiles_in_cross_split_groups']:,}`** tiles" in doc_text
        direct = overlap["holdout_tiles_with_direct_train_match"]
        assert f"**`{direct['val']}` validation tile**" in doc_text
        assert f"**`{direct['test']}` test tile**" in doc_text

    # Expected confusable pair distances (AnnualCrop-PermanentCrop rank 1, Highway-River rank 5)
    confusable_by_pair = {
        (item["class_a"], item["class_b"]): item
        for item in summary["class_similarity"]["confusable_pairs"]
    }
    for pair in (("AnnualCrop", "PermanentCrop"), ("Highway", "River")):
        entry = confusable_by_pair[pair]
        assert f"{entry['distance']:.6f}" in doc_text, (
            f"Missing Bhattacharyya distance {entry['distance']:.6f} for {pair}"
        )


def test_crisp_dm_readme_row_2_links_data_understanding_doc() -> None:
    raw_bytes = CRISP_DM_README.read_bytes()
    assert b"\r" not in raw_bytes, "docs/crisp-dm/README.md must use LF line endings only"
    lines = raw_bytes.decode("utf-8").splitlines()
    row_2_matches = [line for line in lines if line.startswith("| 2 |")]
    assert len(row_2_matches) == 1, f"Expected exactly one row 2 in {CRISP_DM_README}"
    row_2 = row_2_matches[0]
    assert "[02-data-understanding.md](02-data-understanding.md)" in row_2
    assert "Draft (M2-03)" in row_2
