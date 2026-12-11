"""Consistency and link checks for CRISP-DM Phase 3 (Data Preparation) documentation."""

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CRISP_DM_DIR = REPO_ROOT / "docs" / "crisp-dm"
DATA_PREP_DOC = CRISP_DM_DIR / "03-data-preparation.md"
CRISP_DM_README = CRISP_DM_DIR / "README.md"
SPLIT_PATH = REPO_ROOT / "splits" / "eurosat_70_15_15.json"
STATS_PATH = REPO_ROOT / "splits" / "eurosat_train_stats.json"

_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_EXTERNAL_SCHEMES = ("http://", "https://", "mailto:", "#")
_DEFERRED_SIBLING_DOCS = frozenset({"02-data-understanding.md"})

_EXPECTED_SECTIONS = (
    "## 1. Executive Summary",
    "## 2. End-to-End Data Preparation Pipeline",
    "## 3. Raw Input Contract & Canonical Manifest",
    "## 4. Stratified 70/15/15 Train / Validation / Test Split",
    "## 5. Nested 10% / 50% / 100% Training Subsets",
    "## 6. Channel Normalization (`train_stats` vs. `imagenet`)",
    "## 7. Geometric Data Augmentation",
    "## 8. Train vs. Evaluation Transform Pipelines",
    "## 9. Dataset, DataLoader Factory & Reproducibility",
    "## 10. DataLoader Throughput Verification",
    "## 11. Data Leakage Safeguards & Verification Checklist",
    "## 12. Limitations & Open Trade-offs",
    "## 13. Reproducibility Commands",
    "## 14. References",
)


def _strip_fenced_code_blocks(markdown: str) -> str:
    """Remove triple-backtick fenced blocks so code examples are not parsed as links."""
    return re.sub(r"```.*?```", "", markdown, flags=re.DOTALL)


def test_data_prep_doc_exists_utf8_lf_and_sections() -> None:
    assert DATA_PREP_DOC.is_file(), f"Missing CRISP-DM Phase 3 doc: {DATA_PREP_DOC}"
    raw_bytes = DATA_PREP_DOC.read_bytes()
    assert b"\r" not in raw_bytes, "03-data-preparation.md must use LF line endings only"
    text = raw_bytes.decode("utf-8")
    assert text.endswith("\n"), "03-data-preparation.md must end with a trailing newline"
    assert "[PENDING_M2_07_BENCHMARK]" not in text, (
        "03-data-preparation.md must not retain pending benchmark placeholders"
    )

    positions = [text.find(heading) for heading in _EXPECTED_SECTIONS]
    for heading, pos in zip(_EXPECTED_SECTIONS, positions, strict=True):
        assert pos != -1, f"Missing required section heading: {heading}"
    assert positions == sorted(positions), "Required section headings must appear in numeric order"


def test_data_prep_doc_relative_markdown_links_resolve() -> None:
    text = _strip_fenced_code_blocks(DATA_PREP_DOC.read_text(encoding="utf-8"))
    links = _MARKDOWN_LINK_RE.findall(text)
    relative_links = [target for target in links if not target.startswith(_EXTERNAL_SCHEMES)]
    assert relative_links, "Expected at least one relative Markdown link in 03-data-preparation.md"

    missing: list[str] = []
    for target in relative_links:
        path_part = target.split("#", maxsplit=1)[0]
        if not path_part or path_part in _DEFERRED_SIBLING_DOCS:
            continue
        resolved = (DATA_PREP_DOC.parent / path_part).resolve()
        if not resolved.exists():
            missing.append(f"{target} -> {resolved}")

    assert not missing, f"Broken relative Markdown link(s) in 03-data-preparation.md: {missing}"


def test_crisp_dm_readme_row_3_links_data_preparation_doc() -> None:
    raw_bytes = CRISP_DM_README.read_bytes()
    assert b"\r" not in raw_bytes, "docs/crisp-dm/README.md must use LF line endings only"
    lines = raw_bytes.decode("utf-8").splitlines()
    row_3_matches = [line for line in lines if line.startswith("| 3 |")]
    assert len(row_3_matches) == 1, f"Expected exactly one row 3 in {CRISP_DM_README}"
    row_3 = row_3_matches[0]
    assert "[03-data-preparation.md](03-data-preparation.md)" in row_3
    assert "Draft (M2-08)" in row_3


def test_data_prep_doc_matches_committed_split_and_train_stats() -> None:
    doc_text = DATA_PREP_DOC.read_text(encoding="utf-8")
    split_data = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    stats_data = json.loads(STATS_PATH.read_text(encoding="utf-8"))

    manifest_sha = split_data["manifest_sha256"]
    assert manifest_sha == stats_data["manifest_sha256"]
    assert manifest_sha in doc_text, "Document must include exact committed manifest_sha256"

    train_total = len(split_data["splits"]["train"])
    val_total = len(split_data["splits"]["val"])
    test_total = len(split_data["splits"]["test"])
    subset_10_total = len(split_data["subsets"]["10"])
    subset_50_total = len(split_data["subsets"]["50"])

    for label, count in (
        ("train", train_total),
        ("val", val_total),
        ("test", test_total),
        ("subset 10%", subset_10_total),
        ("subset 50%", subset_50_total),
    ):
        formatted = f"{count:,}"
        assert formatted in doc_text, f"Missing formatted {label} total {formatted!r} in doc"

    for channel, value in zip(("R", "G", "B"), stats_data["mean"], strict=True):
        rounded = f"{value:.4f}"
        assert rounded in doc_text, f"Missing train mean[{channel}] ({rounded}) in doc"

    for channel, value in zip(("R", "G", "B"), stats_data["std"], strict=True):
        rounded = f"{value:.4f}"
        assert rounded in doc_text, f"Missing train std[{channel}] ({rounded}) in doc"

    assert f"{stats_data['pixels_per_channel']:,}" in doc_text
    assert f"split_seed = {split_data['split_seed']}" in doc_text
    assert split_data["method"] in doc_text
    assert stats_data["train_indices_sha256"] in doc_text

    # Cross-check Section 10 throughput table against committed dataloader_benchmark.json
    bench_path = CRISP_DM_DIR / "artifacts" / "dataloader_benchmark.json"
    assert bench_path.is_file(), f"Missing committed benchmark JSON: {bench_path}"
    bench_data = json.loads(bench_path.read_text(encoding="utf-8"))
    for row in bench_data["results"]:
        expected_ips = f"`{row['images_per_sec']:,.1f}`"
        expected_ratio = f"`{row['loader_to_model_ratio']:.2f}\u00d7`"
        assert expected_ips in doc_text, f"Missing benchmark throughput {expected_ips} in doc"
        assert expected_ratio in doc_text, f"Missing benchmark ratio {expected_ratio} in doc"
