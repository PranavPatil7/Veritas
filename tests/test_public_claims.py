from pathlib import Path


def test_public_docs_describe_solo_track_ownership():
    root = Path(".")
    public_docs = [
        root / "README.md",
        root / "README_RU.md",
        root / "docs/research_report.md",
        root / "docs/evidence.md",
    ]
    combined = "\n".join(path.read_text(encoding="utf-8").lower() for path in public_docs)
    forbidden = ("four-person", "four people", "командный проект из четырёх", "team's placement")
    assert not any(phrase in combined for phrase in forbidden)
    assert "independently" in combined


def test_no_stale_third_place_claims_in_markdown():
    markdown = "\n".join(
        path.read_text(encoding="utf-8").lower() for path in Path(".").rglob("*.md")
    )
    assert "3rd place" not in markdown
    assert "3 место" not in markdown
