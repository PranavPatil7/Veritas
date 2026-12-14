from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from guardian_of_truth.config import load_config
from guardian_of_truth.data import summarize_dataset


def _local_markdown_targets(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    targets: list[str] = []
    for pattern in (r"!??\[[^\]]*\]\(([^)]+)\)", r'(?:src|href)="([^"]+)"'):
        for match in re.finditer(pattern, text):
            target = match.group(1).strip().split("#", 1)[0]
            if target and not target.startswith(("http://", "https://", "mailto:")):
                targets.append(target)
    return targets


def verify_repository(root: str | Path = ".") -> dict[str, Any]:
    root = Path(root)
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    config_path = root / "configs" / "final_competition.json"
    try:
        config = load_config(config_path)
        add("final configuration", True, f"{config.feature_dimension()} features")
    except Exception as error:
        add("final configuration", False, str(error))

    required_code = [
        "pyproject.toml",
        "src/guardian_of_truth/cli.py",
        "src/guardian_of_truth/detector.py",
        "src/guardian_of_truth/extraction.py",
        "tests/test_detector.py",
        "experiments/results/tune_v2_results.csv",
        "archive/original_submission/run.py",
    ]
    for relative in required_code:
        path = root / relative
        add(f"repository:{relative}", path.exists(), "present" if path.exists() else "missing")

    data_paths = [
        root / "data" / "training" / "training_data_labeled.csv",
        root / "data" / "training" / "training_data_labeled_hot.csv",
        root / "data" / "training" / "training_data_labeled_subtle.csv",
        root / "data" / "bench" / "knowledge_bench_public.csv",
    ]
    for path in data_paths:
        try:
            summary = summarize_dataset(path)
            add(f"data:{path.name}", True, f"{summary.rows} rows")
        except Exception as error:
            add(f"data:{path.name}", False, str(error))

    for relative in [
        "features/training.npz",
        "features/synthetic.npz",
        "features/public.npz",
    ]:
        path = root / relative
        add(f"artifact:{relative}", path.exists(), "present" if path.exists() else "not included")

    expected_docs = [
        "README.md",
        "README_RU.md",
        "docs/research_report.md",
        "docs/experiment_log.md",
        "docs/architecture.md",
        "docs/evidence.md",
        "docs/reproducibility.md",
    ]
    for relative in expected_docs:
        path = root / relative
        add(f"documentation:{relative}", path.exists(), "present" if path.exists() else "missing")

    broken_links: list[str] = []
    for markdown in root.rglob("*.md"):
        for target in _local_markdown_targets(markdown):
            if not (markdown.parent / target).resolve().exists():
                broken_links.append(f"{markdown.relative_to(root)} -> {target}")
    add(
        "documentation:local links",
        not broken_links,
        "all local links resolve" if not broken_links else "; ".join(broken_links[:10]),
    )

    required_failures = [
        check
        for check in checks
        if not check["ok"] and not check["name"].startswith("artifact:")
    ]
    status = "ready" if not required_failures else "invalid"
    exact_reproduction = all(
        (root / relative).exists()
        for relative in ("features/training.npz", "features/synthetic.npz", "features/public.npz")
    )
    return {
        "status": status,
        "exact_competition_reproduction_ready": exact_reproduction,
        "checks": checks,
    }


def write_report(path: str | Path, report: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
