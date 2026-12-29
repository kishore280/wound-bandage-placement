"""The casual web photo set: a live table over samples/web/, with every refusal kept.

The photographs are labelled by hand in ``samples/web/labels.json``, because what a
photograph shows cannot be derived from the file name. The run produces the outcome
column from the shipped detector, so the table cannot drift from the code.
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import Settings
from .licensed import CaseResult, evaluate_image
from .pipeline import process_file

LABELS = "labels.json"


def load_labels(directory: Path) -> dict[str, dict[str, str]]:
    """Hand labels for the set, keyed by file stem."""
    return json.loads((directory / LABELS).read_text())


def run_web_set(directory: Path, settings: Settings, out_dir: Path) -> list[CaseResult]:
    """Run every photograph in ``directory`` and write one placement each."""
    labels = load_labels(directory)
    results = []
    for path in sorted(p for p in directory.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")):
        label = labels.get(path.stem, {})
        result = evaluate_image(path, settings, group=label.get("group", "wound"))
        results.append(result)
        if result.placed:
            process_file(path, out_dir, settings)
    return results


def _outcome(result: CaseResult, label: dict[str, str]) -> str:
    note = label.get("note", "")
    wound = label.get("group") == "wound"
    if result.detected and result.placed:
        head = "dressed on the wound" if wound else "false positive"
    elif result.detected:
        head = "detected but not placed"
    else:
        head = "refused" if wound else "correct refusal"
    return f"{head}: {note}" if note else head


def render_report(results: list[CaseResult], labels: dict[str, dict[str, str]], settings: Settings) -> str:
    """The markdown report: one row per photograph, then the counts."""
    lines = [
        "# Ordinary web photographs",
        "",
        f"{len(results)} casual photographs from the open web (Pexels License and "
        "Wikimedia Commons, per-file source and licence in `samples/web/SOURCES.md`). "
        f"Default settings, detector `{settings.detection.mode}`, every refusal kept.",
        "",
        "The set was inspected at full resolution before it was scored. One file named "
        "as a knee scrape has no wound in it, one is a vascular lesion rather than an "
        "open wound, and three show a wound covered while it is being dressed. Those "
        "are correct refusals and are counted as such.",
        "",
        "| photo | what it shows | detected | placed | outcome |",
        "|---|---|---|---|---|",
    ]
    for result in results:
        label = labels.get(Path(result.name).stem, {})
        lines.append(
            f"| `{result.name}` | {label.get('shows', '')} | "
            f"{'yes' if result.detected else 'no'} | {'yes' if result.placed else 'no'} | "
            f"{_outcome(result, label)} |"
        )

    groups: dict[str, list[CaseResult]] = {}
    for result in results:
        groups.setdefault(result.group, []).append(result)
    wounds = groups.get("wound", [])
    placed = [r for r in wounds if r.placed]
    clean = groups.get("clean", [])
    lines += [
        "",
        "## Counts",
        "",
        f"- Visible wounds: {len(wounds)}. Dressed: {len(placed)}. Refused: {len(wounds) - len(placed)}.",
        f"- Clean arms and hands: {len(clean)}. Dressed: {sum(1 for r in clean if r.placed)}.",
    ]
    for name in ("dressing", "covered", "no_wound"):
        group = groups.get(name, [])
        if group:
            lines.append(
                f"- {name.replace('_', ' ').capitalize()}: {len(group)}. "
                f"Dressed: {sum(1 for r in group if r.placed)}."
            )
    return "\n".join(lines) + "\n"
