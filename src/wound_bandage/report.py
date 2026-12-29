"""Writing the test report."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class Table:
    """One table in the report."""

    title: str
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    note: str = ""


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """A GitHub-flavoured markdown table."""
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    header_line = "| " + " | ".join(
        header.ljust(widths[index]) for index, header in enumerate(headers)
    ) + " |"
    divider = "|" + "|".join("-" * (width + 2) for width in widths) + "|"
    body = [
        "| " + " | ".join(cell.ljust(widths[index]) for index, cell in enumerate(row)) + " |"
        for row in rows
    ]
    return "\n".join([header_line, divider, *body])


def write_report(path: str | Path, title: str, intro: str, tables: Sequence[Table]) -> Path:
    """Write the report as markdown, with one section per table."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    parts = [f"# {title}", "", intro.strip(), ""]
    for table in tables:
        parts.append(f"## {table.title}")
        parts.append("")
        if table.note:
            parts.extend([table.note.strip(), ""])
        parts.append(markdown_table(table.headers, table.rows))
        parts.append("")
    target.write_text("\n".join(parts).rstrip() + "\n", encoding="utf-8")
    return target
