"""Compare two eval reports side by side.

    python -m evals.compare evals/reports/single-read evals/reports/agent --labels "Read once" "Agent"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROWS = [("Field accuracy (macro)", "fields.macro", True), ("Every field right", "fields.all_fields_right", True),
        ("Line items F1", "line_items.f1", True), ("Invoice vs. not-invoice", "classification.accuracy", True),
        ("Passed every check", "agent.passed_all_checks", True),
        ("Right when every check passed", "agent.precision_when_checks_pass", True),
        ("Seconds per document (p50)", "performance.seconds_p50", False),
        ("Model calls per document", "performance.model_calls_per_document", False)]


def get(report: dict[str, Any], path: str) -> Any:
    for key in path.split("."):
        report = report.get(key, {}) if isinstance(report, dict) else {}
    return report if report != {} else None


def fmt(value: Any, percent: bool) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%" if percent else f"{value}"


def compare(a: dict[str, Any], b: dict[str, Any], labels: tuple[str, str]) -> str:
    la, lb = labels
    lines = [f"# {la} vs. {lb}", "", f"| | {la} | {lb} |", "|---|---|---|"]
    for title, path, percent in ROWS:
        lines.append(f"| {title} | {fmt(get(a, path), percent)} | {fmt(get(b, path), percent)} |")
    lines += ["", "| Field | " + la + " | " + lb + " |", "|---|---|---|"]
    for name, va in (get(a, "fields.per_field") or {}).items():
        lines.append(f"| {name} | {fmt(va, True)} | {fmt(get(b, 'fields.per_field.' + name), True)} |")
    lines += ["", "| Layout | " + la + " | " + lb + " |", "|---|---|---|"]
    for name, va in (a.get("by_template") or {}).items():
        vb = (b.get("by_template") or {}).get(name, {})
        lines.append(f"| {name} | {fmt(va.get('macro'), True)} | {fmt(vb.get('macro'), True)} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--labels", nargs=2, default=None)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    load = lambda p: json.loads((p / "report.json" if p.is_dir() else p).read_text())  # noqa: E731
    text = compare(load(args.a), load(args.b), tuple(args.labels or (args.a.name, args.b.name)))
    if args.out:
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
