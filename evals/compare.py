"""Compare two eval reports side by side.

    python -m evals.compare evals/reports/offline evals/reports/llm --labels "Offline extractor" "qwen2.5:7b"

Each argument is a report file or a directory containing latest.json. Prints a Markdown report and,
with --out, writes it to a file. The point is a fair comparison, so it warns when the two runs did
not score the same documents, and it shows how many invoices the model actually read (a model run
where many documents fell back to the offline extractor is measuring the fallback). When both runs
have a predictions.jsonl next to the report, it also lists, document by document, which field
mistakes were fixed, which are new, and which invoices changed route.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

FIELD_LABELS = {
    "vendor_name": "Vendor name", "vendor_vat_id": "VAT ID", "vendor_iban": "IBAN", "invoice_number": "Invoice number",
    "invoice_date": "Invoice date", "due_date": "Due date", "po_number": "PO number", "currency": "Currency",
    "subtotal": "Subtotal", "tax_amount": "Tax", "total": "Total",
}

# (label, path, format, direction): direction +1 means higher is better, -1 lower is better, 0 informational.
HEADLINE: list[tuple[str, str, str, int]] = [
    ("Field accuracy (macro)", "fields.macro_accuracy", "pct", 1),
    ("Invoices with every field right", "fields.document_exact_match", "pct", 1),
    ("Line-item F1", "line_items.f1", "pct", 1),
    ("Auto-approve precision", "routing.auto_approve_precision", "pct", 1),
    ("Silent errors (wrong but auto-approved)", "routing.silent_errors", "int", -1),
    ("Planted problems caught", "routing.signal_recall", "pct", 1),
    ("Straight-through rate (clean invoices)", "routing.stp_rate_eligible", "pct", 1),
    ("Clean invoices stopped by a validation rule", "routing.false_alarm_rate", "pct", -1),
    ("Calibration error (ECE)", "calibration.ece", "num", -1),
    ("Injection recall", "guardrails.injection_recall", "pct", 1),
    ("Injection false-positive rate", "guardrails.injection_false_positive_rate", "pct", -1),
    ("PII leaks in model prompts", "guardrails.pii_leaks_in_prompts", "int", -1),
    ("Values found on the page", "guardrails.grounding_rate", "pct", 1),
    ("Fell back to the offline extractor", "extraction.fallback_rate", "pct", -1),
    ("Fields the offline extractor filled in (1.1 only)", "extraction.fields_filled_from_offline", "int", 0),
    ("Documents the agent revised", "agent.documents_revised", "int", 0),
    ("Fields the agent fixed", "agent.fields_fixed", "int", 1),
    ("Fields the agent broke", "agent.fields_broken", "int", -1),
    ("Latency p50", "performance.latency_p50_ms", "ms", -1),
    ("Latency p95", "performance.latency_p95_ms", "ms", -1),
    ("Cost per document", "performance.cost_per_document_usd", "usd", -1),
]
SLICE_TAGS = ("clean", "unseen_layout", "scanned", "email", "injection", "high_value")


def load_predictions(path: str | Path) -> dict[str, dict[str, Any]] | None:
    p = Path(path)
    folder = p if p.is_dir() else p.parent
    file = folder / "predictions.jsonl"
    if not file.exists():
        return None
    rows = [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
    return {row["id"]: row for row in rows}


ROUTE_NAMES = {"auto_approve": "straight through", "review": "review", None: "not processed"}


def document_changes(a: dict[str, Any], b: dict[str, Any], preds_a: dict[str, dict[str, Any]] | None,
                     preds_b: dict[str, dict[str, Any]] | None, labels: tuple[str, str]) -> list[str]:
    """Field mistakes fixed, new and unchanged, and routing changes, for documents scored in both runs."""
    la, lb = labels
    errors_a = {(e["document"], e["field"]): e for e in a.get("errors", [])}
    errors_b = {(e["document"], e["field"]): e for e in b.get("errors", [])}
    if preds_a is not None and preds_b is not None:
        common = set(preds_a) & set(preds_b)
        errors_a = {k: v for k, v in errors_a.items() if k[0] in common}
        errors_b = {k: v for k, v in errors_b.items() if k[0] in common}
    fixed = sorted(set(errors_a) - set(errors_b))
    new = sorted(set(errors_b) - set(errors_a))
    both = sorted(set(errors_a) & set(errors_b))

    def name(field: str) -> str:
        return FIELD_LABELS.get(field, field)

    def val(value: Any) -> str:
        return "empty" if value is None else f"`{value}`"

    lines = ["", "## What changed, document by document", ""]
    if len(a.get("errors", [])) >= 40 or len(b.get("errors", [])) >= 40:
        lines += ["> Error lists are capped at 40 per report, so this list may be incomplete.", ""]
    lines.append(f"**Field mistakes fixed ({len(fixed)})**" + (f", as {la} → {lb}:" if fixed else ": none."))
    lines += [f"- {doc} {name(field)}: {val(errors_a[(doc, field)]['predicted'])} → "
              f"{val(errors_a[(doc, field)]['expected'])} (correct)" for doc, field in fixed]
    lines.append("")
    lines.append(f"**New field mistakes ({len(new)})**" + (f", as expected → {lb}:" if new else ": none."))
    for doc, field in new:
        e = errors_b[(doc, field)]
        caught = "sent to review" if e.get("route") != "auto_approve" else "**auto-approved**"
        lines.append(f"- {doc} {name(field)}: {val(e['expected'])} → {val(e['predicted'])} ({caught})")
    lines.append("")
    lines.append(f"**Mistakes in both runs ({len(both)})**" + (": " + ", ".join(
        f"{doc} {name(field)}" for doc, field in both) + "." if both else ": none."))
    if preds_a is not None and preds_b is not None:
        common_docs = sorted(set(preds_a) & set(preds_b))
        moved = [(doc, preds_a[doc].get("route"), preds_b[doc].get("route"), preds_b[doc].get("reasons", []))
                 for doc in common_docs if preds_a[doc].get("route") != preds_b[doc].get("route")]
        lines += ["", f"**Invoices that changed route ({len(moved)})**" + (":" if moved else ": none.")]
        for doc, before, after, reasons in moved:
            why = f" ({', '.join(reasons[:3])})" if after == "review" and reasons else ""
            lines.append(f"- {doc}: {ROUTE_NAMES.get(before, before)} → {ROUTE_NAMES.get(after, after)}{why}")
    return lines


def load_report(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if p.is_dir():
        p = p / "latest.json"
    if not p.exists():
        raise FileNotFoundError(f"No eval report at {p}. Run `python -m evals.run --out {p.parent}` first.")
    return json.loads(p.read_text())


def get(report: dict[str, Any], path: str) -> Any:
    node: Any = report
    for part in path.split("."):
        node = node.get(part) if isinstance(node, dict) else None
    return node


def fmt(value: Any, kind: str) -> str:
    if value is None:
        return "—"
    if kind == "pct":
        return f"{value * 100:.1f}%"
    if kind == "ms":
        return f"{value / 1000:.1f} s" if value >= 1000 else f"{value:.0f} ms"
    if kind == "usd":
        return f"${value:.4f}"
    if kind == "num":
        return f"{value:.3f}"
    return str(value)


def change(a: Any, b: Any, kind: str) -> str:
    if a is None or b is None:
        return "—"
    delta = b - a
    if abs(delta) < 1e-12:
        return "same"
    if kind == "pct":
        return f"{delta * 100:+.1f} pts"
    if kind == "ms":
        return f"{delta / 1000:+.1f} s" if abs(delta) >= 1000 else f"{delta:+.0f} ms"
    if kind == "usd":
        return f"{delta:+.4f}"
    if kind == "num":
        return f"{delta:+.3f}"
    return f"{delta:+d}" if isinstance(delta, int) else f"{delta:+}"


def better(a: Any, b: Any, direction: int, labels: tuple[str, str]) -> str:
    if a is None or b is None or direction == 0 or abs(b - a) < 1e-12:
        return ""
    return labels[1] if (b - a) * direction > 0 else labels[0]


def _agent_note(meta: dict[str, Any]) -> str:
    """How the models in the chain were run. Reports from before DocFlow 1.2 had no agent: a single read."""
    if str(meta.get("extractor_chain", "heuristic")).strip() == "heuristic":
        return ""
    rounds = meta.get("agent_max_revisions", 0)
    note = f" (agent, up to {rounds} revision rounds)" if rounds else " (single read, no agent)"
    return note[:-1] + ", with page images)" if meta.get("page_images") else note


def compare(a: dict[str, Any], b: dict[str, Any], labels: tuple[str, str],
            preds_a: dict[str, dict[str, Any]] | None = None, preds_b: dict[str, dict[str, Any]] | None = None) -> str:
    la, lb = labels
    lines = [f"# {la} vs {lb}", ""]
    meta_a, meta_b = a.get("meta", {}), b.get("meta", {})
    for label, meta in ((la, meta_a), (lb, meta_b)):
        lines.append(f"- **{label}**: chain `{meta.get('extractor_chain')}`{_agent_note(meta)}, "
                     f"{meta.get('documents')} documents, {meta.get('generated_at', '')}")
    warnings = []
    if meta_a.get("documents") != meta_b.get("documents") or meta_a.get("dataset") != meta_b.get("dataset"):
        warnings.append("The two runs scored different documents, so differences are not a fair comparison. "
                        "Run both with the same dataset and --limit.")
    fallback = get(b, "extraction.fallback_rate")
    if fallback:
        warnings.append(f"{fallback * 100:.0f}% of {lb}'s invoices fell back to the offline extractor (model error, "
                        "timeout or malformed JSON). Those documents measure the fallback, not the model; check "
                        "the model's log and the per-document Pipeline trace.")
    if warnings:
        lines += [""] + [f"> **Note:** {w}" for w in warnings]

    lines += ["", "## Headline", "", f"| Metric | {la} | {lb} | Change | Better |", "|---|---|---|---|---|"]
    for label, path, kind, direction in HEADLINE:
        va, vb = get(a, path), get(b, path)
        if va is None and vb is None:
            continue
        lines.append(f"| {label} | {fmt(va, kind)} | {fmt(vb, kind)} | {change(va, vb, kind)} | "
                     f"{better(va, vb, direction, labels)} |")

    for title, report in ((la, a), (lb, b)):
        providers = get(report, "extraction.by_provider")
        if providers:
            read = ", ".join(f"{name}: {n}" for name, n in providers.items())
            lines.append(f"\nInvoices read by each extractor in **{title}**: {read}.")

    lines += ["", "## Field accuracy", "", f"| Field | {la} | {lb} | Change |", "|---|---|---|---|"]
    for name, label in FIELD_LABELS.items():
        va = get(a, f"fields.per_field.{name}.accuracy")
        vb = get(b, f"fields.per_field.{name}.accuracy")
        lines.append(f"| {label} | {fmt(va, 'pct')} | {fmt(vb, 'pct')} | {change(va, vb, 'pct')} |")

    lines += ["", "## By scenario", "",
              f"| Scenario | Documents | Field accuracy: {la} | {lb} | Straight through: {la} | {lb} |",
              "|---|---|---|---|---|---|"]
    slices_a, slices_b = get(a, "slices.tag") or {}, get(b, "slices.tag") or {}
    for tag in SLICE_TAGS:
        sa, sb = slices_a.get(tag), slices_b.get(tag)
        if not sa and not sb:
            continue
        sa, sb = sa or {}, sb or {}
        docs = sa.get("documents") if sa.get("documents") == sb.get("documents") else \
            f"{sa.get('documents', 0)} / {sb.get('documents', 0)}"
        lines.append(f"| {tag.replace('_', ' ')} | {docs} | {fmt(sa.get('field_accuracy'), 'pct')} | "
                     f"{fmt(sb.get('field_accuracy'), 'pct')} | {fmt(sa.get('stp_rate'), 'pct')} | "
                     f"{fmt(sb.get('stp_rate'), 'pct')} |")

    if a.get("errors") is not None and b.get("errors") is not None:
        lines += document_changes(a, b, preds_a, preds_b, labels)

    silent = get(b, "routing.silent_error_ids") or []
    lines += ["", "## Safety check", ""]
    if silent:
        lines.append(f"**{lb} auto-approved {len(silent)} document(s) with a wrong field:** {', '.join(silent)}. "
                     "Inspect them before trusting this configuration; tighten thresholds or keep shadow mode on.")
    else:
        lines.append(f"{lb} auto-approved no document with a wrong field on this dataset.")
    lines += ["", "Small datasets give noisy slices; read changes of a few points on a handful of documents as "
              "direction, not proof. Synthetic invoices favour the offline extractor, which was tuned on them; "
              "the unseen-layout slice is the fairest test of a model.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", help="report file or directory, e.g. evals/reports/offline")
    parser.add_argument("candidate", help="report file or directory, e.g. evals/reports/llm")
    parser.add_argument("--labels", nargs=2, metavar=("BASELINE", "CANDIDATE"), default=("Baseline", "Candidate"))
    parser.add_argument("--out", type=Path, help="also write the Markdown report here")
    args = parser.parse_args(argv)
    try:
        a, b = load_report(args.baseline), load_report(args.candidate)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 2
    text = compare(a, b, (args.labels[0], args.labels[1]),
                   load_predictions(args.baseline), load_predictions(args.candidate))
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
