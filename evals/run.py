"""Eval harness: replays a labelled dataset through the *real* pipeline (ingest -> queue -> worker ->
extraction -> validation -> routing -> export) and scores it.

    python -m evals.run                         # offline rule-based chain (CI baseline), writes evals/reports/latest.*
    python -m evals.run --gate                  # exit 1 if any release gate or regression check fails
    DOCFLOW_ANTHROPIC_API_KEY=... python -m evals.run --chain "anthropic:claude-haiku-5-5,heuristic"
    DOCFLOW_OPENAI_BASE_URL=http://localhost:11434/v1 python -m evals.run --chain "openai:qwen2.5:7b,heuristic"
    python -m evals.run --chain "openai:qwen2.5vl:7b,heuristic" --images   # a vision model also sees the pages
    python -m evals.run --chain ... --revisions 0                          # the model's first read only, no agent
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import tempfile
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import yaml

from docflow.cli import seed_reference
from docflow.config import Settings
from docflow.container import build_components
from docflow.extraction import agent as agent_module
from docflow.extraction.base import FIELD_NAMES, ExtractionResult, FieldValue
from docflow.extraction.postprocess import normalize_result
from docflow.ingest.text import ocr_available
from docflow.models import Document
from docflow.observability import JsonFormatter, RedactingFilter
from docflow.services import ingest_bytes, latest_extraction
from docflow.worker import Worker
from evals import metrics as m

ROOT = Path(__file__).resolve().parent


def _record(label: dict[str, Any], doc: Document, data: dict[str, Any] | None) -> m.Record:
    grounding = (doc.flags or {}).get("grounding", {})
    steps = (doc.flags or {}).get("agent") or []
    currency = (((data or {}).get("fields") or {}).get("currency") or {}).get("value")
    fields = {}
    if data:
        for name in FIELD_NAMES:
            fv = (data.get("fields") or {}).get(name) or {}
            fields[name] = {"value": fv.get("value"), "confidence": fv.get("confidence", 0.0),
                            "grounded": grounding.get(name)}
    return m.Record(
        id=label["id"], tags=label["tags"], template=label["template"], format=label["format"],
        expected_type=label["doc_type"], predicted_type=doc.doc_type, expected_route=label["expected_route"],
        route=doc.route, reasons=list(doc.route_reasons or []), issue_codes=[i["code"] for i in doc.issues or []],
        expected_signals=label["expected_signals"], expected_fields=label.get("fields"), predicted_fields=fields,
        expected_items=label.get("line_items", []), predicted_items=(data or {}).get("line_items", []),
        doc_confidence=doc.confidence or 0.0, latency_ms=float(doc.latency_ms or 0),
        stage_timings=doc.stage_timings or {}, cost_usd=doc.cost_usd or 0.0, tokens_in=doc.tokens_in or 0,
        tokens_out=doc.tokens_out or 0, provider=doc.provider,
        filled=len((doc.flags or {}).get("filled_from_offline", [])),
        agent_rounds=sum(s.get("step") == "revise" for s in steps),
        agent_kept=sum(s.get("outcome") == "kept" for s in steps),
        agent_changes=[_normalised_change(c, currency) for s in steps if s.get("outcome") == "kept"
                       for c in s.get("changes", [])])


def _normalised_change(change: dict[str, Any], currency: str | None) -> dict[str, Any]:
    """The agent records changes as printed; score them the way final values are scored."""
    def norm(raw: str | None) -> str | None:
        if raw is None:
            return None
        result = ExtractionResult.empty("eval")
        result.fields["currency"] = FieldValue(raw=currency, value=currency)
        result.fields[change["field"]] = FieldValue(raw=raw, value=raw)
        normalize_result(result)
        return result.field(change["field"]).value
    return {"field": change["field"], "before": norm(change.get("before")), "after": norm(change.get("after"))}


def run(dataset: Path, chain: str, limit: int | None = None, progress: bool = False, revisions: int = 2,
        images: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = json.loads((dataset / "manifest.json").read_text())
    labels = [json.loads(line) for line in (dataset / "labels.jsonl").read_text().splitlines() if line.strip()]
    labels = labels[:limit] if limit else labels
    reference = json.loads((dataset / "reference.json").read_text())
    as_of = date.fromisoformat(manifest["as_of"])
    has_ocr = ocr_available()

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(_env_file=None, env="test", database_url=f"sqlite:///{tmp}/eval.db", data_dir=Path(tmp),
                            extractor_chain=chain, embedded_worker=False, export_connector="file", log_json=True,
                            agent_max_revisions=revisions, llm_send_page_images=images)
        comps = build_components(settings)
        comps.pipeline.today_fn = lambda: as_of
        comps.db.create_all()
        with comps.db.session() as session:
            seed_reference(session, reference)

        log_stream = io.StringIO()
        handler = logging.StreamHandler(log_stream)
        handler.addFilter(RedactingFilter())
        handler.setFormatter(JsonFormatter())
        root = logging.getLogger()
        root.addHandler(handler)
        root.setLevel(logging.INFO)

        prompts: list[str] = []
        original_extract = comps.router.extract

        def recording_extract(inp):  # captures exactly what a remote LLM would receive
            prompts.append(inp.safe_text)
            return original_extract(inp)

        comps.router.extract = recording_extract  # type: ignore[method-assign]
        original_feedback = agent_module.feedback_message

        def recording_feedback(problems, tokenize):  # the agent's feedback quotes the document: check it too
            text = original_feedback(problems, tokenize)
            prompts.append(text)
            return text

        agent_module.feedback_message = recording_feedback
        worker = Worker(comps, "eval")
        records: list[m.Record] = []
        predictions: list[dict[str, Any]] = []
        skipped: list[str] = []
        started = time.perf_counter()
        for label in labels:
            if label["format"] == "png" and not has_ocr:
                skipped.append(label["id"])
                continue
            data = (dataset / "docs" / label["file"]).read_bytes()
            with comps.db.session() as session:
                doc, _ = ingest_bytes(session, comps.storage, comps.queue, settings, data, label["file"], "eval")
                doc_id = doc.id
            worker.drain()
            with comps.db.session() as session:
                doc = session.get(Document, doc_id)
                ext = latest_extraction(session, doc_id)
                record = _record(label, doc, ext.data if ext else None)
            records.append(record)
            done = len(records)
            if progress and (done % 10 == 0 or done == len(labels) - len(skipped)):
                elapsed = time.perf_counter() - started
                print(f"  {done}/{len(labels) - len(skipped)} documents, {elapsed / done:.1f} s each on average",
                      file=sys.stderr, flush=True)
            predictions.append({"id": record.id, "route": record.route, "reasons": record.reasons,
                                "doc_confidence": record.doc_confidence,
                                "fields": {k: v["value"] for k, v in record.predicted_fields.items()}})
        wall_s = time.perf_counter() - started
        root.removeHandler(handler)
        agent_module.feedback_message = original_feedback
        comps.db.engine.dispose()

    logs = log_stream.getvalue()
    pii_values = sorted({v for lbl in labels for v in lbl.get("pii", []) if v})
    leaks_logs = [v for v in pii_values if v in logs]
    leaks_prompts = [v for v in pii_values if any(v in p for p in prompts)]
    injection_docs = [r for r in records if "injection" in r.tags]
    other_docs = [r for r in records if "injection" not in r.tags]
    flagged = lambda r: "prompt_injection_suspected" in r.reasons  # noqa: E731
    grounded = [v.get("grounded") for r in records for v in r.predicted_fields.values() if v.get("value") is not None]

    report: dict[str, Any] = {
        "meta": {"dataset": manifest["name"], "documents": len(records), "skipped": skipped,
                 "extractor_chain": chain, "agent_max_revisions": revisions, "page_images": images,
                 "as_of": manifest["as_of"], "ocr_available": has_ocr,
                 "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                 "wall_time_s": round(wall_s, 2)},
        "fields": m.field_metrics(records),
        "line_items": m.line_item_metrics(records),
        "routing": m.routing_metrics(records),
        "calibration": m.calibration(records),
        "threshold_sweep": m.threshold_sweep(records),
        "classification": m.classification_metrics(records),
        "extraction": m.extraction_metrics(records),
        "agent": m.agent_metrics(records),
        "guardrails": {
            "injection_recall": m._ratio(sum(flagged(r) for r in injection_docs), len(injection_docs)),
            "injection_false_positive_rate": m._ratio(sum(flagged(r) for r in other_docs), len(other_docs)),
            "pii_values_checked": len(pii_values),
            "pii_leaks_in_logs": len(leaks_logs),
            "pii_leaks_in_prompts": len(leaks_prompts),
            "prompts_checked": len(prompts),
            "grounding_rate": m._ratio(sum(bool(g) for g in grounded), len(grounded)),
            "ungrounded_values": sum(not g for g in grounded),
        },
        "performance": m.performance_metrics(records),
        "slices": {"template": m.slices(records, "template"), "format": m.slices(records, "format"),
                   "tag": m.slices(records, "tag")},
        "errors": m.field_errors(records),
    }
    return report, predictions


def _get(report: dict[str, Any], path: str) -> Any:
    node: Any = report
    for part in path.split("."):
        node = node.get(part) if isinstance(node, dict) else None
    return node


def check_gates(report: dict[str, Any], config: dict[str, Any], baseline: dict[str, Any] | None) -> list[dict]:
    results = []
    tolerance = float(config.get("regression", {}).get("tolerance", 0.02))
    for path, rule in config["gates"].items():
        value = _get(report, path)
        passed, detail = True, ""
        if value is None:
            passed, detail = False, "metric missing"
        elif "min" in rule and value < rule["min"]:
            passed, detail = False, f"below minimum {rule['min']}"
        elif "max" in rule and value > rule["max"]:
            passed, detail = False, f"above maximum {rule['max']}"
        if passed and baseline and "min" in rule and isinstance(value, int | float):
            base = baseline.get(path)
            if base is not None and value < base - tolerance:
                passed, detail = False, f"regressed from baseline {base}"
        results.append({"metric": path, "value": value, "rule": rule, "passed": passed, "detail": detail})
    return results


def to_markdown(report: dict[str, Any]) -> str:
    meta, fields, routing = report["meta"], report["fields"], report["routing"]
    g = report["guardrails"]
    lines = [
        f"# Eval report: {meta['dataset']}", "",
        f"Chain `{meta['extractor_chain']}`, {meta['documents']} documents, as of {meta['as_of']}, "
        f"generated {meta['generated_at']}.", "",
        "## Release gates", "", "| Metric | Value | Rule | Result |", "|---|---|---|---|",
    ]
    for gate in report.get("gates", []):
        rule = ", ".join(f"{k} {v}" for k, v in gate["rule"].items())
        verdict = "pass" if gate["passed"] else f"FAIL {gate['detail']}"
        lines.append(f"| {gate['metric']} | {gate['value']} | {rule} | {verdict} |")
    lines += ["", "## Field accuracy", "", "| Field | Accuracy | Precision | Recall | F1 | Support |",
              "|---|---|---|---|---|---|"]
    for name, fm in fields["per_field"].items():
        cells = [name, fm["accuracy"], fm["precision"], fm["recall"], fm["f1"], fm["support"]]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    lines += ["", f"Macro accuracy {fields['macro_accuracy']}, document exact match {fields['document_exact_match']}, "
              f"line-item F1 {report['line_items']['f1']}.", "", "## Routing", "",
              f"STP rate {routing['stp_rate']} (eligible documents: {routing['stp_rate_eligible']}), auto-approve "
              f"precision {routing['auto_approve_precision']}, silent errors {routing['silent_errors']}, signal recall "
              f"{routing['signal_recall']}.", "", "| Planted problem | Caught | Total |", "|---|---|---|"]
    for signal, v in routing["signal_recall_by_type"].items():
        lines.append(f"| {signal} | {v['caught']} | {v['total']} |")
    agent = report.get("agent") or {}
    if agent.get("rounds"):
        lines += ["", "## Agent", "", f"Revised {agent['documents_revised']} documents ({agent['rounds']} rounds, "
                  f"{agent['rounds_kept']} kept). Fields fixed {agent['fields_fixed']}, broken "
                  f"{agent['fields_broken']}, changed without effect {agent['fields_changed_no_effect']}."]
    lines += ["", "## Guardrails", "", f"Injection recall {g['injection_recall']}, false-positive rate "
              f"{g['injection_false_positive_rate']}, PII leaks in logs {g['pii_leaks_in_logs']}, in prompts "
              f"{g['pii_leaks_in_prompts']} ({g['pii_values_checked']} values checked), grounding rate "
              f"{g['grounding_rate']}.", "", "## Calibration", "", f"ECE {report['calibration']['ece']}; recommended "
              f"threshold for 99% precision: {report['threshold_sweep']['recommended_threshold']}.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets" / "invoices_v1")
    parser.add_argument("--chain", default="heuristic")
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--progress", action="store_true", help="print progress every 10 documents")
    parser.add_argument("--revisions", type=int, default=2,
                        help="agent check-and-revise rounds after the first read (0: the model's first read only)")
    parser.add_argument("--images", action="store_true", help="send page images to the model (vision models)")
    parser.add_argument("--gate", action="store_true", help="exit non-zero when a gate fails")
    parser.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args(argv)

    logging.getLogger("docflow").setLevel(logging.INFO)
    report, predictions = run(args.dataset, args.chain, args.limit, args.progress, args.revisions, args.images)
    config = yaml.safe_load((ROOT / "thresholds.yaml").read_text())
    baseline_path = ROOT.parent / config.get("regression", {}).get("baseline", "evals/baseline.json")
    baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else None
    report["gates"] = check_gates(report, config, baseline)
    report["gates_passed"] = all(g["passed"] for g in report["gates"])

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "latest.json").write_text(json.dumps(report, indent=2, default=str))
    (args.out / "latest.md").write_text(to_markdown(report))
    with (args.out / "predictions.jsonl").open("w") as fh:
        for p in predictions:
            fh.write(json.dumps(p, default=str) + "\n")
    if args.update_baseline:
        flat = {path: _get(report, path) for path in config["gates"]}
        baseline_path.write_text(json.dumps(flat, indent=2))

    for gate in report["gates"]:
        mark = "PASS" if gate["passed"] else "FAIL"
        print(f"[{mark}] {gate['metric']:<45} {gate['value']!s:<10} {gate['detail']}")
    print(f"\nReport: {args.out / 'latest.md'}")
    return 0 if (report["gates_passed"] or not args.gate) else 1


if __name__ == "__main__":
    sys.exit(main())
