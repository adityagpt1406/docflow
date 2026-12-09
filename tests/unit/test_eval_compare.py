import json

import pytest

from evals.compare import change, compare, fmt, load_report, main


def report(field_acc=0.9, stp=0.8, silent=(), documents=40, fallback=0.0, chain="heuristic", unseen=0.5):
    return {
        "meta": {"dataset": "invoices_v1", "documents": documents, "extractor_chain": chain, "generated_at": "now"},
        "fields": {"macro_accuracy": field_acc, "document_exact_match": 0.7,
                   "per_field": {"total": {"accuracy": field_acc}}},
        "line_items": {"f1": 0.95},
        "routing": {"auto_approve_precision": 1.0, "silent_errors": len(silent), "silent_error_ids": list(silent),
                    "signal_recall": 1.0, "stp_rate_eligible": stp, "false_alarm_rate": 0.0},
        "calibration": {"ece": 0.05},
        "guardrails": {"pii_leaks_in_prompts": 0},
        "extraction": {"fallback_rate": fallback, "by_provider": {chain.split(",")[0]: documents}},
        "performance": {"latency_p50_ms": 20.0, "latency_p95_ms": 900.0, "cost_per_document_usd": 0.0},
        "slices": {"tag": {"unseen_layout": {"documents": 4, "field_accuracy": unseen, "stp_rate": 0.0}}},
    }


def test_formatting_and_changes():
    assert fmt(0.9123, "pct") == "91.2%" and fmt(None, "pct") == "—" and fmt(15400, "ms") == "15.4 s"
    assert change(0.8, 0.85, "pct") == "+5.0 pts" and change(1, 1, "int") == "same" and change(2, 0, "int") == "-2"


def test_comparison_names_the_better_run_and_shows_slices():
    text = compare(report(), report(field_acc=0.95, chain="openai:docflow-llm,heuristic", unseen=0.9),
                   ("Offline", "Qwen"))
    row = next(line for line in text.splitlines() if line.startswith("| Field accuracy (macro)"))
    assert row == "| Field accuracy (macro) | 90.0% | 95.0% | +5.0 pts | Qwen |"
    assert "| unseen layout | 4 | 50.0% | 90.0% | 0.0% | 0.0% |" in text
    assert "auto-approved no document with a wrong field" in text and "Note:" not in text


def test_comparison_warns_about_unfair_runs_fallbacks_and_silent_errors():
    text = compare(report(documents=136), report(documents=40, fallback=0.25, silent=["doc_0007"]), ("A", "B"))
    assert "different documents" in text and "25% of B's invoices fell back" in text
    assert "B auto-approved 1 document(s) with a wrong field:** doc_0007" in text


def test_cli_reads_directories_and_writes_markdown(tmp_path, capsys):
    for name in ("offline", "llm"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "latest.json").write_text(json.dumps(report()))
    out = tmp_path / "comparison.md"
    assert main([str(tmp_path / "offline"), str(tmp_path / "llm"), "--labels", "Offline", "Model", "--out", str(out)]) == 0
    assert out.read_text().startswith("# Offline vs Model") and "Offline vs Model" in capsys.readouterr().out
    assert main([str(tmp_path / "missing"), str(tmp_path / "llm")]) == 2
    with pytest.raises(FileNotFoundError):
        load_report(tmp_path / "nowhere")


def test_document_by_document_changes(tmp_path):
    before = report() | {"errors": [
        {"document": "doc_1", "field": "vendor_iban", "expected": "DE65", "predicted": "IBANDE65", "route": "review"},
        {"document": "doc_2", "field": "due_date", "expected": None, "predicted": "2026-12-12", "route": "review"}]}
    after = report() | {"errors": [
        {"document": "doc_2", "field": "due_date", "expected": None, "predicted": "2026-12-12", "route": "review"},
        {"document": "doc_3", "field": "total", "expected": "10.00", "predicted": "1.00", "route": "auto_approve"}]}
    preds_before = {"doc_1": {"route": "review", "reasons": ["validation:iban_invalid_checksum"]},
                    "doc_2": {"route": "review"}, "doc_3": {"route": "auto_approve"}}
    preds_after = {"doc_1": {"route": "auto_approve", "reasons": []}, "doc_2": {"route": "review"},
                   "doc_3": {"route": "auto_approve"}}
    text = compare(before, after, ("Run 1", "Run 2"), preds_before, preds_after)
    assert "**Field mistakes fixed (1)**, as Run 1 → Run 2:\n- doc_1 IBAN: `IBANDE65` → `DE65` (correct)" in text
    assert "**New field mistakes (1)**, as expected → Run 2:\n- doc_3 Total: `10.00` → `1.00` (**auto-approved**)" in text
    assert "**Mistakes in both runs (1)**: doc_2 Due date." in text
    assert "- doc_1: review → straight through" in text

    for name, rep, preds in (("a", before, preds_before), ("b", after, preds_after)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "latest.json").write_text(json.dumps(rep))
        (tmp_path / name / "predictions.jsonl").write_text(
            "\n".join(json.dumps({"id": k, **v}) for k, v in preds.items()))
    out = tmp_path / "c.md"
    assert main([str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(out)]) == 0
    assert "Invoices that changed route (1)" in out.read_text()


def test_comparison_says_how_each_model_run_was_made():
    from evals.compare import _agent_note

    assert _agent_note({"extractor_chain": "heuristic"}) == ""
    assert _agent_note({"extractor_chain": "openai:m,heuristic"}) == " (single read, no agent)"  # a 1.1 report
    assert _agent_note({"extractor_chain": "openai:m", "agent_max_revisions": 2}) == " (agent, up to 2 revision rounds)"
    assert _agent_note({"extractor_chain": "openai:m", "agent_max_revisions": 2, "page_images": True}).endswith(
        "rounds, with page images)")


def test_a_blank_chain_means_the_offline_fallback():
    from docflow.config import Settings

    assert Settings(_env_file=None, extractor_chain=" ").chain() == ["heuristic"]
    assert Settings(_env_file=None, extractor_chain="openai:m,heuristic").uses_models()
