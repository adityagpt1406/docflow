"""Read one labelled invoice with an extractor chain and compare the result with the ground truth.

    python -m evals.smoke --chain "openai:docflow-llm,heuristic"

Prints every field (expected value, value read, confidence, right or wrong), which extractor actually
answered, and how long it took. With --summary it also writes those facts as JSON; the Colab notebook
uses that to estimate how long a full eval will take.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from docflow.config import get_settings
from docflow.extraction.base import FIELD_NAMES, AllProvidersFailedError, ExtractionInput
from docflow.extraction.postprocess import normalize_result
from docflow.extraction.router import build_router
from docflow.guardrails.pii import PIIVault
from docflow.ingest.text import extract_text
from docflow.ingest.validation import validate_upload
from evals.metrics import field_equal

ROOT = Path(__file__).resolve().parent


def pick(labels: list[dict[str, Any]], doc_id: str | None) -> dict[str, Any]:
    if doc_id:
        found = [label for label in labels if label["id"] == doc_id]
        if not found:
            raise SystemExit(f"No document {doc_id} in the dataset")
        return found[0]
    return next(label for label in labels if label["tags"] == ["clean"] and label["format"] == "pdf")


def short(value: Any, width: int) -> str:
    text = "—" if value is None else str(value)
    return text if len(text) <= width else text[: width - 1] + "…"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets" / "invoices_v1")
    parser.add_argument("--chain", help="extractor chain (default: DOCFLOW_EXTRACTOR_CHAIN)")
    parser.add_argument("--doc", help="document id, e.g. doc_0005 (default: the first clean PDF invoice)")
    parser.add_argument("--summary", type=Path, help="write a JSON summary to this file")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.ERROR)

    settings = get_settings()
    if args.chain:
        settings = settings.model_copy(update={"extractor_chain": args.chain})
    labels = [json.loads(line) for line in (args.dataset / "labels.jsonl").read_text().splitlines() if line.strip()]
    label = pick(labels, args.doc)
    reference = json.loads((args.dataset / "reference.json").read_text())
    known = [name for v in reference["vendors"] for name in [v["name"], *v.get("aliases", [])]]
    data = (args.dataset / "docs" / label["file"]).read_bytes()
    info = validate_upload(data, label["file"], settings.max_upload_bytes, settings.max_pages)
    text = extract_text(data, info.content_type).text
    vault = PIIVault()
    router = build_router(settings)
    primary = settings.chain()[0]

    summary: dict[str, Any] = {"document": label["id"], "chain": settings.extractor_chain}
    started = time.perf_counter()
    try:
        out = router.extract(ExtractionInput(text, vault.tokenize(text), vault, known))
    except AllProvidersFailedError as exc:
        print("Every extractor failed:")
        for attempt in exc.attempts:
            print(f"  {attempt.get('provider')}: {attempt.get('error', attempt.get('outcome'))}")
        summary.update(ok=False, attempts=exc.attempts)
        if args.summary:
            args.summary.write_text(json.dumps(summary, indent=2))
        return 1
    seconds = time.perf_counter() - started
    result = out.result
    normalize_result(result)
    fell_back = result.provider != primary

    layout = label["template"].replace("_", " ")
    print(f"{label['id']} ({layout} layout): read by {result.provider} in {seconds:.1f} s, "
          f"{result.usage.input_tokens:,} tokens in and {result.usage.output_tokens:,} out.")
    if fell_back:
        print("The first extractor in the chain did not produce a usable answer, so a fallback read it:")
        for attempt in result.attempts:
            if attempt.get("outcome") != "ok":
                print(f"  {attempt.get('provider')}: {attempt.get('error', attempt.get('outcome'))}")
    print()
    print(f"{'Field':<16} {'Expected':<30} {'Read':<30} {'Conf.':>5}")
    right = 0
    for name in FIELD_NAMES:
        expected = label["fields"].get(name)
        fv = result.field(name)
        ok = field_equal(name, expected, fv.value)
        right += ok
        mark = "✓" if ok else "✗"
        print(f"{name:<16} {short(expected, 30):<30} {short(fv.value, 30):<30} {fv.confidence:>5.2f}  {mark}")
    print(f"\n{right} of {len(FIELD_NAMES)} fields right; {len(result.line_items)} line items read "
          f"({len(label.get('line_items', []))} on the invoice).")
    rounds = [step for step in result.agent_steps if step.get("step") == "revise"]
    if rounds:
        kept = sum(step.get("outcome") == "kept" for step in rounds)
        print(f"The agent asked for {len(rounds)} revision{'s' if len(rounds) > 1 else ''}; kept {kept}.")
    print("Confidence here is before DocFlow's checks; the pipeline raises or lowers it with grounding, "
          "arithmetic and the vendor master.")
    summary.update(ok=True, provider=result.provider, fell_back=fell_back, seconds=round(seconds, 2),
                   fields_right=right, fields_total=len(FIELD_NAMES), tokens_in=result.usage.input_tokens,
                   tokens_out=result.usage.output_tokens, attempts=result.attempts)
    if args.summary:
        args.summary.write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
