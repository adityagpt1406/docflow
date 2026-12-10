"""The invoice agent, as a LangGraph state graph.

    read ──► check ──► (problems left, rounds left, last revision helped?) ──► revise ──► check ...
                 └──► finish

* **read**: the model reads the document (page images + text) and records the invoice as JSON.
* **check**: the reading is tested against the document itself (``docflow.checks``). The best reading so far is
  kept; a revision replaces it only if it has fewer (weighted) problems, so a model can't make a good reading
  worse by "fixing" a correct value to make a check pass.
* **revise**: the problems go back to the model, which records a corrected invoice.
* **finish**: the best reading is normalised (typed amounts, ISO dates, codes), every value is located on the
  page, and the document gets its status: ``extracted`` (every check passed), ``needs_attention`` (problems
  left after the last round) or ``not_invoice``.

New steps (a vendor lookup, a second model for hard cases, a human approval step) are new nodes and edges.
"""

from __future__ import annotations

import json
import time
from decimal import Decimal
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from docflow.checks import Problem, check, feedback, ground, weight
from docflow.config import Settings
from docflow.model import ChatModel, ModelError
from docflow.normalize import normalize_reading
from docflow.schema import Reading, Usage


class AgentState(TypedDict, total=False):
    text: str
    scanned: bool  # the text is OCR output (a scan or photo), so the checks treat it as approximate
    images: list[bytes]
    # the latest answer
    reading: Reading
    content: str
    # the best answer so far
    best: Reading
    best_content: str
    problems: list[Problem]
    improved: bool
    revision_failed: bool
    round: int
    steps: list[dict[str, Any]]
    usage: Usage
    started: float
    # the result
    status: str
    seconds: float


def build_agent(model: ChatModel, settings: Settings):
    tolerance = Decimal(settings.amount_tolerance)

    def read(state: AgentState) -> AgentState:
        answer = model.read(state["text"], state["images"])  # a failure here fails the document
        usage = Usage()
        usage.add(answer.usage)
        return {"reading": answer.reading, "content": answer.content, "round": 0, "usage": usage,
                "steps": [], "started": state.get("started", time.monotonic())}

    def check_node(state: AgentState) -> AgentState:
        reading, steps = state["reading"], list(state["steps"])
        problems = check(reading, state["text"], tolerance, state.get("scanned", False))
        if state["round"] == 0:
            steps.append({"step": "read", "document_type": reading.document_type,
                          "fields": {n: fv.raw for n, fv in reading.fields.items()},
                          "problems": [p.to_dict() for p in problems]})
            return {"best": reading, "best_content": state["content"], "problems": problems, "improved": True,
                    "steps": steps}
        reading, content, restored = _keep_unflagged_values(state["best"], reading, state["content"],
                                                             state["problems"])
        if restored:
            problems = check(reading, state["text"], tolerance, state.get("scanned", False))
        improved = weight(problems) < weight(state["problems"])
        steps.append({"step": "revise", "round": state["round"], "outcome": "kept" if improved else "discarded",
                      "changes": _changes(state["best"], reading), "restored": restored,
                      "problems": [p.to_dict() for p in problems]})
        if not improved:
            return {"improved": False, "steps": steps}
        return {"best": reading, "best_content": content, "problems": problems, "improved": True, "steps": steps}

    def next_step(state: AgentState) -> str:
        # problems that weigh nothing (OCR couldn't confirm an optional value) aren't worth another round
        if (weight(state["problems"]) > (0, 0) and state["improved"]
                and state["round"] < settings.max_revisions):
            return "revise"
        return "finish"

    def revise(state: AgentState) -> AgentState:
        round_no = state["round"] + 1
        try:
            answer = model.revise(state["text"], state["images"], state["best_content"], feedback(state["problems"]))
        except ModelError as exc:  # the best reading so far still stands
            steps = [*state["steps"], {"step": "revise", "round": round_no, "outcome": "failed", "error": str(exc)}]
            return {"round": round_no, "steps": steps, "revision_failed": True}
        usage = state["usage"].model_copy()
        usage.add(answer.usage)
        return {"reading": answer.reading, "content": answer.content, "round": round_no, "usage": usage,
                "revision_failed": False}

    def finish(state: AgentState) -> AgentState:
        best = state["best"].model_copy(deep=True)
        normalize_reading(best)
        if state["text"].strip():
            ground(state["text"], best, state.get("scanned", False))
        else:
            best.warnings.append("no_text_layer: values were read from the page images and couldn't be checked")
        if best.document_type not in (None, "invoice"):
            status = "not_invoice"
        else:
            status = "needs_attention" if state["problems"] else "extracted"
        return {"best": best, "status": status, "seconds": round(time.monotonic() - state["started"], 2)}

    graph = StateGraph(AgentState)
    graph.add_node("read", read)
    graph.add_node("check", check_node)
    graph.add_node("revise", revise)
    graph.add_node("finish", finish)
    graph.add_edge(START, "read")
    graph.add_edge("read", "check")
    graph.add_conditional_edges("check", next_step, {"revise": "revise", "finish": "finish"})
    graph.add_conditional_edges("revise", lambda s: "finish" if s.get("revision_failed") else "check",
                                {"check": "check", "finish": "finish"})
    graph.add_edge("finish", END)
    return graph.compile()


# Problems that say a value is wrong, so emptying that field is a fix.
WRONG_VALUE = frozenset({"not_on_page", "misused_value", "unreadable_value", "tax_in_parts"})


def _keep_unflagged_values(best: Reading, revised: Reading, content: str,
                           problems: list[Problem]) -> tuple[Reading, str, list[str]]:
    """A revision is judged as a whole, so a real fix could carry along values the model dropped for no reason
    (it emptied three correct amounts while fixing a bank account). A value can only be emptied when a check
    said that value is wrong; any other dropped value is put back."""
    flagged = {p.field for p in problems if p.code in WRONG_VALUE}
    restored = [n for n, fv in best.fields.items()
                if fv.raw not in (None, "") and revised.field(n).raw in (None, "") and n not in flagged]
    if not restored:
        return revised, content, []
    revised = revised.model_copy(deep=True)
    for name in restored:
        revised.fields[name] = best.field(name).model_copy()
    try:
        data = json.loads(content)
        for name in restored:
            data["fields"][name] = {"value": best.field(name).raw, "confidence": best.field(name).confidence}
        content = json.dumps(data, ensure_ascii=False)
    except (ValueError, KeyError, TypeError):
        pass  # the answer sent back next round keeps the blanks; the record itself has the values
    return revised, content, restored


def _changes(before: Reading, after: Reading) -> list[dict[str, str | None]]:
    out = []
    for name in before.fields:
        old, new = before.field(name).raw, after.field(name).raw
        if (old or None) != (new or None):
            out.append({"field": name, "before": old, "after": new})
    if len(before.line_items) != len(after.line_items):
        out.append({"field": "line_items", "before": str(len(before.line_items)), "after": str(len(after.line_items))})
    return out


def run_agent(agent, text: str, images: list[bytes], scanned: bool = False) -> AgentState:
    return agent.invoke({"text": text, "images": images, "scanned": scanned, "started": time.monotonic()},
                        {"recursion_limit": 50})
