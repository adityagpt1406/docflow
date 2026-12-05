import { useEffect, useState } from "react";
import { api, ApiError } from "../api";
import { Reliability } from "../charts";
import { Empty, SkeletonRows, StatementRow, Tick } from "../components";
import { money, ms, pct, relTime } from "../format";
import { FIELD_LABELS, reasonText } from "../labels";
import { useSession } from "../main";
import type { EvalReport } from "../types";

const val = (v: unknown) => (typeof v === "number" ? String(Number(v.toFixed(4))) : String(v ?? "—"));
const GATE_NAMES: Record<string, string> = {
  "routing.auto_approve_precision": "Auto-approve precision", "routing.silent_errors": "Silent errors",
  "routing.signal_recall": "Planted problems caught", "guardrails.injection_recall": "Injection recall",
  "guardrails.injection_false_positive_rate": "Injection false alarms", "guardrails.pii_leaks_in_logs": "PII leaks in logs",
  "guardrails.pii_leaks_in_prompts": "PII leaks in prompts", "guardrails.grounding_rate": "Values found on the page",
  "classification.accuracy": "Document-type accuracy", "fields.macro_accuracy": "Field accuracy",
  "line_items.f1": "Line-item F1", "routing.stp_rate_eligible": "Straight-through rate", "calibration.ece": "Calibration error (ECE)",
  "performance.latency_p95_ms": "Latency p95, ms",
};

export function EvalsPage() {
  const { config } = useSession();
  const [report, setReport] = useState<EvalReport | null>(null);
  const [missing, setMissing] = useState(false);
  const [slice, setSlice] = useState<"tag" | "template" | "format">("tag");
  useEffect(() => {
    api.evals().then(setReport).catch((e) => (e instanceof ApiError && e.status === 404 ? setMissing(true) : setMissing(true)));
  }, []);

  if (missing) return <Empty title="No eval report yet">Run <code>make eval</code> to replay the labelled dataset through the pipeline, then reload this page.</Empty>;
  if (!report) return <SkeletonRows rows={8} />;
  const { meta, routing, fields, guardrails, calibration, performance } = report;
  const gates = (report.gates ?? []) as { metric: string; value: unknown; rule: Record<string, number>; passed: boolean; detail: string }[];
  const failed = gates.filter((g) => !g.passed).length;

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Evals</h1>
          <p>{meta.documents} labelled documents from {meta.dataset} replayed through the real pipeline with the <code>{meta.extractor_chain}</code> chain, {relTime(meta.generated_at)}.</p>
        </div>
        <span className={`tag ${failed ? "bad" : "ok"}`}>{failed ? `${failed} gate${failed > 1 ? "s" : ""} failing` : "All release gates pass"}</span>
      </header>

      <div className="grid-2">
        <div className="stack">
          <section className="panel">
            <h2>Release gates</h2>
            <ul className="gates">
              {gates.map((g) => (
                <li key={g.metric}>
                  <Tick pass={g.passed} />
                  <span>{GATE_NAMES[g.metric] ?? g.metric}{g.detail ? <span className="small" style={{ color: "var(--bad)" }}> {g.detail}</span> : null}</span>
                  <span className="rule">{Object.entries(g.rule).map(([k, v]) => `${k} ${v}`).join(", ")}</span>
                  <span className="val">{val(g.value)}</span>
                </li>
              ))}
            </ul>
          </section>
          <section className="statement">
            <h2>Summary</h2>
            <StatementRow label="Auto-approve precision" value={pct(routing.auto_approve_precision)} note="Of everything paid without a person, the share that was fully correct" />
            <StatementRow label="Silent errors" value={routing.silent_errors} note="Wrong documents that skipped review" />
            <StatementRow label="Planted problems caught" value={pct(routing.signal_recall)} />
            <StatementRow label="Straight-through rate" value={pct(routing.stp_rate_eligible)} note="Of documents with nothing wrong" />
            <StatementRow label="Field accuracy" value={pct(fields.macro_accuracy)} note={`Every field right on ${pct(fields.document_exact_match)} of invoices`} />
            <StatementRow label="Line-item F1" value={pct(report.line_items.f1)} />
            <StatementRow label="Injection recall" value={pct(guardrails.injection_recall)} note={`False alarms ${pct(guardrails.injection_false_positive_rate)}`} />
            <StatementRow label="PII leaks" value={guardrails.pii_leaks_in_logs + guardrails.pii_leaks_in_prompts} note={`${guardrails.pii_values_checked} values checked in logs and prompts`} />
            <StatementRow label="Latency, p95" value={ms(performance.latency_p95_ms)} />
            <StatementRow total label="Cost per document" value={money(performance.cost_per_document_usd ?? 0, "USD")} />
          </section>
        </div>

        <div className="stack">
          <section className="panel">
            <h2>Field accuracy</h2>
            <div className="table-wrap" style={{ border: 0 }}>
              <table className="ledger">
                <thead><tr><th>Field</th><th className="num">Accuracy</th><th className="num">Precision</th><th className="num">Recall</th><th className="num">F1</th><th className="num">Present</th></tr></thead>
                <tbody>
                  {Object.entries(fields.per_field as Record<string, any>).map(([name, m]) => (
                    <tr key={name}><td>{FIELD_LABELS[name] ?? name}</td><td className="num">{pct(m.accuracy)}</td><td className="num">{pct(m.precision)}</td>
                      <td className="num">{pct(m.recall)}</td><td className="num">{pct(m.f1)}</td><td className="num">{m.support}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <div className="grid-2" style={{ gridTemplateColumns: "minmax(0,1fr) minmax(0,1fr)" }}>
            <section className="panel">
              <h2>Planted problems</h2>
              <ul className="gates">
                {Object.entries(routing.signal_recall_by_type as Record<string, any>).map(([signal, s]) => (
                  <li key={signal} style={{ gridTemplateColumns: "26px minmax(0,1fr) auto" }}>
                    <Tick pass={s.caught === s.total} /><span>{reasonText(signal, config?.rules)}</span><span className="val">{s.caught} of {s.total}</span>
                  </li>
                ))}
              </ul>
            </section>
            <section className="panel">
              <h2>Calibration</h2>
              <Reliability bins={calibration.bins} />
              <p className="small muted">Points on the dashed line mean confidence matches accuracy. Expected calibration error {calibration.ece}.
                {report.threshold_sweep.recommended_threshold !== null ? ` Lowest threshold keeping 99% precision: ${report.threshold_sweep.recommended_threshold}.` : ""}</p>
            </section>
          </div>

          <section className="panel">
            <h2>By slice</h2>
            <div className="segmented" role="group" aria-label="Slice by" style={{ marginBottom: 12 }}>
              {(["tag", "template", "format"] as const).map((s) => <button key={s} aria-pressed={slice === s} onClick={() => setSlice(s)}>{{ tag: "Scenario", template: "Layout", format: "File type" }[s]}</button>)}
            </div>
            <div className="table-wrap" style={{ border: 0 }}>
              <table className="ledger">
                <thead><tr><th>Slice</th><th className="num">Documents</th><th className="num">Field accuracy</th><th className="num">Straight through</th><th className="num">Routed as expected</th></tr></thead>
                <tbody>
                  {Object.entries(report.slices[slice] as Record<string, any>).map(([name, s]) => (
                    <tr key={name}><td>{name.replace(/_/g, " ")}</td><td className="num">{s.documents}</td><td className="num">{pct(s.field_accuracy)}</td>
                      <td className="num">{pct(s.stp_rate)}</td><td className="num">{pct(s.routed_as_expected)}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="panel">
            <h2>Confident mistakes first</h2>
            {report.errors.length ? (
              <div className="table-wrap" style={{ border: 0 }}>
                <table className="ledger">
                  <thead><tr><th>Document</th><th>Field</th><th>Expected</th><th>Read</th><th className="num">Confidence</th><th>Route</th></tr></thead>
                  <tbody>
                    {(report.errors as any[]).slice(0, 15).map((e, i) => (
                      <tr key={i}><td>{e.document}<span className="sub">{e.template}, {e.format}</span></td><td>{FIELD_LABELS[e.field] ?? e.field}</td>
                        <td>{e.expected ?? "empty"}</td><td>{e.predicted ?? "empty"}</td><td className="num">{e.confidence !== null ? pct(e.confidence, 0) : "—"}</td>
                        <td>{e.route === "auto_approve" ? <span className="tag bad">auto-approved</span> : "review"}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : <p className="muted">Every field was read correctly.</p>}
          </section>
        </div>
      </div>
    </>
  );
}
