import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { HBars, Histogram, StackedColumns } from "../charts";
import { Empty, SkeletonRows, StatementRow, usePolling } from "../components";
import { money, ms, pct } from "../format";
import { FIELD_LABELS, reasonText } from "../labels";
import { useSession } from "../main";
import type { Dashboard } from "../types";

const SERIES = [
  { key: "auto_approved", label: "Straight through", color: "var(--ok)" },
  { key: "human_approved", label: "Approved by a reviewer", color: "var(--accent)" },
  { key: "in_review", label: "Waiting for review", color: "var(--warn)" },
  { key: "rejected", label: "Rejected", color: "var(--ink-3)" },
  { key: "failed", label: "Failed", color: "var(--bad)" },
];

export function DashboardPage() {
  const { config } = useSession();
  const [data, setData] = useState<Dashboard | null>(null);
  const [error, setError] = useState<string | null>(null);
  const load = () => api.dashboard(14).then(setData).catch((e) => setError(e.message));
  useEffect(() => { load(); }, []);
  usePolling(load, true, 20000);

  if (error) return <Empty title="The dashboard couldn't load">{error}</Empty>;
  if (!data) return <SkeletonRows rows={8} />;
  const t = data.totals;
  const reasons = data.review_reasons.map((r) => ({ label: reasonText(r.reason, config?.rules), value: r.count, title: r.reason }));

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Dashboard</h1>
          <p>The last {data.window_days} days of invoice processing, and where people are still needed.</p>
        </div>
        <Link className="btn primary" to="/review">Open review queue</Link>
      </header>

      {t.documents === 0 ? (
        <Empty title="No documents yet">Upload invoices on the <Link to="/documents">documents page</Link> and the numbers will appear here.</Empty>
      ) : (
        <div className="grid-2">
          <section className="statement" aria-label="Summary" style={{ gridColumn: 1, gridRow: 1 }}>
            <h2>Statement</h2>
            <StatementRow label="Documents received" value={t.documents} />
            <StatementRow label="Processed" value={t.processed} note={t.processing || t.received ? `${t.processing + t.received} still being read` : undefined} />
            <StatementRow label="Straight-through rate" value={pct(data.stp_rate)}
              note={config?.shadow_mode ? `Shadow mode: would have been ${pct(data.would_stp_rate)}` : "Approved without a person"} />
            <StatementRow label="Waiting for review" value={data.review_queue.size}
              note={data.review_queue.oldest_age_hours !== null ? `Oldest has waited ${data.review_queue.oldest_age_hours} h` : undefined} />
            <StatementRow label="Field accuracy (reviewed)" value={pct(data.online_accuracy.field_accuracy)}
              note={`${data.online_accuracy.reviewed_documents} documents checked by people`} />
            <StatementRow label="Average confidence" value={pct(data.avg_confidence)} />
            <StatementRow label="Latency, p50 / p95" value={`${ms(data.latency_ms.p50)} / ${ms(data.latency_ms.p95)}`} />
            <StatementRow label="Dead-letter jobs" value={data.queue.dead ?? 0}
              note={data.queue.dead ? <Link to="/operations">Inspect and retry</Link> : undefined} />
            <StatementRow total label="Extraction cost" value={money(data.cost.total_usd, "USD")}
              note={data.cost.per_document_usd !== null ? `${money(data.cost.per_document_usd, "USD")} per document` : undefined} />
          </section>

          <div className="stack" style={{ gridColumn: 2, gridRow: "1 / span 2" }}>
            <section className="panel">
              <h2>Outcomes per day</h2>
              <StackedColumns data={data.throughput} series={SERIES} />
            </section>
            <section className="panel">
              <h2>Why documents need people</h2>
              {reasons.length ? <HBars rows={reasons} /> : <p className="muted">Nothing has needed review yet.</p>}
            </section>
          </div>
          <div className="stack" style={{ gridColumn: 1, gridRow: 2 }}>
              <section className="panel">
                <h2>Confidence</h2>
                <p className="small muted" style={{ marginTop: -6 }}>Lowest field confidence per document</p>
                <Histogram buckets={data.confidence_histogram} />
                {data.online_accuracy.corrections_by_field.length ? (
                  <>
                    <h3 style={{ marginTop: 16 }}>Fields reviewers corrected</h3>
                    <HBars rows={data.online_accuracy.corrections_by_field.filter((c) => c.corrected).map((c) => ({
                      label: FIELD_LABELS[c.field] ?? c.field, value: c.corrected, title: `${c.corrected} of ${c.compared}` }))} />
                  </>
                ) : null}
              </section>
          </div>
        </div>
      )}
    </>
  );
}
