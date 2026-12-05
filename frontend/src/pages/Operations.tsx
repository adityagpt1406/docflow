import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { Empty, SkeletonRows, StatementRow, usePolling, useToast } from "../components";
import { pct, relTime } from "../format";
import { useSession } from "../main";
import type { Job } from "../types";

export function OperationsPage() {
  const { me, config } = useSession();
  const toast = useToast();
  const [jobs, setJobs] = useState<{ items: Job[]; stats: Record<string, number> } | null>(null);
  const load = () => api.jobs("dead").then(setJobs).catch(() => undefined);
  useEffect(() => { load(); }, []);
  usePolling(load, true, 10000);

  async function retry(job: Job) {
    try { await api.retryJob(job.id); toast("Job queued again."); load(); } catch (e: any) { toast(e.message, "error"); }
  }

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Operations</h1>
          <p>Queue health, jobs that ran out of retries, and the configuration the pipeline is running with.</p>
        </div>
      </header>
      <div className="grid-2">
        <div className="stack">
          {jobs ? (
            <section className="statement">
              <h2>Job queue</h2>
              <StatementRow label="Waiting" value={jobs.stats.queued ?? 0} />
              <StatementRow label="Running" value={jobs.stats.running ?? 0} />
              <StatementRow label="Finished" value={jobs.stats.succeeded ?? 0} />
              <StatementRow total label="Dead-lettered" value={jobs.stats.dead ?? 0} />
            </section>
          ) : <SkeletonRows rows={4} />}
          {config ? (
            <section className="panel">
              <h2>Configuration</h2>
              <dl className="kv">
                <dt>Extractors</dt><dd>{config.extractors.map((e) => `${e.name}${e.fallback_only ? " (fallback)" : ""}${e.circuit !== "closed" ? `, circuit ${e.circuit}` : ""}`).join(", ")}</dd>
                <dt>Escalate below</dt><dd>{pct(config.escalate_below_confidence, 0)} confidence</dd>
                <dt>Auto-approve at</dt><dd>{pct(config.auto_approve_min_confidence, 0)} required, {pct(config.optional_field_min_confidence, 0)} optional fields</dd>
                <dt>Approval limit</dt><dd>{config.approval_amount_limit}</dd>
                <dt>Shadow mode</dt><dd>{config.shadow_mode ? "On: nothing is approved automatically" : "Off"}</dd>
                <dt>Export</dt><dd>{config.export_connector}</dd>
                <dt>Currencies</dt><dd>{config.allowed_currencies.join(", ")}</dd>
                <dt>Uploads</dt><dd>Up to {config.max_upload_mb} MB and {config.max_pages} pages</dd>
                <dt>Version</dt><dd>{config.version} ({config.env})</dd>
              </dl>
            </section>
          ) : null}
        </div>
        <div className="stack">
          <section className="panel">
            <h2>Dead-letter queue</h2>
            {!jobs ? <div className="skeleton" /> : jobs.items.length === 0 ? (
              <Empty title="No dead-lettered jobs">Failed jobs are retried with backoff and land here only after the last attempt.</Empty>
            ) : (
              <div className="table-wrap" style={{ border: 0 }}>
                <table className="ledger">
                  <thead><tr><th>Job</th><th>Last error</th><th className="num">Attempts</th><th>Failed</th><th /></tr></thead>
                  <tbody>
                    {jobs.items.map((job) => (
                      <tr key={job.id}>
                        <td>{job.kind === "export" ? "Export" : "Processing"}{job.document_id ? <span className="sub"><Link to={`/documents/${job.document_id}`}>Open document</Link></span> : null}</td>
                        <td className="small">{job.last_error}</td>
                        <td className="num">{job.attempts} of {job.max_attempts}</td>
                        <td className="small">{relTime(job.finished_at)}</td>
                        <td>
                          <button className="btn" disabled={me.role !== "admin"} title={me.role !== "admin" ? "Only admins can retry jobs" : undefined}
                            onClick={() => retry(job)}>Retry</button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
          {config ? (
            <section className="panel">
              <h2>Validation rules</h2>
              <div className="table-wrap" style={{ border: 0 }}>
                <table className="ledger">
                  <thead><tr><th>Rule</th><th>Effect</th><th>Kind</th></tr></thead>
                  <tbody>
                    {Object.entries(config.rules).map(([code, rule]) => (
                      <tr key={code}><td>{rule.description}<span className="sub">{code}</span></td>
                        <td><span className={`tag ${rule.severity === "error" ? "bad" : "warn"}`}>{rule.severity === "error" ? "Blocks approval" : "Warning"}</span></td>
                        <td className="small">{rule.category === "consistency" ? "Reading error" : "Business risk"}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          ) : null}
        </div>
      </div>
    </>
  );
}
