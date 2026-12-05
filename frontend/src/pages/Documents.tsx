import { useCallback, useEffect, useRef, useState, type DragEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api";
import { Confidence, Empty, SkeletonRows, StatusTag, usePolling, useToast } from "../components";
import { money, relTime } from "../format";
import { reasonText } from "../labels";
import { useSession } from "../main";
import type { DocSummary, UploadResult } from "../types";

const FILTERS = [
  { value: "", label: "All" }, { value: "needs_review", label: "Needs review" }, { value: "received,processing", label: "Reading" },
  { value: "approved,exported", label: "Approved" }, { value: "rejected", label: "Rejected" }, { value: "failed", label: "Failed" },
];
const PAGE = 50;

function InTray({ onUploaded }: { onUploaded: () => void }) {
  const { config } = useSession();
  const toast = useToast();
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const [results, setResults] = useState<UploadResult[]>([]);

  async function send(files: File[]) {
    if (!files.length) return;
    setBusy(true);
    try {
      const { results } = await api.upload(files);
      setResults(results);
      const accepted = results.filter((r) => r.accepted).length;
      toast(`${accepted} of ${results.length} file${results.length > 1 ? "s" : ""} queued for reading`);
      onUploaded();
    } catch (e: any) {
      toast(e.message ?? "Upload failed", "error");
    } finally {
      setBusy(false);
    }
  }

  const drop = (e: DragEvent) => { e.preventDefault(); setOver(false); send([...e.dataTransfer.files]); };
  return (
    <div>
      <div className={`intray${over ? " over" : ""}`} onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)} onDrop={drop}>
        <svg width="40" height="40" viewBox="0 0 40 40" aria-hidden="true">
          <path d="M6 22l5-12h18l5 12v10H6z" fill="none" stroke="var(--ink-3)" strokeWidth="2" />
          <path d="M6 22h9a5 5 0 0010 0h9" fill="none" stroke="var(--ink-3)" strokeWidth="2" />
        </svg>
        <div className="grow">
          <strong>Drop invoices here</strong>
          <p>PDF, PNG, JPEG, TIFF, plain text or e-mail (.eml). Scans are read with OCR.</p>
        </div>
        <input ref={input} type="file" multiple hidden accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff,.txt,.eml"
          onChange={(e) => { send([...(e.target.files ?? [])]); e.target.value = ""; }} />
        <button className="btn primary" onClick={() => input.current?.click()} disabled={busy}>{busy ? "Uploading…" : "Choose files"}</button>
      </div>
      {config?.env === "demo" ? (
        <p className="demo-note">This is a public demo: other visitors can see what you upload, so use sample invoices only. Files up to {config.max_upload_mb} MB.</p>
      ) : null}
      {results.some((r) => !r.accepted || r.duplicate) ? (
        <ul className="upload-results">
          {results.filter((r) => !r.accepted || r.duplicate).map((r, i) => (
            <li key={i} className={r.accepted ? "muted" : ""} style={r.accepted ? undefined : { color: "var(--bad)" }}>
              {r.filename}: {r.accepted ? "already uploaded, opened the existing document" : r.message}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

export function DocumentsPage({ mode }: { mode: "all" | "queue" }) {
  const { me, config } = useSession();
  const navigate = useNavigate();
  const canRead = me.permissions.includes("read");
  const [status, setStatus] = useState(mode === "queue" ? "needs_review" : "");
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState(mode === "queue" ? "priority" : "newest");
  const [offset, setOffset] = useState(0);
  const [data, setData] = useState<{ items: DocSummary[]; total: number } | null>(null);

  useEffect(() => { setStatus(mode === "queue" ? "needs_review" : ""); setSort(mode === "queue" ? "priority" : "newest"); setOffset(0); }, [mode]);
  const load = useCallback(() => {
    if (!canRead) return;
    api.documents({ status, q: query, sort, limit: PAGE, offset }).then(setData).catch(() => undefined);
  }, [status, query, sort, offset, canRead]);
  useEffect(() => { const id = window.setTimeout(load, query ? 250 : 0); return () => window.clearTimeout(id); }, [load, query]);
  usePolling(load, Boolean(data?.items.some((d) => d.status === "received" || d.status === "processing")));

  return (
    <>
      <header className="page-head">
        <div>
          <h1>{mode === "queue" ? "Review queue" : canRead ? "All documents" : "Upload"}</h1>
          <p>{mode === "queue" ? "Invoices the pipeline wasn't sure about, most urgent first: large amounts, fraud signals and due dates come to the top."
            : "Everything received, with what the pipeline decided and why."}</p>
        </div>
      </header>
      {mode === "all" ? <InTray onUploaded={load} /> : null}
      {!canRead ? null : (
        <>
          <div className="toolbar">
            {mode === "all" ? (
              <div className="segmented" role="group" aria-label="Filter by status">
                {FILTERS.map((f) => (
                  <button key={f.value} aria-pressed={status === f.value} onClick={() => { setStatus(f.value); setOffset(0); }}>{f.label}</button>
                ))}
              </div>
            ) : null}
            <span className="grow" />
            <label className="visually-hidden" htmlFor="search">Search</label>
            <input id="search" className="input" placeholder="Search vendor, invoice number or file" value={query}
              onChange={(e) => { setQuery(e.target.value); setOffset(0); }} style={{ width: 280 }} />
            <label className="visually-hidden" htmlFor="sort">Sort</label>
            <select id="sort" className="input" value={sort} onChange={(e) => setSort(e.target.value)}>
              <option value="priority">Most urgent first</option>
              <option value="newest">Newest first</option>
              <option value="oldest">Oldest first</option>
              <option value="confidence">Least confident first</option>
            </select>
          </div>
          {!data ? <SkeletonRows /> : data.items.length === 0 ? (
            mode === "queue"
              ? <Empty title="Nothing waiting for review">Every processed invoice has been handled. New exceptions appear here automatically.</Empty>
              : <Empty title="No documents match">Try another filter, or drop invoices into the tray above.</Empty>
          ) : (
            <>
              <div className="table-wrap">
                <table className="ledger">
                  <thead>
                    <tr>
                      <th>Vendor and invoice</th>
                      <th>{mode === "queue" ? "Why it's here" : "Status"}</th>
                      <th className="num">Total</th>
                      <th>Confidence</th>
                      <th>Received</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.items.map((d) => (
                      <tr key={d.id} className="link" onClick={() => navigate(`/documents/${d.id}`)}>
                        <td>
                          <Link className="rowlink" to={`/documents/${d.id}`} onClick={(e) => e.stopPropagation()}>
                            {d.vendor_name ?? d.filename}
                          </Link>
                          <span className="sub">{d.invoice_number ? `Invoice ${d.invoice_number}` : d.filename}</span>
                        </td>
                        <td>
                          {mode === "queue"
                            ? <span className="small">{d.route_reasons.slice(0, 2).map((r) => reasonText(r, config?.rules)).join("; ")}
                                {d.route_reasons.length > 2 ? ` and ${d.route_reasons.length - 2} more` : ""}</span>
                            : <StatusTag status={d.status} />}
                          {d.error_count ? <span className="sub" style={{ color: "var(--bad)" }}>{d.error_count} blocking issue{d.error_count > 1 ? "s" : ""}</span> : null}
                        </td>
                        <td className="num">{money(d.total, d.currency)}</td>
                        <td><Confidence value={d.confidence} /></td>
                        <td className="small">{relTime(d.created_at)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="pager">
                <span>{offset + 1}–{Math.min(offset + PAGE, data.total)} of {data.total}</span>
                <span>
                  <button className="btn quiet" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>Previous</button>
                  <button className="btn quiet" disabled={offset + PAGE >= data.total} onClick={() => setOffset(offset + PAGE)}>Next</button>
                </span>
              </div>
            </>
          )}
        </>
      )}
    </>
  );
}
