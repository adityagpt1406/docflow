import "@fontsource/atkinson-hyperlegible/400.css";
import "@fontsource/atkinson-hyperlegible/700.css";
import "@fontsource/barlow-condensed/600.css";
import "@fontsource/barlow-condensed/700.css";
import "./styles.css";

import { StrictMode, useCallback, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { api } from "./api";
import { FIELD_LABELS, STATUS_LABELS, fieldLabel, isBusy, money, problemLabel, seconds } from "./format";
import type { AppStatus, DocDetail, DocSummary, Step } from "./types";

function StatusChip({ status }: { status: DocSummary["status"] }) {
  return <span className={`chip ${status}`}>{STATUS_LABELS[status] ?? status}</span>;
}

function ModelPill({ status }: { status: AppStatus | null }) {
  if (!status) return null;
  return (
    <span className={`pill ${status.model_reachable ? "up" : "down"}`} title={status.model_error ?? "The model server answers"}>
      <i /> {status.model}
      {status.page_images ? " · vision" : ""}
    </span>
  );
}

function Upload({ onDone, status }: { onDone: () => void; status: AppStatus | null }) {
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [samples, setSamples] = useState<string[]>([]);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    api.samples().then(setSamples).catch(() => setSamples([]));
  }, []);

  const send = async (files: File[]) => {
    if (!files.length) return;
    setBusy(true);
    setMessage(null);
    try {
      const results = await api.upload(files);
      const rejected = results.filter((r) => r.error);
      setMessage(rejected.length ? rejected.map((r) => `${r.filename}: ${r.error}`).join(" · ") : null);
      onDone();
    } catch (e) {
      setMessage((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const trySample = async () => {
    if (!samples.length) return;
    const name = samples[Math.floor(Math.random() * samples.length)];
    try {
      await api.addSample(name);
      onDone();
    } catch (e) {
      setMessage((e as Error).message);
    }
  };

  return (
    <section
      className={`drop ${over ? "over" : ""}`}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); send(Array.from(e.dataTransfer.files)); }}
    >
      <input ref={input} type="file" multiple hidden accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff,.webp,.txt,.eml"
        onChange={(e) => { send(Array.from(e.target.files ?? [])); e.target.value = ""; }} />
      <div>
        <strong>Drop invoices here</strong>
        <span className="muted"> PDF, scan or photo, up to {status?.max_upload_mb ?? 15} MB each</span>
      </div>
      <div className="actions">
        <button className="primary" disabled={busy} onClick={() => input.current?.click()}>
          {busy ? "Uploading…" : "Choose files"}
        </button>
        {samples.length > 0 && <button onClick={trySample}>Try a sample invoice</button>}
      </div>
      {message && <p className="error small">{message}</p>}
    </section>
  );
}

function DocumentList({ docs, selected, onSelect }: { docs: DocSummary[]; selected: string | null; onSelect: (id: string) => void }) {
  if (!docs.length) return <p className="empty">No documents yet. Upload an invoice or try a sample.</p>;
  return (
    <table className="list">
      <thead>
        <tr><th>Status</th><th>Vendor</th><th>Invoice</th><th>Date</th><th className="num">Total</th></tr>
      </thead>
      <tbody>
        {docs.map((d) => (
          <tr key={d.id} className={d.id === selected ? "selected" : ""} onClick={() => onSelect(d.id)}>
            <td><StatusChip status={d.status} /></td>
            <td>
              {d.vendor_name ?? (d.status === "failed" ? <span className="error small">{d.error}</span> : "—")}
              <div className="file" title={d.filename}>{d.filename}</div>
            </td>
            <td className="nowrap">{d.invoice_number ?? "—"}</td>
            <td className="nowrap">{d.invoice_date ?? "—"}</td>
            <td className="num">{d.total ? money(d.total, d.currency) : "—"}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Preview({ doc }: { doc: DocDetail }) {
  if (doc.content_type === "application/pdf" || doc.content_type.startsWith("image/")) {
    const pages = Math.min(doc.pages ?? 1, 5);
    return (
      <div className="pages">
        {Array.from({ length: pages }, (_, i) => (
          <img key={i} className="preview" src={api.pageUrl(doc.id, i + 1)} alt={`${doc.filename}, page ${i + 1}`} />
        ))}
        <a className="small" href={api.fileUrl(doc.id)} target="_blank" rel="noreferrer">Open the original</a>
      </div>
    );
  }
  return <pre className="preview text">{doc.text}</pre>;
}

function AgentSteps({ steps }: { steps: Step[] }) {
  if (!steps.length) return null;
  return (
    <ol className="steps">
      {steps.map((s, i) => (
        <li key={i} className={s.outcome ?? s.step}>
          <strong>
            {s.step === "read"
              ? `Read the document${s.document_type ? `: ${s.document_type.replace("_", " ")}` : ""}`
              : s.outcome === "kept" ? `Revision ${s.round}: kept`
              : s.outcome === "failed" ? `Revision ${s.round}: failed`
              : `Revision ${s.round}: no better, earlier reading kept`}
          </strong>
          {s.changes && s.changes.length > 0 && (
            <span>Changed {s.changes.map((c) => fieldLabel(c.field)).join(", ")}.</span>
          )}
          <span>
            {s.error ? s.error
              : s.problems && s.problems.length
                ? `Checks found: ${[...new Set(s.problems.map((p) => problemLabel(p.code, p.field)))].join("; ")}.`
                : "Every check passed."}
          </span>
        </li>
      ))}
    </ol>
  );
}

function Detail({ id, onChanged }: { id: string; onChanged: () => void }) {
  const [doc, setDoc] = useState<DocDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => api.get(id).then(setDoc).catch((e) => setError(e.message)), [id]);
  useEffect(() => { setDoc(null); load(); }, [load]);
  useEffect(() => {
    if (!doc || !isBusy(doc.status)) return;
    const t = setTimeout(load, 1500);
    return () => clearTimeout(t);
  }, [doc, load]);

  if (error) return <p className="error">{error}</p>;
  if (!doc) return <p className="muted">Loading…</p>;
  const problemFields = new Set(doc.problem_list.map((p) => p.field).filter(Boolean));

  return (
    <article className="detail">
      <header>
        <div>
          <h2>{doc.fields?.vendor_name?.value ?? doc.filename}</h2>
          <p className="muted small">
            {doc.filename} · <StatusChip status={doc.status} />
            {doc.seconds !== null && <> · {seconds(doc.seconds)}, {doc.model_calls} model call{doc.model_calls === 1 ? "" : "s"}</>}
            {doc.model && <> · {doc.model}</>}
          </p>
        </div>
        <button disabled={isBusy(doc.status)} onClick={async () => { await api.reprocess(doc.id); onChanged(); load(); }}>
          Read again
        </button>
      </header>

      {isBusy(doc.status) && <p className="working">The agent is reading this document…</p>}
      {doc.status === "failed" && <p className="error">{doc.error}</p>}
      {doc.status === "not_invoice" && <p className="note">The agent says this is a {doc.document_type?.replace("_", " ")}, not an invoice, so no invoice was recorded.</p>}
      {doc.status === "needs_attention" && (
        <div className="note warn">
          <strong>Check these before using the data:</strong>
          <ul>{doc.problem_list.map((p, i) => <li key={i}>{problemLabel(p.code, p.field)}</li>)}</ul>
        </div>
      )}

      <div className="split">
        <Preview doc={doc} />
        <div>
          {doc.fields && (
            <section>
              <h3>Invoice</h3>
              <table className="fields">
                <tbody>
                  {Object.keys(FIELD_LABELS).map((name) => {
                    const f = doc.fields![name];
                    const amount = ["subtotal", "tax_amount", "total"].includes(name);
                    return (
                      <tr key={name} className={problemFields.has(name) ? "flag" : ""}>
                        <th>{fieldLabel(name)}</th>
                        <td className={amount ? "num" : ""}>{f?.value === null || f?.value === undefined ? <span className="muted">—</span> : amount ? money(f.value) : f.value}</td>
                        <td className="conf">{f?.value !== null && f?.confidence !== undefined ? `${Math.round(f.confidence * 100)}%` : ""}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </section>
          )}
          {doc.line_items.length > 0 && (
            <section>
              <h3>Line items</h3>
              <table className="items">
                <thead><tr><th>#</th><th>Description</th><th className="num">Qty</th><th className="num">Unit price</th><th className="num">Amount</th></tr></thead>
                <tbody>
                  {doc.line_items.map((li) => (
                    <tr key={li.position}>
                      <td>{li.position}</td><td>{li.description}</td><td className="num">{li.quantity ?? ""}</td>
                      <td className="num">{li.unit_price ?? ""}</td><td className="num">{money(li.amount)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          )}
          <section>
            <h3>What the agent did</h3>
            <AgentSteps steps={doc.steps} />
          </section>
        </div>
      </div>
    </article>
  );
}

function App() {
  const [status, setStatus] = useState<AppStatus | null>(null);
  const [docs, setDocs] = useState<DocSummary[]>([]);
  const [selected, setSelected] = useState<string | null>(null);

  const refresh = useCallback(() => api.list().then((d) => {
    setDocs(d);
    setSelected((s) => s ?? d[0]?.id ?? null);
  }).catch(() => undefined), []);

  useEffect(() => { api.status().then(setStatus).catch(() => setStatus(null)); refresh(); }, [refresh]);
  useEffect(() => {
    if (!docs.some((d) => isBusy(d.status))) return;
    const t = setTimeout(refresh, 2000);
    return () => clearTimeout(t);
  }, [docs, refresh]);

  return (
    <div className="app">
      <header className="top">
        <h1>DocFlow</h1>
        <span className="muted">invoices in, tables out</span>
        <span className="spacer" />
        <ModelPill status={status} />
        <a href="/api/export/invoices.csv">invoices.csv</a>
        <a href="/api/export/line_items.csv">line_items.csv</a>
      </header>
      {status?.demo && <p className="banner">Public demo: uploads are visible to every visitor and cleared on restart. Use sample or made-up invoices only.</p>}
      {status && !status.model_reachable && <p className="banner warn">Can't reach the model ({status.model_error}). Start it, or check DOCFLOW_MODEL_BASE_URL.</p>}
      <main>
        <div className="left">
          <Upload onDone={refresh} status={status} />
          <DocumentList docs={docs} selected={selected} onSelect={setSelected} />
        </div>
        <div className="right">
          {selected ? <Detail key={selected} id={selected} onChanged={refresh} /> : <p className="empty">Select a document.</p>}
        </div>
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
