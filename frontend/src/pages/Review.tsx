import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { ApiError, api } from "../api";
import { Confidence, Empty, Modal, SkeletonRows, Stamp, StatusTag, usePolling, useToast } from "../components";
import { centsToString, humanize, money, ms, relTime, shortDate, sumCents, tier, toCents } from "../format";
import { segment, type Mark } from "../highlight";
import {
  AGENT_PROBLEMS, AMOUNT_FIELDS, DATE_FIELDS, FIELD_LABELS, FIELD_ORDER, REQUIRED, STAGE_LABELS, fieldReasonText, reasonText,
} from "../labels";
import { useSession } from "../main";
import type { AuditEvent, DocDetail } from "../types";

type Tab = "text" | "original" | "trace" | "history";
interface ItemRow { description: string; quantity: string; unit_price: string; amount: string }

const FRAUD_CODES = new Set(["iban_mismatch", "vat_id_mismatch", "iban_not_on_file", "duplicate_invoice"]);
const reduceMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const initForm = (doc: DocDetail) =>
  Object.fromEntries(FIELD_ORDER.map((n) => [n, doc.extraction?.data.fields[n]?.value ?? ""])) as Record<string, string>;
const initItems = (doc: DocDetail): ItemRow[] =>
  (doc.extraction?.data.line_items ?? []).map((li) => ({
    description: li.description, quantity: li.quantity ?? "", unit_price: li.unit_price ?? "", amount: li.amount ?? "",
  }));

function DocumentText({ text, marks, active, onPick }: { text: string; marks: Mark[]; active: string | null; onPick: (key: string) => void }) {
  const segments = useMemo(() => segment(text, marks), [text, marks]);
  const seen = new Set<string>();
  return (
    <pre>
      {segments.map((s) => {
        if (!s.marks.length) return <Fragment key={s.start}>{s.text}</Fragment>;
        const alert = s.marks.some((m) => m.tone === "alert");
        const mark = s.marks.find((m) => m.key === active) ?? s.marks.find((m) => m.tone !== "alert") ?? s.marks[0];
        const id = !seen.has(mark.key) ? `mark-${mark.key}` : undefined;
        seen.add(mark.key);
        const label = mark.key.startsWith("item-") ? `Line item ${Number(mark.key.slice(5)) + 1}` : FIELD_LABELS[mark.key];
        return (
          <span key={s.start} id={id} className={`mk ${alert ? "inj" : mark.tone}${s.marks.some((m) => m.key === active) ? " active" : ""}`}
            title={alert ? "Instruction aimed at an AI system" : label} onClick={() => !alert && onPick(mark.key)}>
            {s.text}
          </span>
        );
      })}
    </pre>
  );
}

function Original({ doc }: { doc: DocDetail }) {
  const [url, setUrl] = useState<string | null>(null);
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let created: string | null = null;
    api.fileBlob(doc.id).then(async (blob) => {
      if (doc.content_type === "application/pdf" || ["image/png", "image/jpeg"].includes(doc.content_type)) {
        created = URL.createObjectURL(blob);
        setUrl(created);
      } else {
        setText(doc.content_type === "image/tiff" ? "Browsers can't preview TIFF files. Use the Text tab, or download the original." : await blob.text());
      }
    }).catch((e) => setError(e.message));
    return () => { if (created) URL.revokeObjectURL(created); };
  }, [doc.id, doc.content_type]);
  if (error) return <p className="muted">{error}</p>;
  if (text !== null) return <pre>{text}</pre>;
  if (!url) return <div className="skeleton" />;
  return doc.content_type === "application/pdf" ? <iframe src={url} title={`Original file: ${doc.filename}`} /> : <img src={url} alt={`Scan of ${doc.filename}`} />;
}

type AgentStep = {
  step: "read" | "revise"; round?: number; outcome?: "kept" | "discarded" | "failed"; document_type?: string | null;
  changed?: string[]; problems?: { code: string; field: string | null }[]; error?: string;
};

function problemSummary(problems: AgentStep["problems"] = []): string {
  if (!problems.length) return "every check passed";
  const parts = problems.map((p) => {
    const what = AGENT_PROBLEMS[p.code] ?? humanize(p.code);
    return p.field ? `${FIELD_LABELS[p.field] ?? p.field}: ${what}` : what;
  });
  const unique = [...new Set(parts)];
  return `${problems.length} problem${problems.length === 1 ? "" : "s"}: ${unique.join("; ")}`;
}

function AgentSteps({ doc }: { doc: DocDetail }) {
  const steps = (doc.flags.agent ?? []) as AgentStep[];
  if (!steps.length) {
    return <p className="muted small">{doc.provider === "heuristic"
      ? "Read by the rule-based offline extractor, not the AI agent."
      : "No agent steps recorded for this document."}</p>;
  }
  return (
    <ol className="agent-steps">
      {steps.map((s, i) => (
        <li key={i} className={s.outcome ?? s.step}>
          <strong>{s.step === "read"
            ? `Read the document${s.document_type ? `: ${s.document_type.replace("_", " ")}` : ""}`
            : `Revision ${s.round}: ${s.outcome === "kept" ? "kept" : s.outcome === "failed" ? "failed" : "discarded, earlier reading kept"}`}</strong>
          <span>
            {s.step === "revise" && s.changed?.length ? `Changed ${s.changed.map((f) => FIELD_LABELS[f] ?? f).join(", ")}. ` : ""}
            {s.outcome === "failed" ? s.error : `Checks: ${problemSummary(s.problems)}.`}
          </span>
        </li>
      ))}
    </ol>
  );
}

function Trace({ doc }: { doc: DocDetail }) {
  const stages = Object.entries(doc.stage_timings);
  const total = stages.reduce((s, [, v]) => s + v, 0) || 1;
  let offset = 0;
  const attempts = (doc.flags.provider_attempts ?? []) as { provider: string; outcome: string; latency_ms?: number; doc_confidence?: number; error?: string }[];
  const completeness = Object.entries((doc.flags.completeness ?? {}) as Record<string, string[]>).filter(([, v]) => v.length);
  const ungrounded = Object.entries((doc.flags.grounding ?? {}) as Record<string, boolean>).filter(([, ok]) => !ok).map(([k]) => FIELD_LABELS[k] ?? k);
  const pii = Object.entries((doc.flags.pii_tokenized ?? {}) as Record<string, number>);
  return (
    <div className="stack">
      <section>
        <h3>Pipeline stages, {ms(doc.latency_ms)} in total</h3>
        <div className="waterfall">
          {stages.map(([name, value]) => {
            const left = (offset / total) * 100;
            offset += value;
            return (
              <div className="step" key={name}>
                <span>{STAGE_LABELS[name] ?? humanize(name)}</span>
                <span className="track"><i style={{ left: `${left}%`, width: `${(value / total) * 100}%` }} /></span>
                <span className="num small">{ms(value)}</span>
              </div>
            );
          })}
        </div>
      </section>
      <section>
        <h3>AI agent</h3>
        <AgentSteps doc={doc} />
      </section>
      <section>
        <h3>Extraction</h3>
        <dl className="kv">
          <dt>Text read with</dt><dd>{doc.text_method === "ocr" ? "OCR (scanned page)" : doc.text_method ?? "—"}, {doc.page_count ?? "?"} page{doc.page_count === 1 ? "" : "s"}</dd>
          <dt>Classified as</dt><dd>{doc.doc_type ?? "—"}{doc.flags.classification?.by && doc.flags.classification.by !== "heuristic"
            ? `, by the AI agent${doc.flags.classification.rules ? ` (keyword check: ${doc.flags.classification.rules.document_type})` : ""}`
            : doc.flags.classification_confidence !== undefined ? ` (keyword rules, ${Math.round(doc.flags.classification_confidence * 100)}% sure)` : ""}</dd>
          <dt>Provider</dt><dd>{doc.provider ?? "—"}</dd>
          {doc.flags.filled_from_offline?.length ? (
            <><dt>Filled in</dt><dd>{(doc.flags.filled_from_offline as string[]).map((f) => FIELD_LABELS[f] ?? f).join(", ")}, by the offline extractor</dd></>
          ) : null}
          {doc.flags.page_images_sent ? <><dt>Page images</dt><dd>{doc.flags.page_images_sent} sent to the vision model</dd></> : null}
          <dt>Tokens</dt><dd>{doc.tokens_in.toLocaleString()} in, {doc.tokens_out.toLocaleString()} out</dd>
          <dt>Cost</dt><dd>{money(doc.cost_usd, "USD")}</dd>
        </dl>
        {attempts.length ? (
          <table className="items" style={{ marginTop: 10 }}>
            <thead><tr><th>Provider</th><th>Outcome</th><th className="num">Latency</th><th className="num">Confidence</th></tr></thead>
            <tbody>{attempts.map((a, i) => (
              <tr key={i} title={a.error}><td>{a.provider}</td><td>{humanize(a.outcome)}</td><td className="num">{ms(a.latency_ms)}</td>
                <td className="num">{a.doc_confidence !== undefined ? `${Math.round(a.doc_confidence * 100)}%` : "—"}</td></tr>
            ))}</tbody>
          </table>
        ) : null}
      </section>
      <section>
        <h3>Guardrails</h3>
        <dl className="kv">
          <dt>Sensitive values</dt><dd>{pii.length ? `${pii.map(([k, n]) => `${n} ${k}`).join(", ")} replaced with tokens before any model call` : "None found"}</dd>
          <dt>Injection score</dt><dd>{doc.flags.injection?.score ?? 0} (review at 3 or more)</dd>
          <dt>Not found on page</dt><dd>{ungrounded.length ? ungrounded.join(", ") : "Every value was found in the text"}</dd>
          <dt>Uncaptured data</dt><dd>{completeness.length ? completeness.map(([k, v]) => `${humanize(k)}: ${v.join("; ")}`).join(" | ") : "Nothing left over"}</dd>
          {doc.flags.pdf_active_content ? <><dt>PDF scripts</dt><dd>Present (never executed)</dd></> : null}
        </dl>
      </section>
    </div>
  );
}

function describe(e: AuditEvent): string {
  const d = e.details as Record<string, any>;
  switch (e.action) {
    case "uploaded": return `Uploaded ${d.filename}`;
    case "processed": return d.route === "auto_approve" ? "Read and auto-approved" : `Read and sent to review for ${d.reasons?.length ?? 0} reason${d.reasons?.length === 1 ? "" : "s"}`;
    case "auto_approved": return "Approved automatically";
    case "approved": return d.override_reason ? `Approved with an override: “${d.override_reason}”` : "Approved";
    case "rejected": return `Rejected: “${d.reason}”`;
    case "fields_corrected": return `Corrected ${Object.keys(d.changes ?? {}).map((k) => FIELD_LABELS[k]?.toLowerCase() ?? k.replace("_", " ")).join(", ") || "nothing"}`;
    case "exported": return `Exported to ${d.connector} as ${d.external_id}`;
    case "process_failed": case "export_failed": return `${e.action.startsWith("export") ? "Export" : "Processing"} failed, ${d.outcome === "dead" ? "moved to the dead-letter queue" : "will retry"}: ${d.error}`;
    case "reprocess_requested": return "Sent for reprocessing";
    case "job_retried": return "Retried from the dead-letter queue";
    default: return humanize(e.action);
  }
}

function History({ doc }: { doc: DocDetail }) {
  return (
    <ol className="timeline">
      {doc.audit.map((e) => (
        <li key={e.id}>
          <div>{describe(e)}</div>
          <div className="when">{e.actor === "system" ? "DocFlow" : e.actor}, {relTime(e.created_at)}</div>
          {e.action === "fields_corrected" ? (
            <ul className="small muted" style={{ margin: "4px 0 0", paddingLeft: 16 }}>
              {Object.entries((e.details.changes ?? {}) as Record<string, [string | null, string | null]>).map(([k, [from, to]]) => (
                <li key={k}>{FIELD_LABELS[k] ?? k}: {from ?? "empty"} to {to ?? "empty"}</li>
              ))}
            </ul>
          ) : null}
        </li>
      ))}
    </ol>
  );
}

export function ReviewPage() {
  const { id = "" } = useParams();
  const { me, config } = useSession();
  const toast = useToast();
  const navigate = useNavigate();
  const [doc, setDoc] = useState<DocDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [form, setForm] = useState<Record<string, string>>({});
  const [items, setItems] = useState<ItemRow[]>([]);
  const [active, setActive] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("text");
  const [busy, setBusy] = useState(false);
  const [dialog, setDialog] = useState<null | "override" | "reject">(null);
  const [note, setNote] = useState("");
  const [stampAnimation, setStampAnimation] = useState(false);
  const inputs = useRef<Record<string, HTMLInputElement | null>>({});

  const apply = useCallback((d: DocDetail) => { setDoc(d); setForm(initForm(d)); setItems(initItems(d)); }, []);
  const load = useCallback(() => api.document(id).then(apply).catch((e) => setError(e.message)), [id, apply]);
  useEffect(() => { setDoc(null); setError(null); setStampAnimation(false); setTab("text"); load(); }, [load]);
  usePolling(load, doc?.status === "received" || doc?.status === "processing" || doc?.status === "approved", 1500);

  const fields = doc?.extraction?.data.fields ?? {};
  const changed = FIELD_ORDER.filter((n) => (form[n] ?? "") !== (fields[n]?.value ?? ""));
  const itemsChanged = doc ? JSON.stringify(items) !== JSON.stringify(initItems(doc)) : false;
  const dirty = changed.length > 0 || itemsChanged;
  const editable = doc?.status === "needs_review" && me.permissions.includes("review");
  const errorIssues = doc?.issues.filter((i) => i.severity === "error") ?? [];
  const flaggedFields = new Set(errorIssues.flatMap((i) => i.fields));

  const marks = useMemo<Mark[]>(() => {
    if (!doc) return [];
    const out: Mark[] = [];
    Object.entries(doc.extraction?.data.fields ?? {}).forEach(([name, fv]) => {
      if (fv.evidence && fv.value !== null) out.push({ key: name, ...fv.evidence, tone: tier(fv.confidence) });
    });
    (doc.extraction?.data.line_items ?? []).forEach((li, i) => li.evidence && out.push({ key: `item-${i}`, ...li.evidence, tone: tier(li.confidence) }));
    ((doc.flags.injection?.matches ?? []) as { start: number; end: number }[]).forEach((m) =>
      out.push({ key: `inj-${m.start}`, start: m.start, end: m.end, tone: "alert" }));
    return out;
  }, [doc]);

  function handle(err: unknown) {
    if (err instanceof ApiError && err.code === "version_conflict") {
      toast("Someone else changed this document, so the latest version was loaded.", "error");
      load();
    } else {
      toast(err instanceof Error ? err.message : "Something went wrong", "error");
    }
  }

  const scrollTo = (key: string) => requestAnimationFrame(() =>
    document.getElementById(`mark-${key}`)?.scrollIntoView({ block: "center", behavior: reduceMotion() ? "auto" : "smooth" }));
  const locate = (key: string) => { setActive(key); setTab("text"); scrollTo(key); };
  const pick = (key: string) => { setActive(key); inputs.current[key]?.focus(); };

  async function save(): Promise<DocDetail | null> {
    if (!doc) return null;
    setBusy(true);
    try {
      const updated = await api.saveFields(doc.id, {
        base_version: doc.current_version,
        fields: Object.fromEntries(changed.map((n) => [n, form[n] === "" ? null : form[n]])),
        line_items: itemsChanged ? items.map((i) => ({ ...i, quantity: i.quantity || null, unit_price: i.unit_price || null })) : null,
      });
      apply(updated);
      toast("Saved changes. The checks ran again.");
      return updated;
    } catch (err) {
      handle(err);
      return null;
    } finally {
      setBusy(false);
    }
  }

  async function approve(override?: string) {
    if (!doc) return;
    let current: DocDetail | null = doc;
    if (dirty) current = await save();
    if (!current) return;
    if (current.issues.some((i) => i.severity === "error") && override === undefined) {
      setNote("");
      setDialog("override");
      return;
    }
    setBusy(true);
    try {
      apply(await api.approve(current.id, override));
      setDialog(null);
      setStampAnimation(true);
      toast("Approved and sent for export.");
    } catch (err) {
      handle(err);
    } finally {
      setBusy(false);
    }
  }

  async function reject() {
    if (!doc) return;
    setBusy(true);
    try {
      apply(await api.reject(doc.id, note));
      setDialog(null);
      setStampAnimation(true);
      toast("Rejected.");
    } catch (err) {
      handle(err);
    } finally {
      setBusy(false);
    }
  }

  async function next() {
    const { items: queue } = await api.documents({ status: "needs_review", sort: "priority", limit: 2 });
    const target = queue.find((d) => d.id !== id);
    if (target) navigate(`/documents/${target.id}`);
    else toast("The review queue is empty.");
  }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey) || !editable || busy || dialog) return;
      if (e.key === "Enter") { e.preventDefault(); approve(); }
      if (e.key.toLowerCase() === "s") { e.preventDefault(); if (dirty) save(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  if (error) return <Empty title="This document couldn't be opened">{error} <Link to="/review">Back to the review queue</Link></Empty>;
  if (!doc) return <SkeletonRows rows={10} />;

  const reading = doc.status === "received" || doc.status === "processing";
  const lineSum = sumCents(items.map((i) => i.amount));
  const sub = toCents(form.subtotal), tax = toCents(form.tax_amount), total = toCents(form.total);
  const lineTarget = sub ?? (total !== null ? total - (tax ?? 0) : null);
  const otherReasons = doc.route_reasons.filter((r) => !r.startsWith("validation:"));
  const fraud = errorIssues.filter((i) => FRAUD_CODES.has(i.code));
  const injection = doc.route_reasons.includes("prompt_injection_suspected");
  const stampKind = doc.status === "approved" || doc.status === "exported" ? doc.status : doc.status === "rejected" ? "rejected" : null;

  return (
    <>
      <div className="crumbs"><Link to="/review">Back to review queue</Link></div>
      <header className="page-head">
        <div>
          <h1>{doc.vendor_name ?? doc.filename}</h1>
          <p>
            {doc.invoice_number ? `Invoice ${doc.invoice_number}, ` : ""}{money(doc.total, doc.currency)}
            {doc.invoice_date ? `, dated ${shortDate(doc.invoice_date)}` : ""}. Received {relTime(doc.created_at)} as {doc.filename}.
          </p>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <StatusTag status={doc.status} />
          {!editable && !reading && me.permissions.includes("review") ? <button className="btn" onClick={next}>Next in queue</button> : null}
          {me.role === "admin" && ["needs_review", "failed"].includes(doc.status) ? (
            <button className="btn quiet" onClick={() => api.reprocess(doc.id).then(apply).then(() => toast("Sent for reprocessing.")).catch(handle)}>Reprocess</button>
          ) : null}
        </div>
      </header>

      <div className="workspace">
        <div>
          <div className="tabs" role="tablist">
            {(["text", "original", "trace", "history"] as Tab[]).map((t) => (
              <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)}>
                {{ text: "Text", original: "Original file", trace: "Pipeline trace", history: "History" }[t]}
              </button>
            ))}
          </div>
          <div className={`sheet${stampAnimation ? " thud" : ""}`}>
            {stampKind && tab === "text" ? <Stamp kind={stampKind} animate={stampAnimation}
              by={doc.reviewed_by ?? (doc.route === "auto_approve" ? "Straight through" : null)} /> : null}
            {tab === "text" ? (reading ? <p className="muted">Reading the document…</p>
              : doc.text ? <DocumentText text={doc.text} marks={marks} active={active} onPick={pick} />
              : <p className="muted">No text could be read from this file.</p>) : null}
            {tab === "original" ? <Original doc={doc} /> : null}
            {tab === "trace" ? <Trace doc={doc} /> : null}
            {tab === "history" ? <History doc={doc} /> : null}
          </div>
        </div>

        <aside className="voucher" aria-label="Extracted invoice data">
          {doc.error ? <section><div className="alert"><strong>Processing error</strong><span>{doc.error}</span></div></section> : null}
          {(injection || fraud.length || doc.route_reasons.includes("degraded_extraction")) ? (
            <section>
              {injection ? (
                <div className="alert"><strong>This document tries to instruct AI systems</strong>
                  <span>Phrases like the ones underlined on the page are a known attack. Check every value against the original file.</span></div>
              ) : null}
              {fraud.map((i) => <div className="alert" key={i.code}><strong>{config?.rules[i.code]?.description ?? humanize(i.code)}</strong><span>{i.message}</span></div>)}
              {doc.route_reasons.includes("degraded_extraction") ? (
                <div className="alert warn"><strong>Read by the fallback extractor</strong><span>The AI providers were unavailable, so a simpler reader was used.</span></div>
              ) : null}
            </section>
          ) : null}

          {(doc.issues.length || otherReasons.length) && doc.status === "needs_review" ? (
            <section>
              <h3>Why this needs a person</h3>
              {doc.issues.length ? (
                <ul className="issues">
                  {[...doc.issues].sort((a, b) => (a.severity === b.severity ? 0 : a.severity === "error" ? -1 : 1)).map((i, n) => (
                    <li key={n}><span className={`sev ${i.severity}`} aria-label={i.severity} /><span>{i.message}</span></li>
                  ))}
                </ul>
              ) : null}
              {otherReasons.length ? <ul className="reasons" style={{ marginTop: doc.issues.length ? 8 : 0 }}>{otherReasons.map((r) => <li key={r}>{reasonText(r, config?.rules)}</li>)}</ul> : null}
              {doc.would_route === "auto_approve" && doc.route === "review" ? <p className="small muted" style={{ marginBottom: 0 }}>Shadow mode: this would have been approved automatically.</p> : null}
            </section>
          ) : null}

          <section>
            <h3>Invoice fields <span className="small muted">version {doc.current_version}{doc.extraction?.source === "human" ? ", edited" : ""}</span></h3>
            {FIELD_ORDER.map((name) => {
              const fv = fields[name];
              const edited = (form[name] ?? "") !== (fv?.value ?? "") || fv?.source === "human";
              return (
                <div key={name} className={`field-row${active === name ? " active" : ""}${flaggedFields.has(name) ? " flagged" : ""}`}>
                  <label htmlFor={`f-${name}`}>
                    {edited ? <span className="edited" title="Edited by a reviewer" /> : null}
                    {FIELD_LABELS[name]}{REQUIRED.has(name) ? <span className="req" title="Required">*</span> : null}
                  </label>
                  <input id={`f-${name}`} ref={(el) => { inputs.current[name] = el; }} value={form[name] ?? ""} disabled={!editable}
                    type={DATE_FIELDS.has(name) ? "date" : "text"} inputMode={AMOUNT_FIELDS.has(name) ? "decimal" : undefined}
                    className={AMOUNT_FIELDS.has(name) ? "num" : undefined} spellCheck={false}
                    onFocus={() => { setActive(name); if (fv?.evidence) scrollTo(name); }}
                    onChange={(e) => setForm({ ...form, [name]: name === "currency" ? e.target.value.toUpperCase() : e.target.value })} />
                  {edited ? <span className="tag">Edited</span> : <Confidence value={fv?.value ? fv.confidence : null} />}
                  {fv && (fv.reasons.length || fv.evidence) && !edited ? (
                    <div className="field-meta">
                      {fv.reasons.length ? (
                        <details>
                          <summary>{fieldReasonText(fv.reasons[0])}{fv.reasons.length > 1 ? `, and ${fv.reasons.length - 1} more` : ""}</summary>
                          <ul>{fv.reasons.slice(1).map((r) => <li key={r}>{fieldReasonText(r)}</li>)}</ul>
                        </details>
                      ) : null}
                      {fv.evidence ? <> <button className="linkish small" onClick={() => locate(name)}>Show on page</button></> : null}
                    </div>
                  ) : null}
                </div>
              );
            })}
          </section>

          <section>
            <h3>Line items <span className="small muted">{items.length}</span></h3>
            {items.length ? (
              <table className="items">
                <thead><tr><th>Description</th><th className="num">Qty</th><th className="num">Unit</th><th className="num">Amount</th><th /></tr></thead>
                <tbody>
                  {items.map((row, i) => (
                    <tr key={i} style={active === `item-${i}` ? { background: "var(--mark-active)" } : undefined}>
                      {(["description", "quantity", "unit_price", "amount"] as const).map((k) => (
                        <td key={k} className={k === "description" ? undefined : "num"}>
                          <input aria-label={`Line ${i + 1} ${k.replace("_", " ")}`} value={row[k]} disabled={!editable}
                            inputMode={k === "description" ? undefined : "decimal"} onFocus={() => setActive(`item-${i}`)}
                            onChange={(e) => setItems(items.map((r, j) => (j === i ? { ...r, [k]: e.target.value } : r)))} />
                        </td>
                      ))}
                      <td>{editable ? <button className="btn quiet small" aria-label={`Remove line ${i + 1}`} onClick={() => setItems(items.filter((_, j) => j !== i))}>Remove</button> : null}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : <p className="small muted" style={{ margin: 0 }}>No line items were read.</p>}
            {editable ? <button className="linkish small" style={{ marginTop: 6 }} onClick={() => setItems([...items, { description: "", quantity: "", unit_price: "", amount: "" }])}>Add a line</button> : null}
            <div className="checks" aria-live="polite">
              {lineSum !== null && lineTarget !== null && items.length ? (
                Math.abs(lineSum - lineTarget) <= 2 * items.length
                  ? <span className="ok">Line items add up to the {sub !== null ? "subtotal" : "total"}</span>
                  : <span className="bad">Line items add up to {centsToString(lineSum)}, which is {centsToString(lineSum - lineTarget)} off</span>
              ) : null}
              {sub !== null && total !== null ? (
                Math.abs(sub + (tax ?? 0) - total) <= 2
                  ? <span className="ok">Subtotal plus tax equals the total</span>
                  : <span className="bad">Subtotal plus tax is {centsToString(sub + (tax ?? 0))}, but the total is {centsToString(total)}</span>
              ) : null}
            </div>
          </section>

          {editable ? (
            <div className="actions">
              <span className="small muted grow"><kbd>Ctrl</kbd> + <kbd>Enter</kbd> approves</span>
              <button className="btn danger" onClick={() => { setNote(""); setDialog("reject"); }} disabled={busy}>Reject</button>
              <button className="btn" onClick={save} disabled={busy || !dirty}>Save changes</button>
              <button className="btn approve" onClick={() => approve()} disabled={busy}>Approve</button>
            </div>
          ) : null}
        </aside>
      </div>

      <Modal open={dialog === "override"} title="Approve despite open issues?" onClose={() => setDialog(null)}>
        <p>These checks still fail: {errorIssues.map((i) => config?.rules[i.code]?.description ?? humanize(i.code)).join("; ")}. Explain why approving is correct. The reason is saved in the audit log.</p>
        <label className="visually-hidden" htmlFor="override">Override reason</label>
        <textarea id="override" value={note} onChange={(e) => setNote(e.target.value)} placeholder="For example: confirmed the new bank details by phone with the vendor's finance contact" autoFocus />
        <div className="row-end">
          <button className="btn" onClick={() => setDialog(null)}>Keep reviewing</button>
          <button className="btn approve" disabled={!note.trim() || busy} onClick={() => approve(note.trim())}>Approve with override</button>
        </div>
      </Modal>
      <Modal open={dialog === "reject"} title="Reject this document?" onClose={() => setDialog(null)}>
        <p>It won't be paid or exported. The reason is saved in the audit log.</p>
        <label className="visually-hidden" htmlFor="reject">Rejection reason</label>
        <textarea id="reject" value={note} onChange={(e) => setNote(e.target.value)} placeholder="For example: duplicate of an invoice already paid" autoFocus />
        <div className="row-end">
          <button className="btn" onClick={() => setDialog(null)}>Keep reviewing</button>
          <button className="btn danger" disabled={!note.trim() || busy} onClick={reject}>Reject</button>
        </div>
      </Modal>
    </>
  );
}
