import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { STATUS_LABELS } from "./labels";
import { tier } from "./format";
import type { Status } from "./types";

export function Logo({ size = 26 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <rect x="4" y="3" width="24" height="26" rx="2" fill="var(--accent)" />
      <path d="M9 11h14M9 16h14M9 21h9" stroke="var(--sheet)" strokeWidth="2.4" strokeLinecap="round" />
    </svg>
  );
}

export function StatusTag({ status }: { status: Status }) {
  return <span className={`tag ${status}`}>{STATUS_LABELS[status] ?? status}</span>;
}

export function Confidence({ value }: { value: number | null | undefined }) {
  if (value === null || value === undefined) return <span className="muted small">—</span>;
  const pct = Math.round(value * 100);
  return (
    <span className={`conf ${tier(value)}`} title={`Confidence ${pct}%`}>
      <span className="bar"><i style={{ width: `${pct}%` }} /></span>
      {pct}%
    </span>
  );
}

export function Tick({ pass }: { pass: boolean }) {
  // Auditor's tick marks: a check for agreed, a cross for exceptions.
  return (
    <svg className={`tick ${pass ? "pass" : "fail"}`} viewBox="0 0 24 24" role="img" aria-label={pass ? "Passed" : "Failed"}>
      {pass ? (
        <path d="M4 13.5l5 5L20.5 5" fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
      ) : (
        <path d="M6 6l12 12M18 6L6 18" fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" />
      )}
    </svg>
  );
}

export function StatementRow({ label, value, note, total }: { label: ReactNode; value: ReactNode; note?: ReactNode; total?: boolean }) {
  return (
    <div>
      <div className={`row${total ? " total" : ""}`}>
        <span className="label">{label}</span>
        <span className="leader" aria-hidden="true" />
        <span className="value">{value}</span>
      </div>
      {note ? <span className="note">{note}</span> : null}
    </div>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      <strong>{title}</strong>
      {children}
    </div>
  );
}

export function SkeletonRows({ rows = 6 }: { rows?: number }) {
  return (
    <div className="panel" aria-busy="true" aria-label="Loading">
      {Array.from({ length: rows }, (_, i) => <div key={i} className="skeleton" style={{ margin: "12px 0", width: `${90 - (i % 3) * 18}%` }} />)}
    </div>
  );
}

export function Stamp({ kind, by, animate }: { kind: "approved" | "exported" | "rejected"; by?: string | null; animate?: boolean }) {
  const word = kind === "rejected" ? "Rejected" : "Approved";
  return (
    <div className={`stamp ${kind}${animate ? " animate" : ""}`} role="status">
      {word}
      {by ? <small>{by}</small> : null}
    </div>
  );
}

export function Modal({ open, title, children, onClose }: { open: boolean; title: string; children: ReactNode; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    if (!open && dialog.open) dialog.close();
  }, [open]);
  return (
    <dialog ref={ref} onClose={onClose} aria-labelledby="dialog-title">
      <h2 id="dialog-title">{title}</h2>
      {children}
    </dialog>
  );
}

// ---------- toasts ----------
type Toast = { id: number; text: string; kind: "info" | "error" };
const ToastContext = createContext<(text: string, kind?: "info" | "error") => void>(() => undefined);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const push = useCallback((text: string, kind: "info" | "error" = "info") => {
    const id = Date.now() + Math.random();
    setToasts((all) => [...all, { id, text, kind }]);
    window.setTimeout(() => setToasts((all) => all.filter((t) => t.id !== id)), kind === "error" ? 7000 : 3500);
  }, []);
  return (
    <ToastContext.Provider value={push}>
      {children}
      <div className="toasts" role="status" aria-live="polite">
        {toasts.map((t) => <div key={t.id} className={`toast ${t.kind}`}>{t.text}</div>)}
      </div>
    </ToastContext.Provider>
  );
}

export const useToast = () => useContext(ToastContext);

export function usePolling(callback: () => void, active: boolean, ms = 2500) {
  const saved = useRef(callback);
  saved.current = callback;
  useEffect(() => {
    if (!active) return;
    const id = window.setInterval(() => saved.current(), ms);
    return () => window.clearInterval(id);
  }, [active, ms]);
}
