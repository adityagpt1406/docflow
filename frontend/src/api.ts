import type { AppConfig, Dashboard, DemoInfo, DocDetail, DocSummary, EvalReport, Job, Me, UploadResult } from "./types";

const KEY = "docflow.apiKey";
// Browsers can block storage in private windows and in embedded frames (Hugging Face shows the app in one),
// so the key is also kept in memory for the life of the tab.
let memoryKey: string | null = null;

export const auth = {
  get: (): string | null => {
    try { return localStorage.getItem(KEY) ?? memoryKey; } catch { return memoryKey; }
  },
  set: (key: string) => {
    memoryKey = key;
    try { localStorage.setItem(KEY, key); } catch { /* storage blocked: memory only */ }
  },
  clear: () => {
    memoryKey = null;
    try { localStorage.removeItem(KEY); } catch { /* ignore */ }
  },
};

export class ApiError extends Error {
  constructor(public status: number, message: string, public code?: string, public details?: unknown) {
    super(message);
  }
}

function messageFrom(body: any): string | undefined {
  if (!body) return undefined;
  if (typeof body.detail === "string") return body.detail;
  if (Array.isArray(body.detail)) return body.detail.map((d: any) => d.msg).join("; ");
  return undefined;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const key = auth.get();
  if (key) headers.set("X-API-Key", key);
  if (init.body && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");
  const response = await fetch(path, { ...init, headers });
  if (response.status === 401) {
    auth.clear();
    window.dispatchEvent(new Event("docflow:unauthorized"));
  }
  if (!response.ok) {
    let body: any;
    try { body = await response.json(); } catch { body = undefined; }
    throw new ApiError(response.status, messageFrom(body) ?? response.statusText, body?.code, body?.details);
  }
  return (await response.json()) as T;
}

const json = (body: unknown): RequestInit => ({ method: "POST", body: JSON.stringify(body) });

export const api = {
  demo: (): Promise<DemoInfo> =>
    fetch("/api/demo").then((r) => (r.ok ? r.json() : { enabled: false })).catch(() => ({ enabled: false })),
  me: () => request<Me>("/api/me"),
  config: () => request<AppConfig>("/api/config"),
  documents: (params: Record<string, string | number | undefined>) => {
    const query = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => v !== undefined && v !== "" && query.set(k, String(v)));
    return request<{ items: DocSummary[]; total: number }>(`/api/documents?${query}`);
  },
  document: (id: string) => request<DocDetail>(`/api/documents/${id}`),
  upload: (files: File[]) => {
    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    return request<{ results: UploadResult[] }>("/api/documents", { method: "POST", body: form });
  },
  saveFields: (id: string, body: { base_version: number; fields: Record<string, string | null>; line_items: unknown[] | null }) =>
    request<DocDetail>(`/api/documents/${id}/fields`, { method: "PUT", body: JSON.stringify(body) }),
  approve: (id: string, override_reason?: string) => request<DocDetail>(`/api/documents/${id}/approve`, json({ override_reason })),
  reject: (id: string, reason: string) => request<DocDetail>(`/api/documents/${id}/reject`, json({ reason })),
  reprocess: (id: string) => request<DocDetail>(`/api/documents/${id}/reprocess`, { method: "POST" }),
  fileBlob: async (id: string): Promise<Blob> => {
    const response = await fetch(`/api/documents/${id}/file`, { headers: { "X-API-Key": auth.get() ?? "" } });
    if (!response.ok) throw new ApiError(response.status, "Could not load the original file");
    return response.blob();
  },
  dashboard: (days = 14) => request<Dashboard>(`/api/dashboard?days=${days}`),
  evals: () => request<EvalReport>("/api/evals/latest"),
  jobs: (status?: string) => request<{ items: Job[]; stats: Record<string, number> }>(`/api/jobs${status ? `?status=${status}` : ""}`),
  retryJob: (id: string) => request<Job>(`/api/jobs/${id}/retry`, { method: "POST" }),
};
