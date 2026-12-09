import type { AppStatus, DocDetail, DocSummary, UploadResult } from "./types";

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new Error(message);
  }
  return res.status === 204 ? (undefined as T) : res.json();
}

export const api = {
  status: () => call<AppStatus>("/api/status"),
  list: () => call<DocSummary[]>("/api/documents"),
  get: (id: string) => call<DocDetail>(`/api/documents/${id}`),
  upload: (files: File[]) => {
    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    return call<UploadResult[]>("/api/documents", { method: "POST", body: form });
  },
  reprocess: (id: string) => call<DocSummary>(`/api/documents/${id}/reprocess`, { method: "POST" }),
  remove: (id: string) => call<void>(`/api/documents/${id}`, { method: "DELETE" }),
  samples: () => call<string[]>("/api/samples"),
  addSample: (name: string) => call<UploadResult>(`/api/samples/${encodeURIComponent(name)}`, { method: "POST" }),
  fileUrl: (id: string) => `/api/documents/${id}/file`,
  pageUrl: (id: string, page: number) => `/api/documents/${id}/page/${page}.png`,
};
