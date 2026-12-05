export type Status = "received" | "processing" | "needs_review" | "approved" | "exported" | "rejected" | "failed";

export interface Span { start: number; end: number }

export interface DocSummary {
  id: string;
  filename: string;
  status: Status;
  doc_type: string | null;
  vendor_name: string | null;
  invoice_number: string | null;
  invoice_date: string | null;
  currency: string | null;
  total: string | null;
  confidence: number | null;
  route: string | null;
  would_route: string | null;
  route_reasons: string[];
  priority: number;
  error_count: number;
  warning_count: number;
  provider: string | null;
  cost_usd: number;
  latency_ms: number | null;
  created_at: string;
  processed_at: string | null;
  error: string | null;
}

export interface FieldValue {
  value: string | null;
  raw: string | null;
  confidence: number;
  evidence: Span | null;
  quote: string | null;
  reasons: string[];
  source: string | null;
}

export interface LineItem {
  description: string;
  quantity: string | null;
  unit_price: string | null;
  amount: string | null;
  confidence: number;
  evidence: Span | null;
}

export interface Attempt { provider: string; outcome: string; latency_ms?: number; doc_confidence?: number; error?: string; escalated?: boolean }

export interface ExtractionData {
  fields: Record<string, FieldValue>;
  line_items: LineItem[];
  provider: string;
  model: string | null;
  attempts: Attempt[];
  warnings: string[];
  suspicious_instructions: boolean;
  degraded: boolean;
}

export interface Extraction { version: number; source: "model" | "human"; created_by: string; created_at: string; data: ExtractionData }
export interface Issue { code: string; message: string; fields: string[]; severity: "error" | "warning"; category: string }
export interface AuditEvent { id: number; actor: string; action: string; details: Record<string, unknown>; created_at: string }
export interface Job {
  id: string; kind: string; document_id: string | null; status: string; attempts: number; max_attempts: number;
  last_error: string | null; run_after: string; created_at: string; finished_at: string | null;
}

export interface DocDetail extends DocSummary {
  content_type: string;
  size_bytes: number;
  page_count: number | null;
  text: string | null;
  text_method: string | null;
  issues: Issue[];
  flags: Record<string, any>;
  stage_timings: Record<string, number>;
  tokens_in: number;
  tokens_out: number;
  current_version: number;
  reviewed_by: string | null;
  reviewed_at: string | null;
  exported_at: string | null;
  external_id: string | null;
  extraction: Extraction | null;
  model_extraction: Extraction | null;
  audit: AuditEvent[];
  jobs: Job[];
}

export interface DemoInfo { enabled: boolean; key?: string; max_upload_mb?: number; max_documents?: number | null }
export interface Me { name: string; role: "admin" | "reviewer" | "ingest"; permissions: string[] }
export interface UploadResult { filename: string; accepted: boolean; document_id: string | null; duplicate: boolean; error_code: string | null; message: string | null }
export interface RuleMeta { severity: string; category: string; description: string }
export interface AppConfig {
  version: string; env: string; extractors: { name: string; remote: boolean; fallback_only: boolean; circuit: string }[];
  escalate_below_confidence: number; cross_check_with_heuristic: boolean; auto_approve_min_confidence: number;
  optional_field_min_confidence: number; approval_amount_limit: string; shadow_mode: boolean; allowed_currencies: string[];
  export_connector: string; max_upload_mb: number; max_pages: number; rules: Record<string, RuleMeta>;
}

export interface Dashboard {
  window_days: number;
  totals: Record<string, number>;
  stp_rate: number | null;
  would_stp_rate: number | null;
  avg_confidence: number | null;
  cost: { total_usd: number; per_document_usd: number | null; tokens_in: number; tokens_out: number };
  latency_ms: { p50: number | null; p95: number | null };
  throughput: { date: string; auto_approved: number; human_approved: number; in_review: number; rejected: number; failed: number; processing: number }[];
  confidence_histogram: { bucket: string; count: number }[];
  review_reasons: { reason: string; count: number }[];
  providers: { provider: string; count: number }[];
  review_queue: { size: number; oldest_age_hours: number | null };
  online_accuracy: { reviewed_documents: number; field_accuracy: number | null; corrections_by_field: { field: string; corrected: number; compared: number }[] };
  queue: Record<string, number>;
}

export type EvalReport = Record<string, any>;
