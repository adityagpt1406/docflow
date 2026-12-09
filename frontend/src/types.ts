export type Status = "queued" | "processing" | "extracted" | "needs_attention" | "not_invoice" | "failed";

export interface DocSummary {
  id: string;
  filename: string;
  status: Status;
  document_type: string | null;
  created_at: string;
  seconds: number | null;
  error: string | null;
  problems: number;
  vendor_name: string | null;
  invoice_number: string | null;
  invoice_date: string | null;
  currency: string | null;
  total: string | null;
}

export interface FieldInfo {
  value: string | null;
  printed?: string | null;
  confidence?: number;
  evidence?: { start: number; end: number } | null;
}

export interface Problem { code: string; field: string | null; message: string }

export interface Step {
  step: "read" | "revise";
  round?: number;
  outcome?: "kept" | "discarded" | "failed";
  document_type?: string | null;
  changes?: { field: string; before: string | null; after: string | null }[];
  problems?: Problem[];
  error?: string;
}

export interface LineItem {
  position: number;
  description: string;
  quantity: string | null;
  unit_price: string | null;
  amount: string | null;
}

export interface DocDetail extends DocSummary {
  content_type: string;
  size: number;
  pages: number | null;
  text_method: string | null;
  text: string | null;
  model: string | null;
  model_calls: number;
  tokens_in: number;
  tokens_out: number;
  steps: Step[];
  problem_list: Problem[];
  warnings: string[];
  fields: Record<string, FieldInfo> | null;
  line_items: LineItem[];
}

export interface AppStatus {
  version: string;
  model: string;
  model_reachable: boolean;
  model_error: string | null;
  max_revisions: number;
  page_images: boolean;
  demo: boolean;
  max_documents: number;
  max_upload_mb: number;
}

export interface UploadResult extends Partial<DocSummary> {
  filename: string;
  error?: string | null;
  error_code?: string;
}
