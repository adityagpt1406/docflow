import type { Status } from "./types";

export const FIELD_LABELS: Record<string, string> = {
  vendor_name: "Vendor", vendor_vat_id: "Vendor tax ID", vendor_bank_account: "Bank account",
  invoice_number: "Invoice number", invoice_date: "Invoice date", due_date: "Due date", po_number: "PO number",
  currency: "Currency", subtotal: "Subtotal", tax_amount: "Tax", total: "Total",
};

export const STATUS_LABELS: Record<Status, string> = {
  queued: "Queued", processing: "Reading…", extracted: "Extracted", needs_attention: "Check",
  not_invoice: "Not an invoice", failed: "Failed",
};

export const PROBLEM_LABELS: Record<string, string> = {
  missing_required: "required value missing",
  unreadable_value: "value can't be read",
  not_on_page: "value not printed on the page",
  not_found_by_ocr: "couldn't be confirmed on the scan",
  misused_value: "value belongs to another field",
  amounts_do_not_add_up: "amounts don't add up",
  line_items_do_not_add_up: "line items don't add up",
  amount_not_captured: "an amount on the page wasn't captured",
  bank_account_not_captured: "a bank account on the page wasn't captured",
};

export function fieldLabel(name: string): string {
  return FIELD_LABELS[name] ?? name.replace(/_/g, " ");
}

export function problemLabel(code: string, field: string | null): string {
  const what = PROBLEM_LABELS[code] ?? code.replace(/_/g, " ");
  return field ? `${fieldLabel(field)}: ${what}` : what[0].toUpperCase() + what.slice(1);
}

export function money(value: string | null, currency?: string | null): string {
  if (value === null || value === undefined) return "—";
  const n = Number(value);
  if (Number.isNaN(n)) return value;
  const text = n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  return currency ? `${text} ${currency}` : text;
}

export function seconds(s: number | null): string {
  if (s === null || s === undefined) return "";
  return s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
}

export function isBusy(status: Status): boolean {
  return status === "queued" || status === "processing";
}
