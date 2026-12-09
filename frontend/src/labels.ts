import type { RuleMeta, Status } from "./types";
import { humanize } from "./format";

export const FIELD_ORDER = [
  "vendor_name", "vendor_vat_id", "vendor_iban", "invoice_number", "invoice_date", "due_date", "po_number",
  "currency", "subtotal", "tax_amount", "total",
] as const;

export const FIELD_LABELS: Record<string, string> = {
  vendor_name: "Vendor", vendor_vat_id: "VAT ID", vendor_iban: "IBAN", invoice_number: "Invoice number",
  invoice_date: "Invoice date", due_date: "Due date", po_number: "PO number", currency: "Currency",
  subtotal: "Subtotal", tax_amount: "Tax", total: "Total",
};

export const REQUIRED = new Set(["vendor_name", "invoice_number", "invoice_date", "currency", "total"]);
export const AMOUNT_FIELDS = new Set(["subtotal", "tax_amount", "total"]);
export const DATE_FIELDS = new Set(["invoice_date", "due_date"]);

export const STATUS_LABELS: Record<Status, string> = {
  received: "Queued", processing: "Reading", needs_review: "Needs review", approved: "Approved",
  exported: "Exported", rejected: "Rejected", failed: "Failed",
};

const COMPLETENESS: Record<string, string> = {
  unaccounted_amounts: "Amounts on the page weren't captured",
  unaccounted_dates: "Dates on the page weren't captured",
  unaccounted_tax_id: "A tax ID on the page wasn't captured",
  unaccounted_iban: "The page shows bank details that weren't captured",
  unaccounted_po_reference: "A purchase-order reference wasn't captured",
};

export function reasonText(reason: string, rules: Record<string, RuleMeta> = {}): string {
  const [kind, detail = ""] = reason.split(/:(.*)/s);
  switch (kind) {
    case "prompt_injection_suspected": return "Contains instructions aimed at AI systems";
    case "amount_over_approval_limit": return "Above the auto-approval limit";
    case "degraded_extraction": return "Read by the fallback extractor during an outage";
    case "shadow_mode": return "Shadow mode is on: automation is only observing";
    case "no_text_extracted": return "No readable text in the file";
    case "extraction_unavailable": return "Extraction did not run";
    case "unsupported_document_type": return detail ? `Not an invoice (a ${detail.replace("_", " ")})` : "Not an invoice";
    case "unsupported_document_type_suspected": return `The agent says invoice, but it looks like a ${detail.replace("_", " ")}`;
    case "low_confidence": return `Unsure about ${FIELD_LABELS[detail]?.toLowerCase() ?? detail}`;
    case "missing_value": return `${FIELD_LABELS[detail] ?? detail} label found, value unreadable`;
    case "completeness": return COMPLETENESS[detail] ?? humanize(detail);
    case "validation": return rules[detail]?.description ?? humanize(detail);
    default: return humanize(reason);
  }
}

const FIELD_REASONS: Record<string, string> = {
  single_consistent_candidate: "Only one value for this on the page",
  conflicting_candidates: "The page shows different values for this",
  arithmetic_consistent: "Adds up with the other amounts",
  line_items_sum_to_total: "Line items add up to it",
  vendor_master_match: "Matches the vendor master",
  vendor_not_in_master: "Not in the vendor master",
  name_differs_from_vendor_master: "Vendor found by VAT ID, but the name doesn't match",
  matches_vendor_master: "Matches the vendor master",
  matches_vendor_currency: "Vendor's usual currency",
  po_verified: "Purchase order exists for this vendor",
  not_found_in_document: "Not found on the page",
  independent_extractor_agrees: "A second extractor read the same value",
  independent_extractor_disagrees: "A second extractor read something else",
  other_extractor_found_value: "A second extractor found a value here",
  inconsistent_with_other_fields: "Doesn't add up with the other amounts",
  validation_warning: "A check raised a warning",
  ambiguous_day_month_order: "Day and month could be swapped",
  day_month_order_from_currency_locale: "Day/month order taken from the currency",
  date_order_matches_vendor_country: "Date order matches the vendor's country",
  matched_known_vendor_name: "Name matches a known vendor",
  first_line_guess: "Guessed from the letterhead",
  vendor_label: "Found next to a vendor label",
  unlabelled_iban: "IBAN found without a label",
  label_found_value_missing: "Label found, value unreadable",
  summed_multiple_tax_lines: "Sum of several tax lines",
  dollar_symbol_assumed_usd: "“$” read as US dollars",
  iso_code: "Currency code printed on the page",
  currency_symbol: "Currency symbol printed on the page",
  human_verified: "Entered by a reviewer",
  llm_self_reported: "Model's own estimate",
  confidence_not_reported: "The model didn't say how sure it was",
  filled_from_offline_extractor: "The model left this empty; the offline extractor found it on the page",
  model_says_not_invoice: "The agent says this isn't an invoice",
  unparseable_amount: "Couldn't be read as an amount",
  unparseable_date: "Couldn't be read as a date",
};

export function fieldReasonText(reason: string): string {
  if (reason.startsWith("label:")) {
    const label = reason.slice(6).replace(" (in prose)", "");
    return reason.endsWith("(in prose)") ? `Found inside a sentence next to “${label}”` : `Found next to “${label}”`;
  }
  return FIELD_REASONS[reason] ?? humanize(reason);
}

export const STAGE_LABELS: Record<string, string> = {
  text_extraction: "Read text", classification: "Classify", guardrails: "Guardrails", page_images: "Render pages",
  extraction: "AI agent",
  normalization: "Normalise", grounding: "Ground", validation: "Validate", scoring: "Score",
  completeness: "Completeness",
};

export const AGENT_PROBLEMS: Record<string, string> = {
  missing_required: "required value missing",
  not_on_page: "value not on the page",
  unreadable_value: "value unreadable",
  amounts_do_not_add_up: "amounts don't add up",
  line_items_do_not_add_up: "line items don't add up",
  unaccounted_value: "value on the page not captured",
};
