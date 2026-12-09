import { describe, expect, it } from "vitest";
import { centsToString, pct, relTime, sumCents, tier, toCents } from "./format";
import { segment } from "./highlight";
import { reasonText, fieldReasonText } from "./labels";

describe("money math uses integer cents", () => {
  it("parses and sums without floating-point drift", () => {
    expect(toCents("0.10")).toBe(10);
    expect(sumCents(["0.10", "0.20", "1,000.05"])).toBe(100035);
    expect(sumCents(["1.00", ""])).toBeNull();
    expect(centsToString(-1234)).toBe("-12.34");
  });
});

describe("formatting", () => {
  it("formats percentages and confidence tiers", () => {
    expect(pct(0.9876)).toBe("98.8%");
    expect(pct(null)).toBe("—");
    expect([tier(0.95), tier(0.8), tier(0.2), tier(null)]).toEqual(["high", "medium", "low", "low"]);
  });
  it("describes relative time", () => {
    const now = Date.parse("2026-11-30T12:00:00Z");
    expect(relTime("2026-11-30T11:59:50Z", now)).toBe("just now");
    expect(relTime("2026-11-30T11:30:00Z", now)).toBe("30 min ago");
    expect(relTime("2026-11-28T12:00:00Z", now)).toBe("2 days ago");
  });
});

describe("highlight segmentation", () => {
  it("splits overlapping marks into segments", () => {
    const segs = segment("Total Due 196.35 EUR", [
      { key: "total", start: 10, end: 16, tone: "high" },
      { key: "currency", start: 17, end: 20, tone: "medium" },
      { key: "inj", start: 6, end: 13, tone: "alert" },
    ]);
    expect(segs.map((s) => s.text)).toEqual(["Total ", "Due ", "196", ".35", " ", "EUR"]);
    expect(segs[2].marks.map((m) => m.key)).toEqual(["total", "inj"]);
  });
  it("ignores marks outside the text", () => {
    expect(segment("abc", [{ key: "x", start: 2, end: 9, tone: "low" }])).toEqual([{ start: 0, end: 3, text: "abc", marks: [] }]);
  });
});

describe("human-readable reasons", () => {
  it("translates routing and field reasons", () => {
    expect(reasonText("low_confidence:invoice_date")).toBe("Unsure about invoice date");
    expect(reasonText("validation:iban_mismatch", { iban_mismatch: { severity: "error", category: "business", description: "Bank details differ" } })).toBe("Bank details differ");
    expect(reasonText("unsupported_document_type:credit_note")).toBe("Not an invoice (a credit note)");
    expect(reasonText("unsupported_document_type_suspected:receipt")).toBe("The agent says invoice, but it looks like a receipt");
    expect(fieldReasonText("label:total due")).toBe("Found next to “total due”");
  });
});
