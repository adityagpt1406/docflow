import { describe, expect, it } from "vitest";
import { fieldLabel, isBusy, money, problemLabel, seconds } from "./format";

describe("format", () => {
  it("labels fields and problems", () => {
    expect(fieldLabel("vendor_vat_id")).toBe("Vendor tax ID");
    expect(fieldLabel("something_new")).toBe("something new");
    expect(problemLabel("not_on_page", "due_date")).toBe("Due date: value not printed on the page");
    expect(problemLabel("amount_not_captured", null)).toBe("An amount on the page wasn't captured");
  });
  it("formats money and durations", () => {
    expect(money("1234.5", "EUR")).toBe("1,234.50 EUR");
    expect(money(null)).toBe("—");
    expect(seconds(42.04)).toBe("42.0 s");
    expect(seconds(75)).toBe("1 min 15 s");
  });
  it("knows which statuses are still working", () => {
    expect(isBusy("processing")).toBe(true);
    expect(isBusy("extracted")).toBe(false);
  });
});
