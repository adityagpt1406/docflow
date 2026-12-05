import { afterEach, describe, expect, it, vi } from "vitest";

describe("API key storage", () => {
  afterEach(() => { vi.unstubAllGlobals(); vi.resetModules(); });

  it("keeps the key in memory when the browser blocks storage (private windows, embedded frames)", async () => {
    const blocked = () => { throw new DOMException("blocked", "SecurityError"); };
    vi.stubGlobal("localStorage", { getItem: blocked, setItem: blocked, removeItem: blocked });
    const { auth } = await import("./api");
    expect(auth.get()).toBeNull();
    auth.set("demo-visitor");
    expect(auth.get()).toBe("demo-visitor");
    auth.clear();
    expect(auth.get()).toBeNull();
  });

  it("uses localStorage when it is available", async () => {
    const store = new Map<string, string>();
    vi.stubGlobal("localStorage", {
      getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => void store.set(k, v),
      removeItem: (k: string) => void store.delete(k),
    });
    const { auth } = await import("./api");
    auth.set("owner-key");
    expect(store.get("docflow.apiKey")).toBe("owner-key");
    expect(auth.get()).toBe("owner-key");
  });
});
