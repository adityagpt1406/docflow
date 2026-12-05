import { useEffect, useRef, useState, type FormEvent } from "react";
import { ApiError, api } from "../api";
import { Logo } from "../components";
import type { DemoInfo } from "../types";

export function LoginPage({ onSignIn }: { onSignIn: (key: string) => Promise<void> }) {
  const [key, setKey] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [demo, setDemo] = useState<DemoInfo | null>(null);
  const input = useRef<HTMLInputElement>(null);

  // Focus the key field only once we know there's no demo button to offer first.
  useEffect(() => {
    api.demo().then((info) => {
      setDemo(info);
      if (!info.enabled) input.current?.focus();
    });
  }, []);

  async function signIn(value: string) {
    setBusy(true);
    setError(null);
    try {
      await onSignIn(value.trim());
    } catch (err) {
      setError(err instanceof ApiError && err.status === 401 ? "That key wasn't recognised. Check it and try again." : "The server can't be reached. Is the API running?");
    } finally {
      setBusy(false);
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    signIn(key);
  }

  const publicDemo = demo?.enabled && demo.key ? demo.key : null;
  return (
    <div className="login">
      <form onSubmit={submit}>
        <Logo size={34} />
        <h1>DocFlow</h1>
        <p>Review invoices, clear exceptions, and keep an eye on the pipeline.</p>
        {publicDemo ? (
          <section className="demo-entry" aria-labelledby="demo-title">
            <h2 id="demo-title">Public demo</h2>
            <p>Sample invoices from fictional vendors, read without an AI model. Anything you upload is visible to other visitors and is deleted when the demo restarts, so please don't upload real invoices.</p>
            <button type="button" className="btn primary" disabled={busy} onClick={() => signIn(publicDemo)}>{busy ? "Opening…" : "Try the demo"}</button>
          </section>
        ) : null}
        <label htmlFor="key">{publicDemo ? "Or sign in with your own key" : "API key"}</label>
        <input id="key" ref={input} className="input" type="password" autoComplete="current-password" value={key}
          onChange={(e) => setKey(e.target.value)} required />
        {error ? <p className="error" role="alert">{error}</p> : null}
        {publicDemo ? <div style={{ height: 14 }} /> : <p className="small muted" style={{ margin: "10px 0 18px" }}>Local development keys are listed in <code>.env.example</code>.</p>}
        <button className={publicDemo ? "btn" : "btn primary"} type="submit" disabled={busy || !key.trim()}>{busy ? "Signing in…" : "Sign in"}</button>
      </form>
    </div>
  );
}
