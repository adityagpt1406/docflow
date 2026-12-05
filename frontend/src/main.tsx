import "@fontsource/atkinson-hyperlegible/400.css";
import "@fontsource/atkinson-hyperlegible/700.css";
import "@fontsource/barlow-condensed/600.css";
import "@fontsource/barlow-condensed/700.css";
import "./styles.css";

import { StrictMode, createContext, useCallback, useContext, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, NavLink, Navigate, Route, Routes } from "react-router-dom";
import { api, auth } from "./api";
import { Logo, ToastProvider } from "./components";
import type { AppConfig, Me } from "./types";
import { LoginPage } from "./pages/Login";
import { DashboardPage } from "./pages/Dashboard";
import { DocumentsPage } from "./pages/Documents";
import { ReviewPage } from "./pages/Review";
import { EvalsPage } from "./pages/Evals";
import { OperationsPage } from "./pages/Operations";

interface Session { me: Me; config: AppConfig | null; signOut: () => void }
const SessionContext = createContext<Session | null>(null);
export const useSession = () => useContext(SessionContext) as Session;

function Shell({ session }: { session: Session }) {
  const [queue, setQueue] = useState<number | null>(null);
  useEffect(() => {
    if (!session.me.permissions.includes("read")) return;
    const load = () => api.documents({ status: "needs_review", limit: 1 }).then((r) => setQueue(r.total)).catch(() => undefined);
    load();
    const id = window.setInterval(load, 15000);
    return () => window.clearInterval(id);
  }, [session.me]);
  const canRead = session.me.permissions.includes("read");
  return (
    <div className="app">
      <nav className="rail" aria-label="Main">
        <NavLink to="/" className="brand"><Logo />DocFlow</NavLink>
        <div className="nav">
          {canRead ? (
            <>
              <NavLink to="/review">Review queue {queue ? <span className="count">{queue}</span> : null}</NavLink>
              <NavLink to="/documents">All documents</NavLink>
              <NavLink to="/" end>Dashboard</NavLink>
              <NavLink to="/evals">Evals</NavLink>
              <NavLink to="/operations">Operations</NavLink>
            </>
          ) : <NavLink to="/documents">Upload</NavLink>}
        </div>
        <div className="rail-foot">
          <strong>{session.me.name}</strong>
          {session.me.role}
          {session.config?.shadow_mode ? <div className="tag warn" style={{ marginTop: 6 }}>Shadow mode</div> : null}
          {session.config?.env === "demo" ? <div className="tag" style={{ marginTop: 6 }}>Public demo</div> : null}
          <div style={{ marginTop: 8 }}><button className="linkish" onClick={session.signOut}>Sign out</button></div>
        </div>
      </nav>
      <main id="main">
        <Routes>
          <Route path="/" element={canRead ? <DashboardPage /> : <Navigate to="/documents" />} />
          <Route path="/review" element={<DocumentsPage mode="queue" />} />
          <Route path="/documents" element={<DocumentsPage mode="all" />} />
          <Route path="/documents/:id" element={<ReviewPage />} />
          <Route path="/evals" element={<EvalsPage />} />
          <Route path="/operations" element={<OperationsPage />} />
          <Route path="*" element={<Navigate to="/" />} />
        </Routes>
      </main>
    </div>
  );
}

function App() {
  const [me, setMe] = useState<Me | null>(null);
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [checking, setChecking] = useState(Boolean(auth.get()));

  const signIn = useCallback(async (key: string) => {
    auth.set(key);
    const who = await api.me();
    setMe(who);
    if (who.permissions.includes("read")) api.config().then(setConfig).catch(() => undefined);
  }, []);
  const signOut = useCallback(() => { auth.clear(); setMe(null); }, []);

  useEffect(() => {
    const key = auth.get();
    if (key) signIn(key).catch(() => auth.clear()).finally(() => setChecking(false));
    const onUnauthorized = () => setMe(null);
    window.addEventListener("docflow:unauthorized", onUnauthorized);
    return () => window.removeEventListener("docflow:unauthorized", onUnauthorized);
  }, [signIn]);

  if (checking) return null;
  if (!me) return <LoginPage onSignIn={signIn} />;
  const session = { me, config, signOut };
  return (
    <SessionContext.Provider value={session}>
      <Shell session={session} />
    </SessionContext.Provider>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <ToastProvider>
        <App />
      </ToastProvider>
    </BrowserRouter>
  </StrictMode>,
);
