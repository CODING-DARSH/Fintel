import { useEffect, useState } from "react";
import { submitQuery } from "./api";
import { useElapsed, useHistory, useQueryResult, useRouteId } from "./hooks";
import { AnswerView } from "./components/AnswerView";
import { History } from "./components/History";

const THEMES = [
  ["mono", "Mono"],
  ["ledger", "Dark"],
  ["sage", "Sage"],
];

function useTheme() {
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem("fintel-theme") || "mono";
    } catch {
      return "mono";
    }
  });
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("fintel-theme", theme);
    } catch {
      /* storage blocked: the theme still applies for this visit */
    }
  }, [theme]);
  return [theme, setTheme];
}

const EXAMPLES = [
  "How exposed is Amazon to rising fuel and logistics costs, and has it disclosed any mitigation strategy?",
  "Which companies disclose significant supply-chain exposure to China?",
  "How would a lithium supply disruption cascade through battery suppliers to automakers?",
];

export default function App() {
  const [theme, setTheme] = useTheme();
  const [id, go] = useRouteId();
  const history = useHistory();
  const state = useQueryResult(id, history.refresh);
  const [text, setText] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState(null);

  const working = state.result?.status === "pending" || state.result?.status === "running";
  const elapsed = useElapsed(!!working);
  const tooShort = text.trim().length < 5;

  async function send() {
    if (tooShort || submitting) return;
    setSubmitting(true);
    setFormError(null);
    try {
      const { query_id } = await submitQuery(text.trim());
      go(query_id);
      setText("");
      history.refresh();
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Couldn't send the question.");
    } finally {
      setSubmitting(false);
    }
  }

  function onSubmit(e) {
    e.preventDefault();
    send();
  }

  return (
    <div className="shell">
      <aside className="rail" aria-label="Past questions">
        <a className="brand" href="#/" onClick={() => go(null)}>
          Fintel
        </a>
        <History items={history.items} error={history.error} activeId={id} onPick={go} />
        <div className="themes" role="group" aria-label="Color theme">
          {THEMES.map(([key, label]) => (
            <button
              key={key}
              type="button"
              className={theme === key ? "theme-btn is-on" : "theme-btn"}
              aria-pressed={theme === key}
              onClick={() => setTheme(key)}
            >
              {label}
            </button>
          ))}
        </div>
      </aside>

      <main className="main">
        <form className="ask" onSubmit={onSubmit}>
          <label htmlFor="q" className="ask-label">
            Ask about SEC filings, company risks and how they connect
          </label>
          <textarea
            id="q"
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
                e.preventDefault();
                send();
              }
            }}
            rows={3}
            maxLength={1000}
            placeholder="e.g. How exposed is Nvidia to Taiwan manufacturing risk?"
          />
          <div className="ask-row">
            <span className="hint">Ctrl + Enter to send</span>
            <button type="submit" disabled={tooShort || submitting}>
              {submitting ? "Sending…" : "Ask"}
            </button>
          </div>
          {formError && (
            <p className="notice notice-error" role="alert">
              {formError}
            </p>
          )}
        </form>

        {!id && (
          <section className="hero">
            <svg className="hero-art" viewBox="0 0 240 160" aria-hidden="true">
              <g className="hero-edges">
                <line x1="30" y1="120" x2="90" y2="60" />
                <line x1="90" y1="60" x2="160" y2="90" />
                <line x1="160" y1="90" x2="210" y2="30" />
                <line x1="90" y1="60" x2="120" y2="20" />
                <line x1="160" y1="90" x2="190" y2="140" />
                <line x1="30" y1="120" x2="100" y2="140" />
                <line x1="100" y1="140" x2="160" y2="90" />
              </g>
              <g className="hero-nodes">
                <circle cx="30" cy="120" r="5" />
                <circle cx="90" cy="60" r="8" />
                <circle cx="160" cy="90" r="6" />
                <circle cx="210" cy="30" r="4" />
                <circle cx="120" cy="20" r="4" />
                <circle cx="190" cy="140" r="5" />
                <circle cx="100" cy="140" r="4" />
              </g>
            </svg>
            <h2>Ask a question. See the passage that backs the answer.</h2>
            <p>
              Fintel searches SEC filings and a graph of how companies, risks and suppliers connect, then shows the
              exact text behind every claim.
            </p>
            <ul className="starters">
              {EXAMPLES.map((ex) => (
                <li key={ex}>
                  <button type="button" className="starter" onClick={() => setText(ex)}>
                    <span>{ex}</span>
                    <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
                      <path d="M3 8h9M8.5 4l4 4-4 4" fill="none" stroke="currentColor" strokeWidth="1.5" />
                    </svg>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}

        {id && state.notFound && (
          <p className="notice notice-error">That question doesn't exist. It may have been removed.</p>
        )}
        {id && state.loading && !state.result && <p className="muted">Loading…</p>}
        {id && state.error && (
          <p className="notice notice-error" role="alert">
            {state.error}
          </p>
        )}
        {state.result && <AnswerView result={state.result} elapsed={elapsed} onFollowUp={(q) => setText(q)} />}
      </main>
    </div>
  );
}