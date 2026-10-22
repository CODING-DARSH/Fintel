import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, getQuery, listQueries } from "./api";

const POLL_MS = 3000;

function readHash() {
  const m = /^#\/q\/([0-9a-fA-F-]+)$/.exec(window.location.hash);
  return m ? m[1] : null;
}

/** Current question id, kept in the URL hash (#/q/<id>) so links and refreshes work. */
export function useRouteId() {
  const [id, setId] = useState(readHash);
  useEffect(() => {
    const onChange = () => setId(readHash());
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  const go = useCallback((next) => {
    window.location.hash = next ? `#/q/${next}` : "#/";
  }, []);
  return [id, go];
}

const IDLE = { result: null, error: null, notFound: false, loading: false };

/** Loads one question and keeps polling while the agent is still working. */
export function useQueryResult(id, onSettled) {
  const [state, setState] = useState(IDLE);
  const settled = useRef(onSettled);
  settled.current = onSettled;

  useEffect(() => {
    if (!id) {
      setState(IDLE);
      return undefined;
    }
    let cancelled = false;
    let timer;
    let failures = 0;
    setState({ ...IDLE, loading: true });

    const tick = async () => {
      try {
        const result = await getQuery(id);
        if (cancelled) return;
        failures = 0;
        setState({ result, error: null, notFound: false, loading: false });
        if (result.status === "pending" || result.status === "running") {
          timer = window.setTimeout(tick, POLL_MS);
        } else {
          settled.current();
        }
      } catch (e) {
        if (cancelled) return;
        if (e instanceof ApiError && e.status === 404) {
          setState({ result: null, error: null, notFound: true, loading: false });
          return;
        }
        failures += 1;
        const msg = e instanceof Error ? e.message : "Something went wrong.";
        setState((s) => ({ ...s, error: msg, loading: false }));
        // A dropped connection shouldn't end the wait: retry a few times.
        const clientError = e instanceof ApiError && e.status >= 400 && e.status < 500;
        if (failures < 5 && !clientError) {
          timer = window.setTimeout(tick, POLL_MS * 2);
        }
      }
    };
    tick();
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
    };
  }, [id]);

  return state;
}

export function useHistory() {
  const [items, setItems] = useState([]);
  const [error, setError] = useState(null);
  const refresh = useCallback(async () => {
    try {
      setItems(await listQueries());
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Couldn't load history.");
    }
  }, []);
  useEffect(() => {
    refresh();
  }, [refresh]);
  return { items, error, refresh };
}

export function useElapsed(active) {
  const [s, setS] = useState(0);
  useEffect(() => {
    if (!active) return undefined;
    setS(0);
    const t = window.setInterval(() => setS((v) => v + 1), 1000);
    return () => window.clearInterval(t);
  }, [active]);
  return s;
}