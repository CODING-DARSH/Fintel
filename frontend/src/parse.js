// e.g. GM_10K_2022-02-02_1A_004 -> GM · 10-K · 2022-02-02 · Item 1A
const CHUNK_RE = /^([A-Z0-9.\-]+?)_(10K|8K)_(\d{4}-\d{2}-\d{2})_([0-9A-Za-z.]+)_(\d+)$/;

export function parseChunkId(id) {
  if (!id) return null;
  const m = CHUNK_RE.exec(id);
  if (!m) return null;
  return {
    ticker: m[1],
    form: m[2] === "10K" ? "10-K" : "8-K",
    date: m[3],
    section: `Item ${m[4]}`,
  };
}

const RESULT_LABELS = {
  geographic_exposure: "Geographic exposure",
  propagation: "Impact propagation",
  supply_chain: "Supply chain",
  risk_exposure: "Risk exposure",
};

export function describeSource(src) {
  if (src.type === "vector") {
    const p = parseChunkId(src.chunk_id);
    return {
      kind: "Filing text",
      label: p ? `${p.ticker} ${p.form} · ${p.date} · ${p.section}` : src.chunk_id ?? "Filing",
    };
  }
  const rt = src.result_type ?? "relationship";
  return { kind: "Knowledge graph", label: RESULT_LABELS[rt] ?? rt.replace(/_/g, " ") };
}

export function pct(n) {
  return n == null ? "–" : `${Math.round(n * 100)}%`;
}

export function groupBySubQuestion(evidence) {
  const out = new Map();
  for (const e of evidence) {
    const list = out.get(e.sub_question_id) ?? [];
    list.push(e);
    out.set(e.sub_question_id, list);
  }
  return out;
}

export function timeAgo(iso) {
  if (!iso) return "";
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

/** Real numbers only: everything here is counted from the answer's own evidence. */
export function summarizeEvidence(evidence) {
  const filing = evidence.filter((e) => e.source?.type === "vector").length;
  const entities = new Set(evidence.map((e) => e.primary_entity).filter(Boolean));
  const dates = [];
  for (const e of evidence) {
    for (const d of e.filing_dates ?? []) dates.push(d);
    for (const id of [e.source?.chunk_id, ...(e.source?.chunks ?? [])]) {
      const parsed = parseChunkId(id);
      if (parsed) dates.push(parsed.date);
    }
  }
  const unique = [...new Set(dates)].filter((d) => !Number.isNaN(Date.parse(d))).sort();
  return {
    total: evidence.length,
    filing,
    graph: evidence.length - filing,
    entities: [...entities],
    dates: unique,
  };
}