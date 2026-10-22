import { summarizeEvidence } from "../parse";

function Timeline({ dates }) {
  if (dates.length === 0) return null;
  const t = dates.map((d) => Date.parse(d));
  const min = Math.min(...t);
  const max = Math.max(...t);
  const span = max - min;
  const x = (v) => (span === 0 ? 50 : 4 + ((v - min) / span) * 92);
  const fmt = (ms) => new Date(ms).toLocaleDateString(undefined, { year: "numeric", month: "short" });
  return (
    <figure className="timeline">
      <figcaption>Filing dates behind this answer</figcaption>
      <svg viewBox="0 0 100 14" preserveAspectRatio="none" role="img" aria-label={`Filings from ${fmt(min)} to ${fmt(max)}`}>
        <line x1="2" y1="7" x2="98" y2="7" className="tl-line" vectorEffect="non-scaling-stroke" />
      </svg>
      <div className="tl-dots">
        {t.map((v, i) => (
          <span key={i} className="tl-dot" style={{ left: `${x(v)}%` }} title={dates[i]} />
        ))}
      </div>
      <div className="tl-labels">
        <span>{fmt(min)}</span>
        {span > 0 && <span>{fmt(max)}</span>}
      </div>
    </figure>
  );
}

/** Counts taken straight from the evidence list: nothing estimated. */
export function EvidenceOverview({ evidence, subQuestions }) {
  const s = summarizeEvidence(evidence);
  if (s.total === 0) return null;
  const plural = (n, one, many) => (n === 1 ? one : many);
  const tiles = [
    [plural(s.filing, "Filing passage", "Filing passages"), s.filing],
    [plural(s.graph, "Graph result", "Graph results"), s.graph],
    [plural(s.entities.length, "Entity", "Entities"), s.entities.length],
    [plural(subQuestions.length, "Sub-question", "Sub-questions"), subQuestions.length],
  ];
  return (
    <div className="overview">
      <ul className="tiles">
        {tiles.map(([label, n]) => (
          <li key={label} className="tile">
            <span className="tile-n">{n}</span>
            <span className="tile-l">{label}</span>
          </li>
        ))}
      </ul>
      {s.entities.length > 0 && (
        <ul className="chips" aria-label="Entities in the evidence">
          {s.entities.slice(0, 14).map((e) => (
            <li key={e} className="chip">
              {e}
            </li>
          ))}
        </ul>
      )}
      <Timeline dates={s.dates} />
    </div>
  );
}