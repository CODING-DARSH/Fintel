import { useState } from "react";
import { describeSource, pct } from "../parse";

const CLAMP = 320;

export function EvidenceCard({ ev, supporting }) {
  const [open, setOpen] = useState(false);
  const { kind, label } = describeSource(ev.source);
  const long = ev.text.length > CLAMP;
  const shown = open || !long ? ev.text : `${ev.text.slice(0, CLAMP).trimEnd()}…`;
  const isGraph = ev.source.type !== "vector";

  return (
    <figure className={isGraph ? "ev ev-graph" : "ev ev-filing"} id={`ev-${ev.id}`}>
      <figcaption className="ev-head">
        <span className="stamp">{kind}</span>
        <span className="ev-label">{label}</span>
        {supporting && <span className="supports">Supports the conclusion</span>}
      </figcaption>
      <blockquote className="ev-text">{shown}</blockquote>
      {long && (
        <button type="button" className="link-btn small" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
          {open ? "Show less" : "Show full passage"}
        </button>
      )}
      <p className="ev-meta">
        {ev.primary_entity && <span>{ev.primary_entity}</span>}
        <span>Relevance {pct(ev.relevance)}</span>
        <span>Confidence {pct(ev.confidence)}</span>
        {ev.source.chunk_id && <code title="Chunk ID">{ev.source.chunk_id}</code>}
      </p>
    </figure>
  );
}