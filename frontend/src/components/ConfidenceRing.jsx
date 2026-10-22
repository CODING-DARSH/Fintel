import { pct } from "../parse";

const R = 34;
const C = 2 * Math.PI * R;

/** Circular gauge for the model's own confidence score. Shows a dash when there is no score. */
export function ConfidenceRing({ value }) {
  const has = typeof value === "number";
  const v = has ? Math.max(0, Math.min(1, value)) : 0;
  return (
    <div className="ring" role="img" aria-label={has ? `Confidence ${pct(value)}` : "No confidence score"}>
      <svg viewBox="0 0 80 80" width="88" height="88" aria-hidden="true">
        <circle cx="40" cy="40" r={R} className="ring-track" />
        {has && (
          <circle
            cx="40"
            cy="40"
            r={R}
            className="ring-fill"
            strokeDasharray={`${C * v} ${C}`}
            transform="rotate(-90 40 40)"
          />
        )}
      </svg>
      <span className="ring-num">{has ? pct(value) : "–"}</span>
      <span className="ring-cap">confidence</span>
    </div>
  );
}