import { timeAgo } from "../parse";

const STATUS_TEXT = {
  pending: "Queued",
  running: "Working",
  error: "Failed",
};

export function History({ items, error, activeId, onPick }) {
  if (error) return <p className="muted small">{error}</p>;
  if (items.length === 0) return <p className="muted small">Your questions will appear here.</p>;
  return (
    <ul className="history">
      {items.map((q) => (
        <li key={q.id}>
          <button
            type="button"
            className={q.id === activeId ? "history-item is-active" : "history-item"}
            onClick={() => onPick(q.id)}
            aria-current={q.id === activeId ? "true" : undefined}
          >
            <span className="history-q">{q.query}</span>
            <span className="history-meta">
              {STATUS_TEXT[q.status] ?? ""}
              {STATUS_TEXT[q.status] ? " · " : ""}
              {timeAgo(q.created_at)}
            </span>
          </button>
        </li>
      ))}
    </ul>
  );
}