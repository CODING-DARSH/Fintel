import { groupBySubQuestion } from "../parse";
import { ConfidenceRing } from "./ConfidenceRing";
import { EvidenceCard } from "./EvidenceCard";
import { EvidenceOverview } from "./EvidenceOverview";
import { Flow } from "./Flow";

const STOP_TEXT = {
  synthesized: "Answered from the evidence found",
  max_reflections: "Stopped after the maximum number of re-checks",
  no_new_evidence: "Stopped because re-checking found nothing new",
};

export function AnswerView({ result, elapsed, onFollowUp }) {
  const { status } = result;

  return (
    <article className="answer">
      <h1 className="question">{result.query}</h1>

      {(status === "pending" || status === "running") && (
        <div className="working" role="status">
          <span className="pulse" aria-hidden="true" />
          <div>
            <strong>{status === "pending" ? "Queued" : "Reading filings and the graph"}</strong>
            <p className="muted small">
              {elapsed}s so far. You can leave this page: the answer is saved and will appear in your history.
            </p>
          </div>
        </div>
      )}

      {status === "error" && (
        <p className="notice notice-error" role="alert">
          {result.error_message || "The agent couldn't finish this question."} Try asking it again.
        </p>
      )}

      {status === "done" && <DoneView result={result} onFollowUp={onFollowUp} />}
    </article>
  );
}

function DoneView({ result, onFollowUp }) {
  const chain = (result.reasoning_chain ?? "")
    .split(/\s*(?:->|→)\s*/)
    .map((s) => s.trim())
    .filter(Boolean);
  const groups = groupBySubQuestion(result.evidence);
  const hyp = result.hypothesis;

  return (
    <>
      <section className="verdict" aria-labelledby="h-answer">
        <ConfidenceRing value={result.confidence} />
        <div>
          <h2 id="h-answer" className="verdict-title">
            Answer
          </h2>
          <p className="answer-text">{result.answer ?? "No answer was produced."}</p>
          {STOP_TEXT[result.stopped_reason] && <p className="muted small">{STOP_TEXT[result.stopped_reason]}</p>}
        </div>
      </section>

      {chain.length > 1 && (
        <section className="block" aria-labelledby="h-chain">
          <h2 id="h-chain">How the risk travels</h2>
          <Flow steps={chain} />
        </section>
      )}

      <section className="block" aria-labelledby="h-based">
        <h2 id="h-based">What this is based on</h2>
        <EvidenceOverview evidence={result.evidence} subQuestions={result.sub_questions} />
      </section>

      {hyp && hyp.limiting_factors?.length > 0 && (
        <section className="block" aria-labelledby="h-limits">
          <h2 id="h-limits">What limits this answer</h2>
          <ul className="plain">
            {hyp.limiting_factors.map((f, i) => (
              <li key={i}>{f}</li>
            ))}
          </ul>
        </section>
      )}

      {result.contradictions.length > 0 && (
        <section className="block" aria-labelledby="h-contra">
          <h2 id="h-contra">Sources that disagree</h2>
          <ul className="plain">
            {result.contradictions.map((c, i) => (
              <li key={i}>
                {c.description}
                {c.resolution && <span className="muted"> {c.resolution}</span>}
              </li>
            ))}
          </ul>
        </section>
      )}

      {result.gaps.length > 0 && (
        <section className="block" aria-labelledby="h-gaps">
          <h2 id="h-gaps">What the data couldn't answer</h2>
          <ul className="plain">
            {result.gaps.map((g, i) => (
              <li key={i}>{g.description}</li>
            ))}
          </ul>
        </section>
      )}

      <section className="block" aria-labelledby="h-evidence">
        <h2 id="h-evidence">Evidence</h2>
        {result.evidence.length === 0 && <p className="muted">No evidence was recorded for this answer.</p>}
        {result.sub_questions.map((sq) => {
          const items = groups.get(sq.id) ?? [];
          if (items.length === 0) return null;
          return (
            <div className="group" key={sq.id}>
              <h3>{sq.text}</h3>
              {items.map((e) => (
                <EvidenceCard key={e.id} ev={e} supporting={!!hyp?.supporting_evidence_ids?.includes(e.id)} />
              ))}
            </div>
          );
        })}
      </section>

      {result.follow_up_questions && result.follow_up_questions.length > 0 && (
        <section className="block" aria-labelledby="h-follow">
          <h2 id="h-follow">Ask next</h2>
          <ul className="examples">
            {result.follow_up_questions.map((q) => (
              <li key={q}>
                <button type="button" className="link-btn" onClick={() => onFollowUp(q)}>
                  {q}
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  );
}