/** The agent's reasoning chain drawn as connected steps. */
export function Flow({ steps }) {
  return (
    <ol className="flow">
      {steps.map((step, i) => (
        <li key={i} className="flow-step">
          <span className="flow-node">{step}</span>
        </li>
      ))}
    </ol>
  );
}