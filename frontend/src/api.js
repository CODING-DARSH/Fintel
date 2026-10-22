const BASE = (import.meta.env.VITE_API_URL ?? "http://localhost:8090").replace(/\/$/, "");
const KEY = import.meta.env.VITE_API_KEY ?? "";

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

const FALLBACK_MESSAGES = {
  401: "The server rejected the API key. Check VITE_API_KEY.",
  404: "That question wasn't found.",
  422: "The question must be between 5 and 1000 characters.",
  429: "Too many questions. Try again later.",
  503: "The server is busy or its database is unreachable. Try again shortly.",
};

async function request(path, init) {
  let res;
  try {
    res = await fetch(`${BASE}${path}`, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...(KEY ? { "X-API-Key": KEY } : {}),
        ...(init && init.headers),
      },
    });
  } catch {
    throw new ApiError("Can't reach the Fintel server. Check your connection and try again.", 0);
  }
  if (!res.ok) {
    let detail = "";
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : "";
    } catch {
      /* body wasn't JSON */
    }
    throw new ApiError(detail || FALLBACK_MESSAGES[res.status] || `Request failed (${res.status}).`, res.status);
  }
  return res.json();
}

export const submitQuery = (query, maxReflectionLoops = 2, kPerHop = 5) =>
  request("/query", {
    method: "POST",
    body: JSON.stringify({ query, max_reflection_loops: maxReflectionLoops, k_per_hop: kPerHop }),
  });

export const getQuery = (id) => request(`/queries/${encodeURIComponent(id)}`);

export const listQueries = (limit = 30) => request(`/queries?limit=${limit}`).then((r) => r.queries);