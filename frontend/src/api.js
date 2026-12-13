const BASE = (import.meta.env.VITE_API_URL ?? "http://localhost:8090").replace(/\/$/, "");
const KEY = import.meta.env.VITE_API_KEY ?? "";
const TENANT_STORAGE_KEY = "fintel-tenant";

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

export function getStoredTenant() {
  try {
    const raw = localStorage.getItem(TENANT_STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export function setStoredTenant(tenant) {
  try {
    if (tenant) {
      localStorage.setItem(TENANT_STORAGE_KEY, JSON.stringify(tenant));
    } else {
      localStorage.removeItem(TENANT_STORAGE_KEY);
    }
  } catch {
    /* storage blocked */
  }
}

const FALLBACK_MESSAGES = {
  401: "Invalid credentials or API key.",
  404: "That item wasn't found.",
  422: "Please check your input and try again.",
  429: "Too many requests. Try again later.",
  503: "The server is busy or its database is unreachable. Try again shortly.",
};

async function request(path, init) {
  const tenant = getStoredTenant();
  let res;
  try {
    res = await fetch(`${BASE}${path}`, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...(KEY ? { "X-API-Key": KEY } : {}),
        ...(tenant?.tenant_id ? { "X-Tenant-Id": tenant.tenant_id } : {}),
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

export const loginCompany = (email, password) =>
  request("/auth/login", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });

export const listTenants = () => request("/auth/tenants").then((r) => r.tenants || []);

export const getDashboardOverview = () => request("/dashboard/overview");

export const getVendorDetail = (ticker) =>
  request(`/dashboard/vendor/${encodeURIComponent(ticker)}`);

export const getDashboardAlerts = (limit = 30) =>
  request(`/dashboard/alerts?limit=${limit}`);

export const getPurchaseOrders = (ticker = "", limit = 100) =>
  request(`/dashboard/purchase-orders?limit=${limit}${ticker ? `&ticker=${encodeURIComponent(ticker)}` : ""}`);

export const uploadErpCsv = (posCsv, vendorsCsv = "") =>
  request("/erp/upload", {
    method: "POST",
    body: JSON.stringify({ pos_csv: posCsv, vendors_csv: vendorsCsv || null }),
  });
