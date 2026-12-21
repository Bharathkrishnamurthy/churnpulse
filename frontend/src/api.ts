import type {
  CustomerDetail,
  CustomerSummary,
  HealthStatus,
  PlaybookResponse,
  PortfolioOverview,
} from "./types";

const BASE = "/api";

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) message = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch {
      // keep default message
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetch(`${BASE}/health`).then((r) => handleJson<HealthStatus>(r)),

  overview: () => fetch(`${BASE}/metrics/overview`).then((r) => handleJson<PortfolioOverview>(r)),

  listCustomers: (params: { risk_tier?: string; plan_tier?: string; search?: string; limit?: number }) => {
    const qs = new URLSearchParams();
    if (params.risk_tier) qs.set("risk_tier", params.risk_tier);
    if (params.plan_tier) qs.set("plan_tier", params.plan_tier);
    if (params.search) qs.set("search", params.search);
    qs.set("limit", String(params.limit ?? 100));
    return fetch(`${BASE}/customers?${qs.toString()}`).then((r) =>
      handleJson<{ total: number; items: CustomerSummary[] }>(r)
    );
  },

  customerDetail: (customerId: string) =>
    fetch(`${BASE}/customers/${encodeURIComponent(customerId)}`).then((r) =>
      handleJson<CustomerDetail>(r)
    ),

  predict: (customerId: string) =>
    fetch(`${BASE}/customers/${encodeURIComponent(customerId)}/predict`).then((r) =>
      handleJson<{
        customer_id: string;
        churn_probability: number;
        risk_tier: "Low" | "Medium" | "High";
        window_days: number;
        events_used: number;
        predicted_at: string;
      }>(r)
    ),

  generatePlaybook: (
    customerId: string,
    payload: { query?: string; top_k?: number; retrieval_mode?: "hybrid" | "dense" | "fts" }
  ) =>
    fetch(`${BASE}/customers/${encodeURIComponent(customerId)}/playbook`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) => handleJson<PlaybookResponse>(r)),

  ingestEventsCsv: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return fetch(`${BASE}/ingest/events`, { method: "POST", body: form }).then((r) =>
      handleJson<{ rows_ingested: number; customers_affected: number }>(r)
    );
  },

  ingestTicketsCsv: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return fetch(`${BASE}/ingest/tickets`, { method: "POST", body: form }).then((r) =>
      handleJson<{ tickets_ingested: number; chunks_indexed: number }>(r)
    );
  },
};
