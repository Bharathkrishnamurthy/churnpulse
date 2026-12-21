export interface HealthStatus {
  status: "ok" | "degraded";
  database: {
    connected: boolean;
    pgvector_enabled: boolean;
    pgvector_version: string | null;
    error?: string;
  };
  lstm_model_ready: boolean;
  lstm_model_path: string;
  embedding_model: string;
  gemini_configured: boolean;
}

export interface BehaviorDriver {
  prior_avg: number;
  recent_7d_avg: number;
  pct_change: number;
}

export interface CustomerSummary {
  customer_id: string;
  plan_tier: string;
  tenure_months: number;
  monthly_revenue: number;
  churn_probability: number | null;
  risk_tier: "Low" | "Medium" | "High" | null;
  predicted_at: string | null;
  ticket_count: number;
  has_playbook: boolean;
}

export interface EventPoint {
  event_date: string;
  logins: number;
  session_duration: number;
  orders: number;
  cart_drops: number;
  tickets_opened: number;
}

export interface TicketRecord {
  ticket_id: string;
  customer_id: string;
  created_at: string;
  raw_text: string;
  category: string;
}

export interface Citation {
  ticket_id: string;
  category: string;
  excerpt: string;
}

export interface PlaybookAction {
  priority: "P1" | "P2" | "P3";
  owner: string;
  action_title: string;
  description: string;
  citations: Citation[];
}

export interface RetentionPlaybook {
  customer_id: string;
  risk_tier: "Low" | "Medium" | "High";
  churn_probability: number;
  executive_summary: string;
  key_risk_drivers: string[];
  actions: PlaybookAction[];
  outreach_email_draft: string;
  generator_mode: "gemini" | "deterministic_fallback";
}

export interface RetrievedEvidence {
  chunk_id: number;
  ticket_id: string;
  customer_id: string;
  chunk_index: number;
  chunk_text: string;
  category: string;
  dense_rank: number | null;
  fts_rank: number | null;
  dense_score: number | null;
  fts_score: number | null;
  rrf_score: number;
}

export interface GroundingReport {
  total_actions: number;
  grounded_actions: number;
  grounding_rate: number;
  invalid_citations: string[];
}

export interface PlaybookResponse {
  customer_id: string;
  retrieval_query: string;
  retrieval_mode: string;
  churn_probability: number;
  risk_tier: "Low" | "Medium" | "High";
  behavior_drivers: Record<string, BehaviorDriver>;
  evidence: RetrievedEvidence[];
  playbook: RetentionPlaybook;
  grounding_report: GroundingReport;
}

export interface CustomerDetail {
  customer_id: string;
  plan_tier: string;
  tenure_months: number;
  monthly_revenue: number;
  churn_probability: number | null;
  risk_tier: "Low" | "Medium" | "High" | null;
  predicted_at: string | null;
  playbook: RetentionPlaybook | null;
  events: EventPoint[];
  tickets: TicketRecord[];
  behavior_drivers: Record<string, BehaviorDriver>;
}

export interface PortfolioOverview {
  total_customers: number;
  scored_customers: number;
  high_risk_count: number;
  medium_risk_count: number;
  low_risk_count: number;
  mrr_at_risk: number;
  avg_churn_probability: number;
  total_tickets: number;
  total_chunks: number;
  risk_distribution: { name: string; count: number; color: string }[];
  plan_breakdown: {
    plan_tier: string;
    accounts: number;
    high_risk: number;
    avg_prob: number;
  }[];
  lstm_metrics: {
    best_epoch?: number;
    test_metrics?: {
      roc_auc: number;
      precision: number;
      recall: number;
      f1_score: number;
    };
  } | null;
}
