"""Pydantic request/response schemas for the ChurnPulse FastAPI service."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.rag.playbook import RetentionPlaybook


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    database: dict[str, Any]
    lstm_model_ready: bool
    lstm_model_path: str
    embedding_model: str
    gemini_configured: bool


class EventRecordIn(BaseModel):
    customer_id: str
    event_date: date
    logins: int = Field(..., ge=0)
    session_duration: float = Field(..., ge=0)
    orders: int = Field(..., ge=0)
    cart_drops: int = Field(..., ge=0)
    tickets_opened: int = Field(..., ge=0)


class EventIngestRequest(BaseModel):
    events: list[EventRecordIn] = Field(..., min_length=1)


class EventIngestResponse(BaseModel):
    rows_ingested: int
    customers_affected: int


class TicketRecordIn(BaseModel):
    ticket_id: str
    customer_id: str
    created_at: datetime | None = None
    raw_text: str = Field(..., min_length=1)
    category: str = "General"


class TicketIngestRequest(BaseModel):
    tickets: list[TicketRecordIn] = Field(..., min_length=1)


class TicketIngestResponse(BaseModel):
    tickets_ingested: int
    chunks_indexed: int


class PredictResponse(BaseModel):
    customer_id: str
    churn_probability: float
    risk_tier: Literal["Low", "Medium", "High"]
    window_days: int
    events_used: int
    behavior_drivers: dict[str, dict[str, float]]
    predicted_at: datetime


class PlaybookRequest(BaseModel):
    query: str | None = Field(
        default=None,
        description="Optional retrieval focus query (e.g. 'ERR-5042 billing cancellation').",
    )
    top_k: int = Field(default=5, ge=1, le=15)
    retrieval_mode: Literal["hybrid", "dense", "fts"] = "hybrid"


class RetrievedEvidenceOut(BaseModel):
    chunk_id: int
    ticket_id: str
    customer_id: str
    chunk_index: int
    chunk_text: str
    category: str
    dense_rank: int | None = None
    fts_rank: int | None = None
    dense_score: float | None = None
    fts_score: float | None = None
    rrf_score: float


class GroundingReportOut(BaseModel):
    total_actions: int
    grounded_actions: int
    grounding_rate: float
    invalid_citations: list[str]


class PlaybookResponse(BaseModel):
    customer_id: str
    retrieval_query: str
    retrieval_mode: str
    churn_probability: float
    risk_tier: Literal["Low", "Medium", "High"]
    behavior_drivers: dict[str, dict[str, float]]
    evidence: list[RetrievedEvidenceOut]
    playbook: RetentionPlaybook
    grounding_report: GroundingReportOut


class CustomerSummary(BaseModel):
    customer_id: str
    plan_tier: str
    tenure_months: int
    monthly_revenue: float
    churn_probability: float | None = None
    risk_tier: str | None = None
    predicted_at: datetime | None = None
    ticket_count: int = 0
    has_playbook: bool = False


class CustomerListResponse(BaseModel):
    total: int
    items: list[CustomerSummary]


class TicketOut(BaseModel):
    ticket_id: str
    customer_id: str
    created_at: datetime
    raw_text: str
    category: str


class EventPointOut(BaseModel):
    event_date: date
    logins: int
    session_duration: float
    orders: int
    cart_drops: int
    tickets_opened: int


class CustomerDetailResponse(BaseModel):
    customer_id: str
    plan_tier: str
    tenure_months: int
    monthly_revenue: float
    churn_probability: float | None = None
    risk_tier: str | None = None
    predicted_at: datetime | None = None
    playbook: dict[str, Any] | None = None
    events: list[EventPointOut]
    tickets: list[TicketOut]
    behavior_drivers: dict[str, dict[str, float]]


class PortfolioOverviewResponse(BaseModel):
    total_customers: int
    scored_customers: int
    high_risk_count: int
    medium_risk_count: int
    low_risk_count: int
    mrr_at_risk: float
    avg_churn_probability: float
    total_tickets: int
    total_chunks: int
    risk_distribution: list[dict[str, Any]]
    plan_breakdown: list[dict[str, Any]]
    lstm_metrics: dict[str, Any] | None = None
