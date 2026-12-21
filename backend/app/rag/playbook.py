"""Grounded retention playbook generation using Gemini Structured JSON + fallback."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.config import get_settings
from app.rag.retriever import RetrievedChunk


class Citation(BaseModel):
    ticket_id: str = Field(..., description="Exact ticket_id from the retrieved evidence.")
    category: str = Field(..., description="Ticket category.")
    excerpt: str = Field(..., description="Verbatim supporting excerpt from the ticket.")


class PlaybookAction(BaseModel):
    priority: Literal["P1", "P2", "P3"]
    owner: str = Field(..., description="Responsible team, e.g. Customer Success, Billing, Engineering.")
    action_title: str
    description: str
    citations: list[Citation] = Field(..., min_length=1)


class RetentionPlaybook(BaseModel):
    customer_id: str
    risk_tier: Literal["Low", "Medium", "High"]
    churn_probability: float
    executive_summary: str
    key_risk_drivers: list[str]
    actions: list[PlaybookAction]
    outreach_email_draft: str
    generator_mode: Literal["gemini", "deterministic_fallback"] = "deterministic_fallback"


CODE_EXTRACT_RE = re.compile(r"\b[A-Za-z]{2,}(?:-[A-Za-z0-9]{2,})+\b")

CATEGORY_OWNER_MAP = {
    "Billing": "Billing Operations",
    "Reliability": "Site Reliability Engineering",
    "Integration": "Solutions Engineering",
    "Onboarding": "Onboarding & Enablement",
    "Account & NPS": "Executive Customer Success",
    "Feature Gap": "Product Management",
}


def _short_excerpt(text: str, max_len: int = 200) -> str:
    compact = " ".join(text.strip().split())
    if len(compact) <= max_len:
        return compact
    cut = compact.rfind(" ", 0, max_len)
    return compact[: cut if cut > 80 else max_len].rstrip() + "..."


def _build_behavior_driver_bullets(behavior_drivers: dict[str, dict[str, float]]) -> list[str]:
    bullets: list[str] = []
    for metric, label, bad_if_negative in [
        ("logins", "Daily logins", True),
        ("session_duration", "Session duration (min)", True),
        ("orders", "Daily orders", True),
        ("cart_drops", "Cart drops", False),
        ("tickets_opened", "Tickets opened", False),
    ]:
        info = behavior_drivers.get(metric)
        if not info:
            continue
        pct = info["pct_change"]
        if (bad_if_negative and pct <= -15.0) or (not bad_if_negative and pct >= 25.0):
            direction = "dropped" if pct < 0 else "increased"
            bullets.append(
                f"{label} {direction} by {abs(pct):.1f}% "
                f"(prior avg {info['prior_avg']} -> last 7d avg {info['recent_7d_avg']})."
            )
    if not bullets:
        bullets.append("Recent 7-day engagement metrics remain broadly stable versus prior baseline.")
    return bullets


def build_prompt(
    customer_id: str,
    plan_tier: str,
    monthly_revenue: float,
    churn_probability: float,
    risk_tier: str,
    behavior_drivers: dict[str, dict[str, float]],
    retrieved_chunks: list[RetrievedChunk],
) -> str:
    evidence_block = "\n\n".join(
        f"[{c.ticket_id} | category={c.category} | rrf_score={c.rrf_score}]\n{c.chunk_text}"
        for c in retrieved_chunks
    )
    return (
        "You are ChurnPulse, a customer retention strategist. Produce a strictly grounded "
        "retention playbook in JSON matching the requested schema.\n\n"
        "STRICT GROUNDING RULES:\n"
        "1. Every action MUST include at least one citation referencing an exact ticket_id "
        "from the Retrieved Evidence below, with a verbatim excerpt copied from that ticket.\n"
        "2. Never invent error codes, invoice numbers, or complaints not present in the evidence.\n"
        "3. Tie your executive summary to both the LSTM numerical risk signals and the ticket evidence.\n\n"
        f"ACCOUNT CONTEXT:\n"
        f"- Customer ID: {customer_id}\n"
        f"- Plan Tier: {plan_tier}\n"
        f"- Monthly Revenue: ${monthly_revenue:,.2f}\n"
        f"- Predicted Churn Probability: {churn_probability:.1%}\n"
        f"- Risk Tier: {risk_tier}\n"
        f"- Behavioral Drivers (recent 7d vs prior window): {json.dumps(behavior_drivers)}\n\n"
        f"RETRIEVED SUPPORT TICKET EVIDENCE:\n{evidence_block}\n"
    )


def generate_deterministic_playbook(
    customer_id: str,
    plan_tier: str,
    monthly_revenue: float,
    churn_probability: float,
    risk_tier: str,
    behavior_drivers: dict[str, dict[str, float]],
    retrieved_chunks: list[RetrievedChunk],
) -> RetentionPlaybook:
    """Create a grounded, citation-backed playbook without calling an external LLM."""
    driver_bullets = _build_behavior_driver_bullets(behavior_drivers)

    actions: list[PlaybookAction] = []
    seen_tickets: set[str] = set()
    priorities: list[Literal["P1", "P2", "P3"]] = ["P1", "P2", "P3"]

    for chunk in retrieved_chunks:
        if chunk.ticket_id in seen_tickets:
            continue
        seen_tickets.add(chunk.ticket_id)
        owner = CATEGORY_OWNER_MAP.get(chunk.category, "Customer Success")
        codes = CODE_EXTRACT_RE.findall(chunk.chunk_text)
        code_hint = f" ({', '.join(dict.fromkeys(codes[:2]))})" if codes else ""
        priority = priorities[min(len(actions), len(priorities) - 1)]

        actions.append(
            PlaybookAction(
                priority=priority,
                owner=owner,
                action_title=f"Resolve {chunk.category} issue{code_hint} from {chunk.ticket_id}",
                description=(
                    f"Assign {owner} to verify root cause and provide a dated resolution update "
                    f"for {customer_id} covering the issue reported in {chunk.ticket_id}{code_hint}."
                ),
                citations=[
                    Citation(
                        ticket_id=chunk.ticket_id,
                        category=chunk.category,
                        excerpt=_short_excerpt(chunk.chunk_text),
                    )
                ],
            )
        )
        if len(actions) >= 3:
            break

    top_cats = list(dict.fromkeys(c.category for c in retrieved_chunks[:3]))
    cat_summary = ", ".join(top_cats) if top_cats else "general account usage"
    summary = (
        f"{customer_id} ({plan_tier}, ${monthly_revenue:,.2f}/mo) shows a "
        f"{churn_probability:.1%} churn probability ({risk_tier} risk). "
        f"Recent ticket evidence points primarily to {cat_summary}. "
        f"Immediate coordinated outreach is recommended to protect MRR."
    )

    ref_tickets = ", ".join(a.citations[0].ticket_id for a in actions) or "recent feedback"
    email_draft = (
        f"Subject: Proactive check-in on your {plan_tier} workspace ({customer_id})\n\n"
        f"Hi team,\n\n"
        f"I reviewed your recent activity and support threads ({ref_tickets}) and want to "
        f"ensure everything affecting {cat_summary} is fully resolved. I have looped in our "
        f"specialists to prioritize the open items above and would appreciate 15 minutes this "
        f"week to walk through the fix plan and confirm your renewal goals.\n\n"
        f"Best regards,\nCustomer Success Team"
    )

    return RetentionPlaybook(
        customer_id=customer_id,
        risk_tier=risk_tier,  # type: ignore[arg-type]
        churn_probability=round(churn_probability, 4),
        executive_summary=summary,
        key_risk_drivers=driver_bullets,
        actions=actions,
        outreach_email_draft=email_draft,
        generator_mode="deterministic_fallback",
    )


def verify_playbook_grounding(
    playbook: RetentionPlaybook,
    retrieved_chunks: list[RetrievedChunk],
) -> dict[str, Any]:
    """Check whether every recommended action cites a valid retrieved ticket chunk."""
    by_ticket: dict[str, list[str]] = {}
    for ch in retrieved_chunks:
        by_ticket.setdefault(ch.ticket_id, []).append(" ".join(ch.chunk_text.lower().split()))

    total_actions = len(playbook.actions)
    grounded_actions = 0
    invalid_citations: list[str] = []

    for action in playbook.actions:
        if not action.citations:
            continue
        action_ok = False
        for cit in action.citations:
            source_texts = by_ticket.get(cit.ticket_id)
            if not source_texts:
                invalid_citations.append(f"{cit.ticket_id}: not in retrieved set")
                continue
            excerpt_norm = " ".join(cit.excerpt.lower().rstrip(".").split())
            probe = excerpt_norm[:60]
            if any(probe and probe in src for src in source_texts):
                action_ok = True
            else:
                invalid_citations.append(f"{cit.ticket_id}: excerpt mismatch")
        if action_ok:
            grounded_actions += 1

    rate = (grounded_actions / total_actions) if total_actions > 0 else 1.0
    return {
        "total_actions": total_actions,
        "grounded_actions": grounded_actions,
        "grounding_rate": round(rate, 4),
        "invalid_citations": invalid_citations,
    }


def generate_retention_playbook(
    customer_id: str,
    plan_tier: str,
    monthly_revenue: float,
    churn_probability: float,
    risk_tier: str,
    behavior_drivers: dict[str, dict[str, float]],
    retrieved_chunks: list[RetrievedChunk],
    api_key: str | None = None,
    model_name: str | None = None,
) -> RetentionPlaybook:
    """Generate a structured, cited playbook via Gemini API or deterministic fallback."""
    settings = get_settings()
    key = api_key if api_key is not None else settings.gemini_api_key
    model = model_name or settings.gemini_model

    if not key or not retrieved_chunks:
        return generate_deterministic_playbook(
            customer_id=customer_id,
            plan_tier=plan_tier,
            monthly_revenue=monthly_revenue,
            churn_probability=churn_probability,
            risk_tier=risk_tier,
            behavior_drivers=behavior_drivers,
            retrieved_chunks=retrieved_chunks,
        )

    prompt = build_prompt(
        customer_id=customer_id,
        plan_tier=plan_tier,
        monthly_revenue=monthly_revenue,
        churn_probability=churn_probability,
        risk_tier=risk_tier,
        behavior_drivers=behavior_drivers,
        retrieved_chunks=retrieved_chunks,
    )

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=RetentionPlaybook,
                temperature=0.2,
            ),
        )
        raw_json = response.text or ""
        playbook = RetentionPlaybook.model_validate_json(raw_json)
        playbook.generator_mode = "gemini"
        return playbook
    except Exception:
        # Resilient fallback keeps the retention workflow available if Gemini errors/times out
        return generate_deterministic_playbook(
            customer_id=customer_id,
            plan_tier=plan_tier,
            monthly_revenue=monthly_revenue,
            churn_probability=churn_probability,
            risk_tier=risk_tier,
            behavior_drivers=behavior_drivers,
            retrieved_chunks=retrieved_chunks,
        )
