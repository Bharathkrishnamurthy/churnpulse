import type { GroundingReport, RetentionPlaybook, RetrievedEvidence } from "./types";

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

/** Download the structured retention playbook (plus optional evidence & grounding) as JSON. */
export function downloadPlaybookJson(
  playbook: RetentionPlaybook,
  options?: { grounding?: GroundingReport | null; evidence?: RetrievedEvidence[] | null }
): void {
  const payload = {
    exported_at: new Date().toISOString(),
    playbook,
    ...(options?.grounding ? { grounding_report: options.grounding } : {}),
    ...(options?.evidence ? { evidence: options.evidence } : {}),
  };

  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: "application/json;charset=utf-8",
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${playbook.customer_id}_retention_playbook.json`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

/** Open a clean, print-ready HTML report (supports Browser Print -> Save as PDF). */
export function printPlaybookReport(
  playbook: RetentionPlaybook,
  grounding?: GroundingReport | null
): void {
  const win = window.open("", "_blank", "width=860,height=720");
  if (!win) {
    window.alert("Please allow pop-ups for localhost:5173 to open the printable report.");
    return;
  }

  const tierColor =
    playbook.risk_tier === "High"
      ? "#be123c"
      : playbook.risk_tier === "Medium"
      ? "#b45309"
      : "#0f766e";

  const driversHtml = playbook.key_risk_drivers
    .map((d) => `<li>${escapeHtml(d)}</li>`)
    .join("");

  const actionsHtml = playbook.actions
    .map(
      (a) => `
      <div class="action">
        <div class="action-head">
          <span class="priority">${escapeHtml(a.priority)}</span>
          <strong>${escapeHtml(a.action_title)}</strong>
          <span class="owner">Owner: ${escapeHtml(a.owner)}</span>
        </div>
        <p>${escapeHtml(a.description)}</p>
        ${a.citations
          .map(
            (c) =>
              `<blockquote><strong>[${escapeHtml(c.ticket_id)} · ${escapeHtml(
                c.category
              )}]</strong> “${escapeHtml(c.excerpt)}”</blockquote>`
          )
          .join("")}
      </div>`
    )
    .join("");

  const groundingLine = grounding
    ? `<span><strong>Grounding:</strong> ${(grounding.grounding_rate * 100).toFixed(0)}% (${grounding.grounded_actions}/${grounding.total_actions} actions cited)</span>`
    : "";

  const html = `<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>ChurnPulse Playbook — ${escapeHtml(playbook.customer_id)}</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; margin: 36px; line-height: 1.5; }
    header { display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 3px solid #0f766e; padding-bottom: 14px; margin-bottom: 20px; }
    h1 { margin: 0; font-size: 22px; color: #0f172a; }
    .sub { font-size: 12px; color: #475569; margin-top: 4px; }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; color: #fff; background: ${tierColor}; }
    .meta { display: flex; gap: 18px; font-size: 12px; color: #334155; margin-bottom: 18px; flex-wrap: wrap; }
    .box { background: #f0fdfa; border: 1px solid #99f6e4; border-radius: 8px; padding: 14px 16px; margin-bottom: 20px; }
    h2 { font-size: 13px; text-transform: uppercase; letter-spacing: 0.05em; color: #0f766e; margin: 18px 0 8px; }
    ul { margin: 8px 0 0; padding-left: 18px; font-size: 13px; }
    .action { border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px 14px; margin-bottom: 12px; break-inside: avoid; }
    .action-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; font-size: 14px; }
    .priority { background: #0f172a; color: #fff; font-size: 11px; font-weight: 700; padding: 2px 6px; border-radius: 4px; }
    .owner { margin-left: auto; font-size: 11px; background: #f1f5f9; padding: 2px 8px; border-radius: 999px; color: #334155; }
    .action p { margin: 4px 0 8px; font-size: 13px; color: #334155; }
    blockquote { margin: 6px 0 0; padding: 6px 10px; border-left: 3px solid #0f766e; background: #f8fafc; font-size: 12px; color: #334155; }
    pre { white-space: pre-wrap; font-family: inherit; font-size: 12.5px; background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px; }
    footer { margin-top: 24px; font-size: 11px; color: #64748b; border-top: 1px solid #e2e8f0; padding-top: 8px; }
    @media print { body { margin: 16px; } }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>ChurnPulse Retention Playbook — ${escapeHtml(playbook.customer_id)}</h1>
      <div class="sub">Generated ${escapeHtml(new Date().toLocaleString())} · Mode: ${escapeHtml(playbook.generator_mode)}</div>
    </div>
    <span class="badge">${escapeHtml(playbook.risk_tier)} Risk · ${(playbook.churn_probability * 100).toFixed(1)}%</span>
  </header>

  <div class="meta">
    <span><strong>Account:</strong> ${escapeHtml(playbook.customer_id)}</span>
    <span><strong>Churn Probability:</strong> ${(playbook.churn_probability * 100).toFixed(1)}%</span>
    ${groundingLine}
  </div>

  <div class="box">
    <h2 style="margin-top:0">Executive Summary</h2>
    <p style="margin:0;font-size:13.5px;">${escapeHtml(playbook.executive_summary)}</p>
    ${driversHtml ? `<ul>${driversHtml}</ul>` : ""}
  </div>

  <h2>Prioritized Retention Actions</h2>
  ${actionsHtml}

  <h2>Outreach Email Draft</h2>
  <pre>${escapeHtml(playbook.outreach_email_draft)}</pre>

  <footer>ChurnPulse — Hybrid LSTM Time-Series Forecasting &amp; PostgreSQL pgvector RAG Retention Engine</footer>
  <script>window.onload = () => { window.print(); };</script>
</body>
</html>`;

  win.document.open();
  win.document.write(html);
  win.document.close();
}
