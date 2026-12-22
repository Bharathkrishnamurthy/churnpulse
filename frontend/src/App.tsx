import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Copy,
  Database,
  DollarSign,
  Download,
  FileUp,
  Printer,
  RefreshCw,
  Search,
  ShieldCheck,
  Sparkles,
  Ticket,
  Users,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "./api";
import { IngestModal } from "./components/IngestModal";
import { downloadPlaybookJson, printPlaybookReport } from "./exportPlaybook";
import type {
  CustomerDetail,
  CustomerSummary,
  HealthStatus,
  PlaybookResponse,
  PortfolioOverview,
} from "./types";

function riskBadge(tier: string | null) {
  if (tier === "High")
    return "bg-rose-50 text-rose-700 border-rose-200";
  if (tier === "Medium")
    return "bg-amber-50 text-amber-700 border-amber-200";
  if (tier === "Low")
    return "bg-teal-50 text-teal-700 border-teal-200";
  return "bg-slate-100 text-slate-600 border-slate-200";
}

function priorityBadge(p: "P1" | "P2" | "P3") {
  if (p === "P1") return "bg-rose-600 text-white";
  if (p === "P2") return "bg-amber-500 text-white";
  return "bg-slate-600 text-white";
}

function formatMoney(v: number) {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(v);
}

export default function App() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [overview, setOverview] = useState<PortfolioOverview | null>(null);
  const [customers, setCustomers] = useState<CustomerSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<CustomerDetail | null>(null);
  const [playbookResult, setPlaybookResult] = useState<PlaybookResponse | null>(null);

  const [riskFilter, setRiskFilter] = useState<string>("");
  const [planFilter, setPlanFilter] = useState<string>("");
  const [search, setSearch] = useState<string>("");

  const [ragQuery, setRagQuery] = useState<string>("");
  const [ragMode, setRagMode] = useState<"hybrid" | "dense" | "fts">("hybrid");

  const [loadingInit, setLoadingInit] = useState(true);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [runningPredict, setRunningPredict] = useState(false);
  const [runningPlaybook, setRunningPlaybook] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [ingestOpen, setIngestOpen] = useState(false);
  const [copiedEmail, setCopiedEmail] = useState(false);

  const loadPortfolio = useCallback(async () => {
    try {
      const [h, ov, list] = await Promise.all([
        api.health(),
        api.overview(),
        api.listCustomers({
          risk_tier: riskFilter || undefined,
          plan_tier: planFilter || undefined,
          search: search || undefined,
          limit: 120,
        }),
      ]);
      setHealth(h);
      setOverview(ov);
      setCustomers(list.items);
      setErrorBanner(null);
      if (!selectedId && list.items.length > 0) {
        setSelectedId(list.items[0].customer_id);
      }
    } catch (err) {
      setErrorBanner(
        err instanceof Error
          ? err.message
          : "Unable to reach ChurnPulse FastAPI backend."
      );
    } finally {
      setLoadingInit(false);
    }
  }, [riskFilter, planFilter, search, selectedId]);

  useEffect(() => {
    void loadPortfolio();
  }, [loadPortfolio]);

  useEffect(() => {
    if (!selectedId) return;
    setLoadingDetail(true);
    setPlaybookResult(null);
    api
      .customerDetail(selectedId)
      .then((d) => setDetail(d))
      .catch((err) => setErrorBanner(err instanceof Error ? err.message : "Failed to load account."))
      .finally(() => setLoadingDetail(false));
  }, [selectedId]);

  const handleRunPredict = async () => {
    if (!selectedId) return;
    setRunningPredict(true);
    setErrorBanner(null);
    try {
      await api.predict(selectedId);
      const [updatedDetail] = await Promise.all([
        api.customerDetail(selectedId),
        loadPortfolio(),
      ]);
      setDetail(updatedDetail);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Prediction failed.");
    } finally {
      setRunningPredict(false);
    }
  };

  const handleGeneratePlaybook = async () => {
    if (!selectedId) return;
    setRunningPlaybook(true);
    setErrorBanner(null);
    try {
      const res = await api.generatePlaybook(selectedId, {
        query: ragQuery.trim() || undefined,
        top_k: 5,
        retrieval_mode: ragMode,
      });
      setPlaybookResult(res);
      const updatedDetail = await api.customerDetail(selectedId);
      setDetail(updatedDetail);
      void loadPortfolio();
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Playbook generation failed.");
    } finally {
      setRunningPlaybook(false);
    }
  };

  const activePlaybook = playbookResult?.playbook ?? detail?.playbook ?? null;
  const chartEvents = (detail?.events ?? []).slice(-30).map((e) => ({
    ...e,
    date: e.event_date.slice(5),
  }));

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Executive Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-navy-900 text-white shadow-sm">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-6 py-3.5">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-tealbrand-600 font-bold text-white shadow">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight">ChurnPulse</h1>
              <p className="text-xs text-slate-300">
                Hybrid LSTM Time-Series Forecasting &amp; pgvector RAG Retention Engine
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 text-xs">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-medium ${
                health?.database.pgvector_enabled
                  ? "border-teal-400/40 bg-teal-500/15 text-teal-200"
                  : "border-rose-400/40 bg-rose-500/15 text-rose-200"
              }`}
            >
              <Database className="h-3.5 w-3.5" />
              pgvector {health?.database.pgvector_version ?? "offline"}
            </span>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-medium ${
                health?.lstm_model_ready
                  ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-200"
                  : "border-amber-400/40 bg-amber-500/15 text-amber-200"
              }`}
            >
              <ShieldCheck className="h-3.5 w-3.5" />
              LSTM {health?.lstm_model_ready ? "ready" : "untrained"}
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-500/50 bg-slate-800 px-2.5 py-1 font-medium text-slate-200">
              <Sparkles className="h-3.5 w-3.5 text-teal-300" />
              {health?.gemini_configured ? "Gemini Live" : "Cited Fallback"}
            </span>
            <button
              onClick={() => setIngestOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-tealbrand-600 px-3 py-1.5 font-medium text-white transition hover:bg-tealbrand-700"
            >
              <FileUp className="h-3.5 w-3.5" />
              Ingest CSV
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1440px] space-y-5 px-6 py-5">
        {errorBanner && (
          <div className="flex items-center justify-between rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>{errorBanner}</span>
            </div>
            <button
              onClick={() => void loadPortfolio()}
              className="inline-flex items-center gap-1 rounded-md border border-rose-200 bg-white px-2.5 py-1 text-xs font-medium text-rose-700 hover:bg-rose-100"
            >
              <RefreshCw className="h-3 w-3" /> Retry
            </button>
          </div>
        )}

        {/* KPI Summary Row */}
        <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex items-center justify-between text-xs font-medium text-slate-500">
              <span>TOTAL ACCOUNTS</span>
              <Users className="h-4 w-4 text-slate-400" />
            </div>
            <div className="mt-2 text-2xl font-bold text-navy-900">
              {overview?.total_customers ?? "—"}
            </div>
            <p className="mt-1 text-xs text-slate-500">
              {overview?.total_tickets ?? 0} tickets · {overview?.total_chunks ?? 0} pgvector chunks
            </p>
          </div>

          <div className="rounded-xl border border-rose-200 bg-white p-4 shadow-sm">
            <div className="flex items-center justify-between text-xs font-medium text-rose-600">
              <span>HIGH-RISK ACCOUNTS</span>
              <AlertTriangle className="h-4 w-4 text-rose-500" />
            </div>
            <div className="mt-2 text-2xl font-bold text-rose-600">
              {overview?.high_risk_count ?? "—"}
            </div>
            <p className="mt-1 text-xs text-slate-500">
              {overview?.medium_risk_count ?? 0} medium · {overview?.low_risk_count ?? 0} low risk
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex items-center justify-between text-xs font-medium text-slate-500">
              <span>MRR AT HIGH RISK</span>
              <DollarSign className="h-4 w-4 text-amber-500" />
            </div>
            <div className="mt-2 text-2xl font-bold text-navy-900">
              {overview ? formatMoney(overview.mrr_at_risk) : "—"}
            </div>
            <p className="mt-1 text-xs text-slate-500">
              Avg churn prob: {overview ? `${(overview.avg_churn_probability * 100).toFixed(1)}%` : "—"}
            </p>
          </div>

          <div className="rounded-xl border border-teal-200 bg-white p-4 shadow-sm">
            <div className="flex items-center justify-between text-xs font-medium text-tealbrand-700">
              <span>LSTM TEST METRICS</span>
              <Activity className="h-4 w-4 text-tealbrand-600" />
            </div>
            {overview?.lstm_metrics?.test_metrics ? (
              <>
                <div className="mt-2 text-2xl font-bold text-tealbrand-700">
                  AUC {(overview.lstm_metrics.test_metrics.roc_auc * 100).toFixed(1)}%
                </div>
                <p className="mt-1 text-xs text-slate-600">
                  Recall {(overview.lstm_metrics.test_metrics.recall * 100).toFixed(1)}% · F1{" "}
                  {(overview.lstm_metrics.test_metrics.f1_score * 100).toFixed(1)}% · Prec{" "}
                  {(overview.lstm_metrics.test_metrics.precision * 100).toFixed(1)}%
                </p>
              </>
            ) : (
              <>
                <div className="mt-2 text-lg font-semibold text-slate-400">Pending Training</div>
                <p className="mt-1 text-xs text-slate-500">Run bootstrap or train_lstm.py</p>
              </>
            )}
          </div>
        </section>

        {/* Main Two-Pane Workspace */}
        <section className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* Left Pane: Portfolio Breakdown + Customer Directory */}
          <div className="space-y-4 lg:col-span-4">
            {overview && overview.scored_customers > 0 && (
              <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                <h2 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                  Portfolio Risk Distribution
                </h2>
                <div className="h-36">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        data={overview.risk_distribution}
                        dataKey="count"
                        nameKey="name"
                        cx="50%"
                        cy="50%"
                        innerRadius={34}
                        outerRadius={54}
                        paddingAngle={3}
                      >
                        {overview.risk_distribution.map((entry) => (
                          <Cell key={entry.name} fill={entry.color} />
                        ))}
                      </Pie>
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            <div className="rounded-xl border border-slate-200 bg-white shadow-sm">
              <div className="space-y-2.5 border-b border-slate-200 p-4">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-navy-900">Accounts Directory</h2>
                  <span className="text-xs text-slate-500">{customers.length} shown</span>
                </div>
                <div className="relative">
                  <Search className="absolute left-2.5 top-2.5 h-3.5 w-3.5 text-slate-400" />
                  <input
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    placeholder="Search account ID (e.g. CUST-0012)"
                    className="w-full rounded-lg border border-slate-200 py-1.5 pl-8 pr-3 text-xs focus:border-tealbrand-600 focus:outline-none"
                  />
                </div>
                <div className="flex gap-2">
                  <select
                    value={riskFilter}
                    onChange={(e) => setRiskFilter(e.target.value)}
                    className="flex-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs focus:border-tealbrand-600 focus:outline-none"
                  >
                    <option value="">All Risk Tiers</option>
                    <option value="High">High Risk</option>
                    <option value="Medium">Medium Risk</option>
                    <option value="Low">Low Risk</option>
                  </select>
                  <select
                    value={planFilter}
                    onChange={(e) => setPlanFilter(e.target.value)}
                    className="flex-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs focus:border-tealbrand-600 focus:outline-none"
                  >
                    <option value="">All Plans</option>
                    <option value="Enterprise">Enterprise</option>
                    <option value="Growth">Growth</option>
                    <option value="Starter">Starter</option>
                  </select>
                </div>
              </div>

              <div className="max-h-[540px] divide-y divide-slate-100 overflow-y-auto">
                {loadingInit && customers.length === 0 ? (
                  <p className="p-6 text-center text-xs text-slate-500">Loading accounts...</p>
                ) : customers.length === 0 ? (
                  <p className="p-6 text-center text-xs text-slate-500">
                    No matching accounts found.
                  </p>
                ) : (
                  customers.map((c) => {
                    const active = c.customer_id === selectedId;
                    const probPct = c.churn_probability != null ? c.churn_probability * 100 : null;
                    return (
                      <button
                        key={c.customer_id}
                        onClick={() => setSelectedId(c.customer_id)}
                        className={`w-full px-4 py-3 text-left transition ${
                          active
                            ? "border-l-4 border-l-tealbrand-600 bg-tealbrand-50/70"
                            : "hover:bg-slate-50"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono text-xs font-semibold text-navy-900">
                            {c.customer_id}
                          </span>
                          <span
                            className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${riskBadge(
                              c.risk_tier
                            )}`}
                          >
                            {c.risk_tier ?? "Unscored"}
                          </span>
                        </div>
                        <div className="mt-1 flex items-center justify-between text-xs text-slate-500">
                          <span>
                            {c.plan_tier} · {formatMoney(c.monthly_revenue)}/mo
                          </span>
                          <span className="inline-flex items-center gap-1">
                            <Ticket className="h-3 w-3" /> {c.ticket_count}
                          </span>
                        </div>
                        {probPct != null && (
                          <div className="mt-2 flex items-center gap-2">
                            <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-200">
                              <div
                                className={`h-full rounded-full ${
                                  c.risk_tier === "High"
                                    ? "bg-rose-500"
                                    : c.risk_tier === "Medium"
                                    ? "bg-amber-500"
                                    : "bg-tealbrand-600"
                                }`}
                                style={{ width: `${Math.min(100, Math.max(0, probPct))}%` }}
                              />
                            </div>
                            <span className="w-11 text-right text-[11px] font-semibold text-slate-700">
                              {probPct.toFixed(1)}%
                            </span>
                          </div>
                        )}
                      </button>
                    );
                  })
                )}
              </div>
            </div>
          </div>

          {/* Right Pane: Selected Account Deep Dive */}
          <div className="space-y-5 lg:col-span-8">
            {!detail || loadingDetail ? (
              <div className="flex h-64 items-center justify-center rounded-xl border border-slate-200 bg-white text-sm text-slate-500 shadow-sm">
                {loadingDetail ? "Loading account telemetry..." : "Select an account to inspect churn risk & RAG playbook."}
              </div>
            ) : (
              <>
                {/* Account Header Card */}
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                  <div className="flex flex-wrap items-start justify-between gap-4">
                    <div>
                      <div className="flex items-center gap-2.5">
                        <h2 className="font-mono text-xl font-bold text-navy-900">
                          {detail.customer_id}
                        </h2>
                        <span
                          className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${riskBadge(
                            detail.risk_tier
                          )}`}
                        >
                          {detail.risk_tier ?? "Unscored"} Risk
                        </span>
                      </div>
                      <p className="mt-1 text-xs text-slate-500">
                        {detail.plan_tier} plan · Tenure {detail.tenure_months} months · MRR{" "}
                        {formatMoney(detail.monthly_revenue)} · {detail.tickets.length} support tickets
                      </p>
                    </div>

                    <div className="flex flex-wrap items-center gap-2.5">
                      {detail.churn_probability != null && (
                        <div className="mr-2 text-right">
                          <div className="text-[11px] font-medium uppercase text-slate-400">
                            LSTM Churn Prob
                          </div>
                          <div className="text-2xl font-bold text-navy-900">
                            {(detail.churn_probability * 100).toFixed(1)}%
                          </div>
                        </div>
                      )}
                      <button
                        onClick={handleRunPredict}
                        disabled={runningPredict}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-navy-900 transition hover:bg-slate-50 disabled:opacity-50"
                      >
                        <RefreshCw className={`h-3.5 w-3.5 ${runningPredict ? "animate-spin" : ""}`} />
                        {runningPredict ? "Scoring..." : "Run LSTM Predict"}
                      </button>
                    </div>
                  </div>

                  {/* Behavior Driver Strip */}
                  {Object.keys(detail.behavior_drivers).length > 0 && (
                    <div className="mt-4 grid grid-cols-2 gap-2.5 border-t border-slate-100 pt-4 sm:grid-cols-5">
                      {(
                        [
                          ["logins", "Logins", true],
                          ["session_duration", "Session (m)", true],
                          ["orders", "Orders", true],
                          ["cart_drops", "Cart Drops", false],
                          ["tickets_opened", "Tickets", false],
                        ] as const
                      ).map(([key, label, goodPositive]) => {
                        const d = detail.behavior_drivers[key];
                        if (!d) return null;
                        const isBad = goodPositive ? d.pct_change < -15 : d.pct_change > 25;
                        const isGood = goodPositive ? d.pct_change > 10 : d.pct_change < -10;
                        return (
                          <div
                            key={key}
                            className="rounded-lg border border-slate-100 bg-slate-50 px-3 py-2"
                          >
                            <div className="text-[11px] text-slate-500">{label} (7d)</div>
                            <div className="mt-0.5 flex items-baseline justify-between">
                              <span className="text-sm font-bold text-navy-900">
                                {d.recent_7d_avg}
                              </span>
                              <span
                                className={`text-[11px] font-semibold ${
                                  isBad
                                    ? "text-rose-600"
                                    : isGood
                                    ? "text-tealbrand-700"
                                    : "text-slate-500"
                                }`}
                              >
                                {d.pct_change > 0 ? "+" : ""}
                                {d.pct_change}%
                              </span>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>

                {/* Recharts Behavioral Curves */}
                <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
                  <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                    <h3 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">
                      30-Day Engagement Window (Logins &amp; Session)
                    </h3>
                    <div className="h-52">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={chartEvents}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                          <XAxis dataKey="date" tick={{ fontSize: 10 }} />
                          <YAxis tick={{ fontSize: 10 }} />
                          <Tooltip />
                          <Legend wrapperStyle={{ fontSize: "11px" }} />
                          <Line
                            type="monotone"
                            dataKey="logins"
                            name="Logins"
                            stroke="#0f172a"
                            strokeWidth={2}
                            dot={false}
                          />
                          <Line
                            type="monotone"
                            dataKey="session_duration"
                            name="Session (min)"
                            stroke="#0f766e"
                            strokeWidth={2}
                            dot={false}
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                    <h3 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">
                      30-Day Friction Signals (Orders vs Cart Drops &amp; Tickets)
                    </h3>
                    <div className="h-52">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={chartEvents}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                          <XAxis dataKey="date" tick={{ fontSize: 10 }} />
                          <YAxis tick={{ fontSize: 10 }} />
                          <Tooltip />
                          <Legend wrapperStyle={{ fontSize: "11px" }} />
                          <Bar dataKey="orders" name="Orders" fill="#0d9488" radius={[2, 2, 0, 0]} />
                          <Bar
                            dataKey="cart_drops"
                            name="Cart Drops"
                            fill="#e11d48"
                            radius={[2, 2, 0, 0]}
                          />
                          <Bar
                            dataKey="tickets_opened"
                            name="Tickets"
                            fill="#d97706"
                            radius={[2, 2, 0, 0]}
                          />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>

                {/* Hybrid RAG Query & Playbook Generator */}
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-semibold text-navy-900">
                        Hybrid RAG &amp; Citation-Backed Retention Playbook
                      </h3>
                      <p className="text-xs text-slate-500">
                        Fuses pgvector cosine similarity with PostgreSQL full-text search via Reciprocal Rank Fusion (RRF).
                      </p>
                    </div>
                    {playbookResult && (
                      <span className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-1 text-xs font-semibold text-emerald-700">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        {(playbookResult.grounding_report.grounding_rate * 100).toFixed(0)}% Cited &amp; Grounded
                      </span>
                    )}
                  </div>

                  <div className="mt-4 flex flex-wrap gap-2">
                    <input
                      value={ragQuery}
                      onChange={(e) => setRagQuery(e.target.value)}
                      placeholder="Optional focus query (e.g. ERR-5042, INV-2026-, competitor renewal)"
                      className="min-w-[240px] flex-1 rounded-lg border border-slate-200 px-3 py-2 text-xs focus:border-tealbrand-600 focus:outline-none"
                    />
                    <select
                      value={ragMode}
                      onChange={(e) => setRagMode(e.target.value as "hybrid" | "dense" | "fts")}
                      className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700"
                    >
                      <option value="hybrid">Hybrid RRF (Dense + FTS)</option>
                      <option value="dense">Dense Vector Only</option>
                      <option value="fts">Full-Text (BM25/FTS) Only</option>
                    </select>
                    <button
                      onClick={handleGeneratePlaybook}
                      disabled={runningPlaybook}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-tealbrand-700 px-4 py-2 text-xs font-semibold text-white transition hover:bg-tealbrand-600 disabled:opacity-50"
                    >
                      <Sparkles className="h-3.5 w-3.5" />
                      {runningPlaybook ? "Retrieving & Generating..." : "Generate Cited Playbook"}
                    </button>
                  </div>

                  {/* Active Playbook View */}
                  {activePlaybook ? (
                    <div className="mt-5 space-y-4">
                      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2">
                        <span className="text-xs font-medium text-slate-600">
                          Save or share this retention plan
                        </span>
                        <div className="flex flex-wrap gap-2">
                          <button
                            onClick={() =>
                              downloadPlaybookJson(activePlaybook, {
                                grounding: playbookResult?.grounding_report ?? null,
                                evidence: playbookResult?.evidence ?? null,
                              })
                            }
                            className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-navy-900 transition hover:bg-slate-100"
                          >
                            <Download className="h-3.5 w-3.5 text-tealbrand-700" />
                            Save JSON
                          </button>
                          <button
                            onClick={() =>
                              printPlaybookReport(
                                activePlaybook,
                                playbookResult?.grounding_report ?? null
                              )
                            }
                            className="inline-flex items-center gap-1.5 rounded-md bg-navy-900 px-2.5 py-1 text-xs font-medium text-white transition hover:bg-navy-800"
                          >
                            <Printer className="h-3.5 w-3.5" />
                            Print / Save PDF
                          </button>
                        </div>
                      </div>

                      <div className="rounded-lg border border-teal-100 bg-tealbrand-50/70 p-4">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[11px] font-semibold uppercase tracking-wide text-tealbrand-700">
                            Executive Summary
                          </span>
                          <span className="rounded bg-white px-2 py-0.5 text-[10px] font-medium text-slate-500 border border-slate-200">
                            {activePlaybook.generator_mode === "gemini"
                              ? "Gemini Structured JSON"
                              : "Deterministic Grounded Fallback"}
                          </span>
                        </div>
                        <p className="mt-1.5 text-sm leading-relaxed text-navy-900">
                          {activePlaybook.executive_summary}
                        </p>
                        {activePlaybook.key_risk_drivers.length > 0 && (
                          <ul className="mt-2.5 space-y-1 text-xs text-slate-700">
                            {activePlaybook.key_risk_drivers.map((drv, i) => (
                              <li key={i}>• {drv}</li>
                            ))}
                          </ul>
                        )}
                      </div>

                      <div className="space-y-3">
                        <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                          Prioritized Retention Actions
                        </h4>
                        {activePlaybook.actions.map((act, idx) => (
                          <div
                            key={idx}
                            className="rounded-lg border border-slate-200 bg-white p-3.5"
                          >
                            <div className="flex flex-wrap items-center gap-2">
                              <span
                                className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${priorityBadge(
                                  act.priority
                                )}`}
                              >
                                {act.priority}
                              </span>
                              <span className="text-sm font-semibold text-navy-900">
                                {act.action_title}
                              </span>
                              <span className="ml-auto rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-medium text-slate-600">
                                Owner: {act.owner}
                              </span>
                            </div>
                            <p className="mt-1.5 text-xs text-slate-600">{act.description}</p>
                            <div className="mt-2.5 space-y-1.5">
                              {act.citations.map((cit, ci) => (
                                <blockquote
                                  key={ci}
                                  className="rounded border-l-2 border-tealbrand-600 bg-slate-50 px-3 py-1.5 text-xs text-slate-700"
                                >
                                  <span className="font-mono font-semibold text-tealbrand-700">
                                    [{cit.ticket_id} · {cit.category}]
                                  </span>{" "}
                                  “{cit.excerpt}”
                                </blockquote>
                              ))}
                            </div>
                          </div>
                        ))}
                      </div>

                      {/* Outreach Draft */}
                      <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
                        <div className="mb-2 flex items-center justify-between">
                          <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                            Outreach Email Draft
                          </h4>
                          <button
                            onClick={() => {
                              void navigator.clipboard.writeText(activePlaybook.outreach_email_draft);
                              setCopiedEmail(true);
                              setTimeout(() => setCopiedEmail(false), 1800);
                            }}
                            className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100"
                          >
                            <Copy className="h-3 w-3" />
                            {copiedEmail ? "Copied!" : "Copy"}
                          </button>
                        </div>
                        <pre className="whitespace-pre-wrap font-sans text-xs leading-relaxed text-slate-700">
                          {activePlaybook.outreach_email_draft}
                        </pre>
                      </div>
                    </div>
                  ) : (
                    <div className="mt-4 rounded-lg border border-dashed border-slate-300 bg-slate-50 p-6 text-center text-xs text-slate-500">
                      Click <strong>Generate Cited Playbook</strong> to retrieve matching ticket chunks from PostgreSQL <code className="font-mono">pgvector</code> and synthesize grounded actions.
                    </div>
                  )}

                  {/* Retrieved Chunks Inspection Table */}
                  {playbookResult && playbookResult.evidence.length > 0 && (
                    <div className="mt-5 border-t border-slate-200 pt-4">
                      <h4 className="mb-2.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
                        Retrieved Evidence Chunks ({playbookResult.retrieval_mode.toUpperCase()} · RRF Fusion)
                      </h4>
                      <div className="space-y-2">
                        {playbookResult.evidence.map((ev) => (
                          <div
                            key={ev.chunk_id}
                            className="rounded-lg border border-slate-200 bg-slate-50/60 p-3 text-xs"
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="font-mono font-semibold text-navy-900">
                                {ev.ticket_id} <span className="text-slate-400">#{ev.chunk_index}</span> ·{" "}
                                <span className="font-sans font-medium text-tealbrand-700">
                                  {ev.category}
                                </span>
                              </span>
                              <div className="flex gap-1.5 font-mono text-[10px]">
                                <span className="rounded bg-white px-1.5 py-0.5 border border-slate-200">
                                  dense #{ev.dense_rank ?? "—"} ({ev.dense_score ?? "—"})
                                </span>
                                <span className="rounded bg-white px-1.5 py-0.5 border border-slate-200">
                                  fts #{ev.fts_rank ?? "—"} ({ev.fts_score ?? "—"})
                                </span>
                                <span className="rounded bg-tealbrand-700 px-1.5 py-0.5 font-semibold text-white">
                                  RRF {ev.rrf_score.toFixed(4)}
                                </span>
                              </div>
                            </div>
                            <p className="mt-1.5 text-slate-700">{ev.chunk_text}</p>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                {/* Recent Support Tickets */}
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                  <h3 className="mb-3 text-sm font-semibold text-navy-900">
                    All Support Tickets ({detail.tickets.length})
                  </h3>
                  <div className="max-h-72 space-y-2.5 overflow-y-auto pr-1">
                    {detail.tickets.map((t) => (
                      <div key={t.ticket_id} className="rounded-lg border border-slate-200 p-3 text-xs">
                        <div className="flex items-center justify-between">
                          <span className="font-mono font-semibold text-navy-900">{t.ticket_id}</span>
                          <span className="text-slate-500">
                            {t.category} · {t.created_at.slice(0, 10)}
                          </span>
                        </div>
                        <p className="mt-1.5 whitespace-pre-wrap text-slate-700">{t.raw_text}</p>
                      </div>
                    ))}
                  </div>
                </div>
              </>
            )}
          </div>
        </section>
      </main>

      <IngestModal
        open={ingestOpen}
        onClose={() => setIngestOpen(false)}
        onSuccess={() => {
          void loadPortfolio();
          if (selectedId) {
            api.customerDetail(selectedId).then(setDetail).catch(() => {});
          }
        }}
      />
    </div>
  );
}
