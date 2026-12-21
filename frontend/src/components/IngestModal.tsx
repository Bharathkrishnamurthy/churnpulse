import { useState } from "react";
import { FileUp, X, CheckCircle2, AlertCircle } from "lucide-react";
import { api } from "../api";

interface IngestModalProps {
  open: boolean;
  onClose: () => void;
  onSuccess: () => void;
}

export function IngestModal({ open, onClose, onSuccess }: IngestModalProps) {
  const [target, setTarget] = useState<"events" | "tickets">("events");
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  const handleSubmit = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      if (target === "events") {
        const res = await api.ingestEventsCsv(file);
        setResult(`Ingested ${res.rows_ingested} event rows across ${res.customers_affected} customers.`);
      } else {
        const res = await api.ingestTicketsCsv(file);
        setResult(`Indexed ${res.tickets_ingested} tickets into ${res.chunks_indexed} pgvector chunks.`);
      }
      onSuccess();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-sm">
      <div className="w-full max-w-lg rounded-xl border border-slate-200 bg-white shadow-xl">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
          <div>
            <h2 className="text-base font-semibold text-navy-900">Ingest CSV Data</h2>
            <p className="text-xs text-slate-500">
              Upload behavioral event logs or support tickets to embed into pgvector.
            </p>
          </div>
          <button
            onClick={onClose}
            className="rounded-md p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-4 p-5">
          <div className="flex rounded-lg border border-slate-200 bg-slate-50 p-1">
            <button
              onClick={() => {
                setTarget("events");
                setResult(null);
                setError(null);
              }}
              className={`flex-1 rounded-md px-3 py-1.5 text-sm font-medium transition ${
                target === "events"
                  ? "bg-white text-navy-900 shadow-sm"
                  : "text-slate-500 hover:text-slate-700"
              }`}
            >
              Behavioral Events CSV
            </button>
            <button
              onClick={() => {
                setTarget("tickets");
                setResult(null);
                setError(null);
              }}
              className={`flex-1 rounded-md px-3 py-1.5 text-sm font-medium transition ${
                target === "tickets"
                  ? "bg-white text-navy-900 shadow-sm"
                  : "text-slate-500 hover:text-slate-700"
              }`}
            >
              Support Tickets CSV
            </button>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-600">
            {target === "events" ? (
              <span>
                Required columns:{" "}
                <code className="font-mono text-navy-900">
                  customer_id, event_date, logins, session_duration, orders, cart_drops, tickets_opened
                </code>
              </span>
            ) : (
              <span>
                Required columns:{" "}
                <code className="font-mono text-navy-900">
                  ticket_id, customer_id, raw_text, category
                </code>{" "}
                (optional <code className="font-mono text-navy-900">created_at</code>). Automatically chunked &amp; embedded with{" "}
                <code className="font-mono">all-MiniLM-L6-v2</code>.
              </span>
            )}
          </div>

          <label className="flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed border-slate-300 bg-white px-4 py-8 text-center transition hover:border-tealbrand-600 hover:bg-tealbrand-50/40">
            <FileUp className="mb-2 h-6 w-6 text-tealbrand-700" />
            <span className="text-sm font-medium text-slate-700">
              {file ? file.name : "Choose a CSV file to upload"}
            </span>
            <span className="mt-1 text-xs text-slate-400">
              Customers must already exist in PostgreSQL.
            </span>
            <input
              type="file"
              accept=".csv,text/csv"
              className="hidden"
              onChange={(e) => {
                setFile(e.target.files?.[0] ?? null);
                setResult(null);
                setError(null);
              }}
            />
          </label>

          {result && (
            <div className="flex items-start gap-2 rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-xs text-emerald-800">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{result}</span>
            </div>
          )}

          {error && (
            <div className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}
        </div>

        <div className="flex justify-end gap-2 border-t border-slate-200 bg-slate-50 px-5 py-3">
          <button
            onClick={onClose}
            className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-100"
          >
            Close
          </button>
          <button
            onClick={handleSubmit}
            disabled={!file || loading}
            className="rounded-lg bg-tealbrand-700 px-4 py-2 text-sm font-medium text-white hover:bg-tealbrand-600 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? "Uploading..." : "Upload & Process"}
          </button>
        </div>
      </div>
    </div>
  );
}
