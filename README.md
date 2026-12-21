# ChurnPulse

**Hybrid LSTM Time-Series Forecasting & pgvector RAG Retention Engine**

ChurnPulse predicts account-level churn probability using a **2-layer PyTorch LSTM** over sliding-window behavioral logs, retrieves exact supporting customer complaints using **Hybrid RAG** (`PostgreSQL pgvector` HNSW cosine search + native `tsvector` GIN full-text search fused via **Reciprocal Rank Fusion**), and generates citation-backed retention playbooks via **Gemini API** (with a deterministic cited fallback when `GEMINI_API_KEY` is unset).

---

## Architecture

- **Database**: PostgreSQL 16 + `pgvector` (`backend/db/schema.sql`)
  - `customers`, `customer_events`, `support_tickets`, `ticket_chunks` (`VECTOR(384)` HNSW + `TSVECTOR` GIN), `churn_predictions`
- **ML Pipeline**: `backend/app/ml/` & `backend/scripts/train_lstm.py`
  - Sliding-window `(batch, 30, 5)` tensors, customer-level stratified split (zero leakage), `StandardScaler`, 2-layer `ChurnLSTM` (`hidden=64`, `dropout=0.3`, class-weighted `BCEWithLogitsLoss`)
- **Hybrid RAG & Playbook Engine**: `backend/app/rag/`
  - Paragraph-aware chunking + `all-MiniLM-L6-v2` (384-dim) embeddings
  - `pgvector` cosine + PostgreSQL FTS (with quoted hyphenated error codes/invoice IDs) fused via **RRF** (`k=60`)
  - Structured JSON playbooks via `google-genai` or deterministic cited fallback + `verify_playbook_grounding`
- **Backend API**: FastAPI (`backend/app/main.py`)
  - `GET /api/health`
  - `POST /api/ingest/events` (JSON or CSV)
  - `POST /api/ingest/tickets` (JSON or CSV — chunks, embeds & indexes into `pgvector`)
  - `GET /api/customers/{id}/predict`
  - `POST /api/customers/{id}/playbook`
  - `GET /api/customers`, `GET /api/customers/{id}`, `GET /api/metrics/overview`
- **Frontend UI**: React + Vite + Tailwind CSS + Recharts (`frontend/`)
  - Executive light theme matching the ChurnPulse proposal

---

## Quick Start (Docker Compose)

1. Start **Docker Desktop**.
2. Optionally add your `GEMINI_API_KEY` to `.env` (leave empty to use the deterministic citation-backed fallback).
3. Launch the full stack (uses pre-built `frontend/dist`; run `npm run build` in `frontend/` first if you modify UI code):

```bash
docker compose up --build
```

On first startup, `backend/scripts/bootstrap.py` automatically:
1. Waits for PostgreSQL + `pgvector`
2. Applies `schema.sql` & seeds the generated dataset (`300` customers, `18,000` events, `1,284` tickets)
3. Trains the 2-layer PyTorch LSTM (`artifacts/lstm_churn.pt`, `artifacts/lstm_metrics.json`)
4. Chunks & embeds all tickets into `pgvector` (`all-MiniLM-L6-v2`)
5. Pre-scores all accounts into `churn_predictions`

Open:
- **Dashboard**: http://localhost:5173
- **FastAPI OpenAPI Docs**: http://localhost:8000/docs

---

## Verification & Evaluation Commands (Inside Docker)

Run the full automated `pytest` suite (data, LSTM, Hybrid RAG, API routes):

```bash
docker compose exec backend pytest tests -v
```

Evaluate Hybrid RAG `Recall@K` (Dense vs FTS vs Hybrid RRF):

```bash
docker compose exec backend python scripts/eval_rag.py
```

Retrain LSTM with custom hyperparameters:

```bash
docker compose exec backend python scripts/train_lstm.py --epochs 45 --seq-len 30 --hidden-size 64
```

---

## Verified Project Status (~92% Complete — Core MVP 100% Working)

- **Tests**: `12/12` passing via `docker compose exec -T backend pytest tests -v` (`11.57s`)
- **2-Layer PyTorch LSTM (test set)**: `ROC-AUC: 0.9952` · `Recall: 1.0000` · `Precision: 0.6190` · `F1: 0.7647`
- **Hybrid RAG Benchmark (`eval_rag.py`)**:
  - Dense (`pgvector` cosine): `Recall@1 = 0.8235` · `Recall@3 = 0.8824` · `Recall@5 = 0.8824`
  - Full-Text (`tsvector` GIN): `Recall@1 = 0.7647` · `Recall@3 = 0.7451` · `Recall@5 = 0.7412`
  - **Hybrid RRF (Dense + FTS)**: **`Recall@1 = 0.8824`** · `Recall@3 = 0.8824` · `Recall@5 = 0.8824`
- **Playbook Grounding**: `3/3` actions verified (`grounding_rate: 1.0`, `invalid_citations: []`)
- **Note**: Default local ports in `.env` can be overridden via `POSTGRES_PORT` and `API_PORT` (e.g. `5434` / `8001`).

### Remaining Optional Polish
- Calibrate LSTM risk-tier thresholds (prior-odds / Platt scaling) so `Low` / `Medium` / `High` accounts are all populated.
- Set `GEMINI_API_KEY` in `.env` to switch from the deterministic citation-backed fallback to live Gemini playbooks.
- Future scope: webhook ingestion, Slack/email high-risk alerts, and playbook JSON/PDF export.
