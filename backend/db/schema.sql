-- ChurnPulse Unified Relational + Vector Schema (PostgreSQL + pgvector)
-- Stores sequential customer behavioral logs, support tickets, chunked
-- 384-dim embeddings (HNSW), full-text search vectors (GIN), and predictions.

CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Customers dimension table
CREATE TABLE IF NOT EXISTS customers (
    customer_id      VARCHAR(32) PRIMARY KEY,
    plan_tier        VARCHAR(32) NOT NULL CHECK (plan_tier IN ('Starter', 'Growth', 'Enterprise')),
    tenure_months    INTEGER     NOT NULL CHECK (tenure_months >= 0),
    monthly_revenue  NUMERIC(10, 2) NOT NULL CHECK (monthly_revenue >= 0)
);

-- 2. Sequential daily customer behavioral events (feeds LSTM sliding windows)
CREATE TABLE IF NOT EXISTS customer_events (
    id                BIGSERIAL PRIMARY KEY,
    customer_id       VARCHAR(32) NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    event_date        DATE        NOT NULL,
    logins            INTEGER     NOT NULL CHECK (logins >= 0),
    session_duration  DOUBLE PRECISION NOT NULL CHECK (session_duration >= 0),
    orders            INTEGER     NOT NULL CHECK (orders >= 0),
    cart_drops        INTEGER     NOT NULL CHECK (cart_drops >= 0),
    tickets_opened    INTEGER     NOT NULL CHECK (tickets_opened >= 0),
    CONSTRAINT uq_customer_event_date UNIQUE (customer_id, event_date)
);

CREATE INDEX IF NOT EXISTS idx_customer_events_lookup
    ON customer_events (customer_id, event_date DESC);

-- 3. Support tickets (raw feedback + optional ticket-level vector & FTS)
CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id    VARCHAR(32) PRIMARY KEY,
    customer_id  VARCHAR(32) NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    created_at   TIMESTAMPTZ NOT NULL,
    raw_text     TEXT        NOT NULL,
    category     VARCHAR(64) NOT NULL,
    embedding    VECTOR(384),
    search_tsv   TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(category, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(raw_text, '')), 'B')
    ) STORED
);

CREATE INDEX IF NOT EXISTS idx_support_tickets_customer_created
    ON support_tickets (customer_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_support_tickets_embedding_hnsw
    ON support_tickets USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_support_tickets_tsv_gin
    ON support_tickets USING gin (search_tsv);

-- 4. Ticket chunks (for long-ticket splitting & granular citation retrieval in Hybrid RAG)
CREATE TABLE IF NOT EXISTS ticket_chunks (
    id           BIGSERIAL PRIMARY KEY,
    ticket_id    VARCHAR(32) NOT NULL REFERENCES support_tickets(ticket_id) ON DELETE CASCADE,
    customer_id  VARCHAR(32) NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    chunk_index  INTEGER     NOT NULL CHECK (chunk_index >= 0),
    chunk_text   TEXT        NOT NULL,
    category     VARCHAR(64) NOT NULL,
    embedding    VECTOR(384) NOT NULL,
    search_tsv   TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(category, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(chunk_text, '')), 'B')
    ) STORED,
    CONSTRAINT uq_ticket_chunk UNIQUE (ticket_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_ticket_chunks_customer
    ON ticket_chunks (customer_id);

CREATE INDEX IF NOT EXISTS idx_ticket_chunks_embedding_hnsw
    ON ticket_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_ticket_chunks_tsv_gin
    ON ticket_chunks USING gin (search_tsv);

-- 5. Churn predictions & generated citation-backed retention playbooks
CREATE TABLE IF NOT EXISTS churn_predictions (
    id                 BIGSERIAL PRIMARY KEY,
    customer_id        VARCHAR(32) NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    predicted_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    churn_probability  DOUBLE PRECISION NOT NULL CHECK (churn_probability >= 0.0 AND churn_probability <= 1.0),
    risk_tier          VARCHAR(16) NOT NULL CHECK (risk_tier IN ('Low', 'Medium', 'High')),
    playbook_json      JSONB
);

CREATE INDEX IF NOT EXISTS idx_churn_predictions_customer_time
    ON churn_predictions (customer_id, predicted_at DESC);
