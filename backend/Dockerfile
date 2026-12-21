FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=5 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep image lean
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
ENV PIP_NO_CACHE_DIR=0
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade --timeout 30 --retries 5 pip
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --prefer-binary --timeout 30 --retries 10 --resume-retries 5 \
      "pydantic>=2.7.0" "pydantic-settings>=2.3.0" "python-dotenv>=1.0.1" \
      "sqlalchemy>=2.0.30" "psycopg[binary]>=3.2.0" "pgvector>=0.3.2" \
      "fastapi>=0.111.0" "uvicorn[standard]>=0.30.0" "python-multipart>=0.0.9" \
      "httpx>=0.27.0" "pytest>=8.2.0"
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --prefer-binary --timeout 30 --retries 10 --resume-retries 5 \
      "numpy>=1.26.4" "pandas>=2.2.2" "scikit-learn>=1.5.0" "joblib>=1.4.2"
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --prefer-binary --timeout 30 --retries 10 --resume-retries 5 \
      "sentence-transformers>=3.0.0" "google-genai>=1.0.0"

COPY . .

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --retries=5 \
    CMD curl -fsS http://localhost:8000/api/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
