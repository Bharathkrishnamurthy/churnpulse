"""Centralized configuration for ChurnPulse."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Environment-backed application settings."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = (
        "postgresql+psycopg://churnpulse:churnpulse_dev@localhost:5432/churnpulse"
    )

    # Model & embedding settings
    lstm_model_path: str = "artifacts/lstm_churn.pt"
    lstm_scaler_path: str = "artifacts/feature_scaler.joblib"
    lstm_seq_len: int = 30
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # Hybrid RAG
    rrf_k: int = 60
    rag_top_k: int = 5

    # Generative AI
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def resolved_model_path(self) -> Path:
        p = Path(self.lstm_model_path)
        return p if p.is_absolute() else BACKEND_DIR / p

    @property
    def resolved_scaler_path(self) -> Path:
        p = Path(self.lstm_scaler_path)
        return p if p.is_absolute() else BACKEND_DIR / p


@lru_cache
def get_settings() -> Settings:
    return Settings()
