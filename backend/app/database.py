"""Database engine, session management, and pgvector readiness checks."""

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import BACKEND_DIR, get_settings

SCHEMA_SQL_PATH = BACKEND_DIR / "db" / "schema.sql"

_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_engine(
            settings.database_url,
            pool_pre_ping=True,
            future=True,
        )
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(
            bind=get_engine(),
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
    return _session_factory


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def init_schema(schema_path: Path = SCHEMA_SQL_PATH) -> None:
    """Apply schema.sql idempotently against the configured PostgreSQL database."""
    sql = schema_path.read_text(encoding="utf-8")
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text(sql))


def check_db_health() -> dict[str, object]:
    """Verify PostgreSQL connectivity and pgvector extension presence."""
    engine = get_engine()
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            ext_version = conn.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ).scalar()
        return {
            "connected": True,
            "pgvector_enabled": ext_version is not None,
            "pgvector_version": ext_version,
        }
    except Exception as exc:  # pragma: no cover - requires live DB failure
        return {
            "connected": False,
            "pgvector_enabled": False,
            "pgvector_version": None,
            "error": str(exc),
        }
