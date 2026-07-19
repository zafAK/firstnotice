"""Database engine and ORM tables for the mock claims system.

Pydantic models from `claimvoice_shared` are the contract; these rows are just
storage. Nested structures (draft, vehicles, coverages) live in JSONB rather
than normalized tables — this is a mock CMS whose job is to be a *queryable
side-effect surface* for the eval harness, not a real policy admin system.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, String, create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from claimvoice_shared.settings import get_settings


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class PolicyRow(Base):
    __tablename__ = "policies"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    policy_number: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    holder_name: Mapped[str] = mapped_column(String(128), index=True)
    holder_dob: Mapped[str] = mapped_column(String(10), index=True)
    holder_zip: Mapped[str] = mapped_column(String(10), index=True)
    holder_phone: Mapped[str | None] = mapped_column(String(32), default=None)
    effective_date: Mapped[str] = mapped_column(String(10))
    expiration_date: Mapped[str] = mapped_column(String(10))
    vehicles: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    coverages: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    doc_ids: Mapped[list[str]] = mapped_column(JSONB, default=list)


class ClaimRow(Base):
    __tablename__ = "claims"

    claim_number: Mapped[str] = mapped_column(String(32), primary_key=True)
    policy_id: Mapped[str] = mapped_column(ForeignKey("policies.id"), index=True)
    status: Mapped[str] = mapped_column(String(16), default="filed", index=True)
    # `created_at` is indexed because the harness polls GET /claims?since=
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )
    draft: Mapped[dict[str, Any]] = mapped_column(JSONB)
    fraud_flag: Mapped[bool] = mapped_column(default=False, index=True)
    call_id: Mapped[str | None] = mapped_column(String(64), default=None, index=True)


class EscalationRow(Base):
    __tablename__ = "escalations"

    escalation_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, index=True
    )
    reason: Mapped[str] = mapped_column(String(32), index=True)
    summary: Mapped[dict[str, Any]] = mapped_column(JSONB)
    claim_number: Mapped[str | None] = mapped_column(String(32), default=None, index=True)
    call_id: Mapped[str | None] = mapped_column(String(64), default=None, index=True)


class CallRow(Base):
    """Every call, demo or simulated. Written post-redaction, always."""

    __tablename__ = "calls"

    call_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, index=True
    )
    mode: Mapped[str] = mapped_column(String(16), default="demo", index=True)
    agent_version: Mapped[str | None] = mapped_column(String(128), default=None, index=True)
    scenario_id: Mapped[str | None] = mapped_column(String(64), default=None, index=True)
    record: Mapped[dict[str, Any]] = mapped_column(JSONB)


_engine = None
_SessionFactory: sessionmaker[Any] | None = None


def get_engine() -> Any:
    """Lazily built so importing this module never opens a connection —
    unit tests must run with no database present."""
    global _engine
    if _engine is None:
        _engine = create_engine(get_settings().database_url, pool_pre_ping=True, future=True)
    return _engine


def get_session_factory() -> sessionmaker[Any]:
    global _SessionFactory
    if _SessionFactory is None:
        _SessionFactory = sessionmaker(bind=get_engine(), expire_on_commit=False, future=True)
    return _SessionFactory


def create_all() -> None:
    Base.metadata.create_all(get_engine())
