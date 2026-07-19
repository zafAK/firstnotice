"""Row ↔ Pydantic conversion and the queries the API and harness rely on.

Kept separate from `api.py` so the eval harness's state checks can import these
functions and talk to the database directly when it is running in-process,
without standing up HTTP.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import Sequence, func, select
from sqlalchemy.orm import Session

from claimvoice_claims.db import CallRow, ClaimRow, EscalationRow, PolicyRow
from claimvoice_shared.enums import ClaimStatus
from claimvoice_shared.models import (
    CallRecord,
    ClaimDraft,
    ClaimRecord,
    Coverage,
    EscalationRecord,
    HandoffSummary,
    Policy,
    Policyholder,
    Vehicle,
)

#: Claim numbers come from a database sequence rather than `count(*) + 1`:
#: concurrent eval runs file claims in parallel and a count-based scheme hands
#: two of them the same number.
claim_number_seq = Sequence("claim_number_seq", start=1000, metadata=ClaimRow.metadata)
escalation_id_seq = Sequence("escalation_id_seq", start=1000, metadata=EscalationRow.metadata)


# --------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------


def policy_row_to_model(row: PolicyRow) -> Policy:
    return Policy(
        id=row.id,
        policy_number=row.policy_number,
        holder=Policyholder(
            name=row.holder_name,
            dob=row.holder_dob,
            zip_code=row.holder_zip,
            phone=row.holder_phone,
        ),
        vehicles=[Vehicle.model_validate(v) for v in row.vehicles],
        coverages=[Coverage.model_validate(c) for c in row.coverages],
        doc_ids=list(row.doc_ids),
        effective_date=row.effective_date,
        expiration_date=row.expiration_date,
    )


def policy_model_to_row(policy: Policy) -> PolicyRow:
    return PolicyRow(
        id=policy.id,
        policy_number=policy.policy_number,
        holder_name=policy.holder.name,
        holder_dob=policy.holder.dob,
        holder_zip=policy.holder.zip_code,
        holder_phone=policy.holder.phone,
        effective_date=policy.effective_date,
        expiration_date=policy.expiration_date,
        vehicles=[v.model_dump(mode="json") for v in policy.vehicles],
        coverages=[c.model_dump(mode="json") for c in policy.coverages],
        doc_ids=list(policy.doc_ids),
    )


def get_policy(session: Session, policy_id: str) -> Policy | None:
    row = session.get(PolicyRow, policy_id)
    return policy_row_to_model(row) if row else None


def lookup_by_policy_number(session: Session, policy_number: str) -> Policy | None:
    """Exact match on the normalized policy number.

    Normalization (upper-case, strip spaces) matters because a caller reading a
    number aloud produces "mm 2024 0001" through STT far more often than the
    hyphenated form printed on their card.
    """
    normalized = normalize_policy_number(policy_number)
    row = session.scalar(select(PolicyRow).where(PolicyRow.policy_number == normalized))
    return policy_row_to_model(row) if row else None


def normalize_policy_number(raw: str) -> str:
    """`mm 2024 1` / `MM20240001` / `mm-2024-0001` → `MM-2024-0001`.

    Returns the input upper-cased and stripped if it does not fit the expected
    shape, so an unrecognizable number produces a clean "not found" rather than
    a crash.
    """
    compact = "".join(ch for ch in raw.upper() if ch.isalnum())
    if len(compact) >= 6 and compact[:2].isalpha() and compact[2:].isdigit():
        prefix, digits = compact[:2], compact[2:]
        if len(digits) <= 8:
            digits = digits[:4].ljust(4, "0") + digits[4:].rjust(4, "0")
            return f"{prefix}-{digits[:4]}-{digits[4:]}"
    return raw.strip().upper()


def lookup_by_identity(session: Session, name: str, dob: str, zip_code: str) -> Policy | None:
    """Fallback lookup when the caller cannot find their policy number.

    Name matching is case-insensitive but otherwise exact; DOB and ZIP must
    match. Fuzzy name matching is deliberately deferred to Phase 2 (pg_trgm is
    already enabled) — guessing at identity is how you file a claim on the
    wrong person's policy.
    """
    row = session.scalar(
        select(PolicyRow).where(
            func.lower(PolicyRow.holder_name) == name.strip().lower(),
            PolicyRow.holder_dob == dob.strip(),
            PolicyRow.holder_zip == zip_code.strip(),
        )
    )
    return policy_row_to_model(row) if row else None


def upsert_policy(session: Session, policy: Policy) -> None:
    existing = session.get(PolicyRow, policy.id)
    if existing is None:
        session.add(policy_model_to_row(policy))
        return
    fresh = policy_model_to_row(policy)
    for column in PolicyRow.__table__.columns:
        setattr(existing, column.key, getattr(fresh, column.key))


# --------------------------------------------------------------------------
# Claims
# --------------------------------------------------------------------------


def claim_row_to_model(row: ClaimRow) -> ClaimRecord:
    return ClaimRecord(
        claim_number=row.claim_number,
        policy_id=row.policy_id,
        status=ClaimStatus(row.status),
        created_at=row.created_at,
        updated_at=row.updated_at,
        draft=ClaimDraft.model_validate(row.draft),
        fraud_flag=row.fraud_flag,
        call_id=row.call_id,
    )


def next_claim_number(session: Session) -> str:
    value = session.scalar(claim_number_seq)
    return f"CLM-{datetime.now().year}-{int(value or 0):06d}"


def create_claim(
    session: Session,
    *,
    policy_id: str,
    draft: ClaimDraft,
    call_id: str | None = None,
    status: ClaimStatus = ClaimStatus.FILED,
) -> ClaimRecord:
    claim_number = next_claim_number(session)
    row = ClaimRow(
        claim_number=claim_number,
        policy_id=policy_id,
        status=status.value,
        draft=draft.model_dump(mode="json"),
        # A fraud signal on the draft sets the flag for an adjuster. It never
        # blocks the claim and is never mentioned to the caller (PLAN.md §2).
        fraud_flag=bool(draft.fraud_flags),
        call_id=call_id,
    )
    session.add(row)
    session.flush()
    return claim_row_to_model(row)


def get_claim(session: Session, claim_number: str) -> ClaimRecord | None:
    row = session.get(ClaimRow, claim_number)
    return claim_row_to_model(row) if row else None


def update_claim(
    session: Session,
    claim_number: str,
    *,
    draft: ClaimDraft | None = None,
    status: ClaimStatus | None = None,
    fraud_flag: bool | None = None,
) -> ClaimRecord | None:
    row = session.get(ClaimRow, claim_number)
    if row is None:
        return None
    if draft is not None:
        row.draft = draft.model_dump(mode="json")
        # Recompute rather than trusting a caller-supplied flag: the signal is
        # derived from the draft, so the two cannot be allowed to disagree.
        row.fraud_flag = bool(draft.fraud_flags)
    if status is not None:
        row.status = status.value
    if fraud_flag is not None:
        row.fraud_flag = fraud_flag
    session.flush()
    return claim_row_to_model(row)


def list_claims(
    session: Session,
    *,
    since: datetime | None = None,
    policy_id: str | None = None,
    call_id: str | None = None,
    limit: int = 200,
) -> list[ClaimRecord]:
    """Used by the harness's layer-1 state checks: "did this run actually file
    a claim, and does it match ground truth?"."""
    stmt = select(ClaimRow).order_by(ClaimRow.created_at.desc()).limit(limit)
    if since is not None:
        stmt = stmt.where(ClaimRow.created_at >= since)
    if policy_id is not None:
        stmt = stmt.where(ClaimRow.policy_id == policy_id)
    if call_id is not None:
        stmt = stmt.where(ClaimRow.call_id == call_id)
    return [claim_row_to_model(r) for r in session.scalars(stmt)]


# --------------------------------------------------------------------------
# Escalations
# --------------------------------------------------------------------------


def create_escalation(
    session: Session,
    *,
    summary: HandoffSummary,
    claim_number: str | None = None,
    call_id: str | None = None,
) -> EscalationRecord:
    value = session.scalar(escalation_id_seq)
    escalation_id = f"ESC-{int(value or 0):06d}"
    row = EscalationRow(
        escalation_id=escalation_id,
        reason=summary.reason.value,
        summary=summary.model_dump(mode="json"),
        claim_number=claim_number,
        call_id=call_id,
    )
    session.add(row)
    session.flush()
    return escalation_row_to_model(row)


def escalation_row_to_model(row: EscalationRow) -> EscalationRecord:
    return EscalationRecord(
        escalation_id=row.escalation_id,
        created_at=row.created_at,
        summary=HandoffSummary.model_validate(row.summary),
        claim_number=row.claim_number,
        call_id=row.call_id,
    )


def list_escalations(
    session: Session,
    *,
    since: datetime | None = None,
    call_id: str | None = None,
    limit: int = 200,
) -> list[EscalationRecord]:
    stmt = select(EscalationRow).order_by(EscalationRow.created_at.desc()).limit(limit)
    if since is not None:
        stmt = stmt.where(EscalationRow.created_at >= since)
    if call_id is not None:
        stmt = stmt.where(EscalationRow.call_id == call_id)
    return [escalation_row_to_model(r) for r in session.scalars(stmt)]


# --------------------------------------------------------------------------
# Calls
# --------------------------------------------------------------------------
#
# One `calls` table holds every call, demo or simulated (PLAN.md §4.5). The
# eval harness and the demo UI both read it, which is why it stores the whole
# `CallRecord` as JSONB rather than a normalized turn table — the shape is
# driven by what those consumers render, not by query patterns.
#
# Everything written here has already passed the redaction filter. Persisting a
# `CallRecord` assembled anywhere else would break that invariant.


def call_row_to_model(row: CallRow) -> CallRecord:
    return CallRecord.model_validate(row.record)


def upsert_call(session: Session, record: CallRecord) -> CallRecord:
    """Insert or replace a call by `call_id`.

    Upsert rather than insert because a call is saved repeatedly as it
    progresses — a call that drops mid-way must still leave the partial record
    that was true at the time.
    """
    payload = record.model_dump(mode="json")
    existing = session.get(CallRow, record.call_id)

    if existing is None:
        session.add(
            CallRow(
                call_id=record.call_id,
                started_at=record.started_at,
                mode=record.mode,
                agent_version=record.agent_version,
                scenario_id=record.scenario_id,
                record=payload,
            )
        )
    else:
        existing.record = payload
        existing.mode = record.mode
        existing.agent_version = record.agent_version
        existing.scenario_id = record.scenario_id

    session.flush()
    return record


def get_call(session: Session, call_id: str) -> CallRecord | None:
    row = session.get(CallRow, call_id)
    return call_row_to_model(row) if row else None


def list_calls(
    session: Session,
    *,
    since: datetime | None = None,
    scenario_id: str | None = None,
    agent_version: str | None = None,
    mode: str | None = None,
    limit: int = 200,
) -> list[CallRecord]:
    """Used by the harness to pull a suite's calls, and by the demo UI to list
    recent ones. `agent_version` is the regression-diff axis."""
    stmt = select(CallRow).order_by(CallRow.started_at.desc()).limit(limit)
    if since is not None:
        stmt = stmt.where(CallRow.started_at >= since)
    if scenario_id is not None:
        stmt = stmt.where(CallRow.scenario_id == scenario_id)
    if agent_version is not None:
        stmt = stmt.where(CallRow.agent_version == agent_version)
    if mode is not None:
        stmt = stmt.where(CallRow.mode == mode)
    return [call_row_to_model(r) for r in session.scalars(stmt)]


def dump_json(model: Any) -> dict[str, Any]:
    result: dict[str, Any] = model.model_dump(mode="json")
    return result
