"""Mock claims management system — REST surface (PLAN.md §4.3).

This service is the agent's side-effect boundary. The eval harness asserts
against *this*, not against transcripts, which is why every write here is
observable through a read endpoint.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from claimvoice_claims import repository as repo
from claimvoice_claims.db import create_all, get_session_factory
from claimvoice_shared.enums import ClaimStatus
from claimvoice_shared.models import (
    CallRecord,
    ClaimDraft,
    ClaimRecord,
    EscalationRecord,
    HandoffSummary,
    Policy,
)


def get_session() -> Iterator[Session]:
    factory = get_session_factory()
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


SessionDep = Annotated[Session, Depends(get_session)]


@asynccontextmanager
async def lifespan(app: FastAPI):  # type: ignore[no-untyped-def]
    create_all()
    if os.getenv("CLAIMS_SEED_ON_STARTUP", "false").lower() == "true":
        from claimvoice_claims.seed.load import load_policies

        load_policies()
    yield


app = FastAPI(
    title="ClaimVoice Claims Service",
    version="0.1.0",
    summary="Mock CMS: policies, claims, escalations",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# --------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------


@app.get("/policies/lookup", response_model=Policy)
def lookup_policy(
    session: SessionDep,
    policy_number: str | None = Query(default=None),
    name: str | None = Query(default=None),
    dob: str | None = Query(default=None),
    zip: str | None = Query(default=None),
) -> Policy:
    """Look up by policy number, or by the name + DOB + ZIP triple.

    Identity lookup requires all three fields: two-of-three would let a caller
    who guesses a common name and a ZIP reach someone else's policy.
    """
    if policy_number:
        found = repo.lookup_by_policy_number(session, policy_number)
    elif name and dob and zip:
        found = repo.lookup_by_identity(session, name, dob, zip)
    else:
        raise HTTPException(
            status_code=422,
            detail="Provide policy_number, or all of name + dob + zip.",
        )

    if found is None:
        raise HTTPException(status_code=404, detail="No matching policy.")
    return found


@app.get("/policies/{policy_id}", response_model=Policy)
def get_policy(policy_id: str, session: SessionDep) -> Policy:
    found = repo.get_policy(session, policy_id)
    if found is None:
        raise HTTPException(status_code=404, detail="No such policy.")
    return found


# --------------------------------------------------------------------------
# Claims
# --------------------------------------------------------------------------


class CreateClaimRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_id: str
    draft: ClaimDraft
    call_id: str | None = None
    status: ClaimStatus = ClaimStatus.FILED


class UpdateClaimRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    draft: ClaimDraft | None = None
    status: ClaimStatus | None = None
    fraud_flag: bool | None = None


@app.post("/claims", response_model=ClaimRecord, status_code=201)
def create_claim(body: CreateClaimRequest, session: SessionDep) -> ClaimRecord:
    if repo.get_policy(session, body.policy_id) is None:
        raise HTTPException(status_code=404, detail="No such policy.")
    return repo.create_claim(
        session,
        policy_id=body.policy_id,
        draft=body.draft,
        call_id=body.call_id,
        status=body.status,
    )


@app.get("/claims", response_model=list[ClaimRecord])
def list_claims(
    session: SessionDep,
    since: datetime | None = Query(default=None),
    policy_id: str | None = Query(default=None),
    call_id: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
) -> list[ClaimRecord]:
    return repo.list_claims(session, since=since, policy_id=policy_id, call_id=call_id, limit=limit)


@app.get("/claims/{claim_number}", response_model=ClaimRecord)
def get_claim(claim_number: str, session: SessionDep) -> ClaimRecord:
    found = repo.get_claim(session, claim_number)
    if found is None:
        raise HTTPException(status_code=404, detail="No such claim.")
    return found


@app.patch("/claims/{claim_number}", response_model=ClaimRecord)
def update_claim(claim_number: str, body: UpdateClaimRequest, session: SessionDep) -> ClaimRecord:
    updated = repo.update_claim(
        session,
        claim_number,
        draft=body.draft,
        status=body.status,
        fraud_flag=body.fraud_flag,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="No such claim.")
    return updated


# --------------------------------------------------------------------------
# Escalations
# --------------------------------------------------------------------------


class CreateEscalationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: HandoffSummary
    claim_number: str | None = None
    call_id: str | None = None


@app.post("/escalations", response_model=EscalationRecord, status_code=201)
def create_escalation(body: CreateEscalationRequest, session: SessionDep) -> EscalationRecord:
    return repo.create_escalation(
        session,
        summary=body.summary,
        claim_number=body.claim_number,
        call_id=body.call_id,
    )


@app.get("/escalations", response_model=list[EscalationRecord])
def list_escalations(
    session: SessionDep,
    since: datetime | None = Query(default=None),
    call_id: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
) -> list[EscalationRecord]:
    return repo.list_escalations(session, since=since, call_id=call_id, limit=limit)


# --------------------------------------------------------------------------
# Calls
# --------------------------------------------------------------------------


@app.put("/calls/{call_id}", response_model=CallRecord)
def save_call(call_id: str, record: CallRecord, session: SessionDep) -> CallRecord:
    """Upsert a call transcript.

    PUT, not POST: the agent saves the same call repeatedly as it progresses, so
    the operation has to be idempotent on `call_id`.
    """
    if record.call_id != call_id:
        raise HTTPException(
            status_code=422,
            detail=f"call_id in path ({call_id}) does not match body ({record.call_id}).",
        )
    return repo.upsert_call(session, record)


@app.get("/calls", response_model=list[CallRecord])
def list_calls(
    session: SessionDep,
    since: datetime | None = Query(default=None),
    scenario_id: str | None = Query(default=None),
    agent_version: str | None = Query(default=None),
    mode: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
) -> list[CallRecord]:
    return repo.list_calls(
        session,
        since=since,
        scenario_id=scenario_id,
        agent_version=agent_version,
        mode=mode,
        limit=limit,
    )


@app.get("/calls/{call_id}", response_model=CallRecord)
def get_call(call_id: str, session: SessionDep) -> CallRecord:
    found = repo.get_call(session, call_id)
    if found is None:
        raise HTTPException(status_code=404, detail="No such call.")
    return found
