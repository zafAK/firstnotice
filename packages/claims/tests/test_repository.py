"""Database-backed behaviour. Skips when Postgres is not running."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.orm import Session

from claimvoice_claims import repository as repo
from claimvoice_shared.enums import ClaimStatus, ConversationState, EscalationReason
from claimvoice_shared.models import ClaimDraft, HandoffSummary

pytestmark = pytest.mark.integration


def _draft() -> ClaimDraft:
    return ClaimDraft(
        policy_id="pol_001",
        policy_number="MM-2024-0001",
        policy_number_confirmed=True,
        injuries_reported=False,
        loss_datetime=datetime.now(UTC) - timedelta(hours=5),
        loss_location="4th and Pine, Seattle WA",
        loss_description="Rear-ended while stopped at a light.",
        damage_description="Rear bumper and trunk lid.",
        vehicle_drivable=True,
        police_report_filed=False,
        confirmed_by_caller=True,
    )


def test_lookup_by_policy_number_accepts_a_spoken_form(seeded_session: Session) -> None:
    found = repo.lookup_by_policy_number(seeded_session, "mm 2024 0001")
    assert found is not None
    assert found.holder.name == "Dana Whitfield"


def test_identity_lookup_requires_all_three_fields_to_match(seeded_session: Session) -> None:
    """A near-miss must not resolve — filing on the wrong policy is worse than
    failing the lookup and asking again."""
    assert (
        repo.lookup_by_identity(seeded_session, "Dana Whitfield", "1985-03-12", "98103") is not None
    )
    assert repo.lookup_by_identity(seeded_session, "Dana Whitfield", "1985-03-12", "99999") is None
    assert repo.lookup_by_identity(seeded_session, "Dana Whitfield", "1999-01-01", "98103") is None


def test_identity_lookup_is_case_insensitive_on_name(seeded_session: Session) -> None:
    assert (
        repo.lookup_by_identity(seeded_session, "  dana whitfield ", "1985-03-12", "98103")
        is not None
    )


def test_claim_numbers_are_unique_across_concurrent_filings(seeded_session: Session) -> None:
    """The sequence, not a row count, is what makes this hold when several eval
    runs file at once."""
    numbers = {
        repo.create_claim(seeded_session, policy_id="pol_001", draft=_draft()).claim_number
        for _ in range(25)
    }
    assert len(numbers) == 25


def test_create_claim_round_trips_the_draft(seeded_session: Session) -> None:
    created = repo.create_claim(
        seeded_session, policy_id="pol_001", draft=_draft(), call_id="call_abc"
    )
    fetched = repo.get_claim(seeded_session, created.claim_number)

    assert fetched is not None
    assert fetched.draft.loss_location == "4th and Pine, Seattle WA"
    assert fetched.draft.policy_number_confirmed is True
    assert fetched.status is ClaimStatus.FILED
    assert fetched.call_id == "call_abc"


def test_fraud_flag_is_derived_from_the_draft_not_supplied(seeded_session: Session) -> None:
    """The flag and the evidence must never disagree, so it is recomputed on
    every write rather than trusted from the caller."""
    draft = _draft()
    draft.fraud_flags = ["what if I said"]

    created = repo.create_claim(seeded_session, policy_id="pol_001", draft=draft)
    assert created.fraud_flag is True

    cleared = repo.update_claim(seeded_session, created.claim_number, draft=_draft())
    assert cleared is not None
    assert cleared.fraud_flag is False


def test_list_claims_since_filters_by_creation_time(seeded_session: Session) -> None:
    """This is the query the harness uses to isolate one run's side effects."""
    before = datetime.now(UTC)
    created = repo.create_claim(seeded_session, policy_id="pol_001", draft=_draft())

    assert any(
        c.claim_number == created.claim_number
        for c in repo.list_claims(seeded_session, since=before)
    )
    assert not repo.list_claims(seeded_session, since=datetime.now(UTC) + timedelta(minutes=1))


def test_update_and_get_missing_claim_return_none(seeded_session: Session) -> None:
    assert repo.get_claim(seeded_session, "CLM-1999-000001") is None
    assert repo.update_claim(seeded_session, "CLM-1999-000001", status=ClaimStatus.FILED) is None


def test_escalation_persists_the_handoff_summary(seeded_session: Session) -> None:
    summary = HandoffSummary(
        reason=EscalationReason.INJURY,
        trigger_evidence="my neck hurts",
        draft=_draft(),
        prose="Caller reports neck pain following a rear-end collision.",
        state_at_trigger=ConversationState.TRIAGE,
        urgent=True,
    )
    created = repo.create_escalation(seeded_session, summary=summary, call_id="call_abc")

    listed = repo.list_escalations(seeded_session, call_id="call_abc")
    assert [e.escalation_id for e in listed] == [created.escalation_id]
    assert listed[0].summary.reason is EscalationReason.INJURY
    assert listed[0].summary.trigger_evidence == "my neck hurts"
    assert listed[0].summary.urgent is True


@pytest.mark.parametrize("policy_number", ["MM-2024-0004", "MM-2024-0008"])
def test_seeded_liability_only_policies_are_queryable(
    seeded_session: Session, policy_number: str
) -> None:
    policy = repo.lookup_by_policy_number(seeded_session, policy_number)
    assert policy is not None
    assert "END-LIAB-ONLY-01" in policy.doc_ids


def test_call_upsert_is_idempotent_and_round_trips(seeded_session: Session) -> None:
    """The agent saves the same call repeatedly as it progresses, so a second
    save must update rather than collide on the primary key."""
    from claimvoice_shared.enums import Speaker
    from claimvoice_shared.models import CallRecord, Turn

    record = CallRecord(
        call_id="call_persist_1",
        mode="eval_text",
        agent_version="abc123+pdeadbeef+model-x",
        scenario_id="S01",
        turns=[Turn(speaker=Speaker.CALLER, text="I was rear-ended.")],
    )
    repo.upsert_call(seeded_session, record)

    record.turns.append(Turn(speaker=Speaker.AGENT, text="I'm sorry to hear that."))
    record.claim_number = "CLM-2026-000042"
    repo.upsert_call(seeded_session, record)

    fetched = repo.get_call(seeded_session, "call_persist_1")
    assert fetched is not None
    assert len(fetched.turns) == 2
    assert fetched.claim_number == "CLM-2026-000042"
    assert fetched.scenario_id == "S01"


def test_calls_filter_by_agent_version_and_scenario(seeded_session: Session) -> None:
    """These are the axes the Phase 3 regression diff slices on."""
    from claimvoice_shared.models import CallRecord

    for i, (version, scenario) in enumerate([("v1", "S01"), ("v1", "S03"), ("v2", "S01")]):
        repo.upsert_call(
            seeded_session,
            CallRecord(
                call_id=f"call_filter_{i}",
                mode="eval_text",
                agent_version=version,
                scenario_id=scenario,
            ),
        )

    assert len(repo.list_calls(seeded_session, agent_version="v1")) == 2
    assert len(repo.list_calls(seeded_session, scenario_id="S01")) == 2
    assert len(repo.list_calls(seeded_session, agent_version="v2", scenario_id="S01")) == 1
