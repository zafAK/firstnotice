from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from claimvoice_shared import ClaimDraft, ConversationState, Speaker
from claimvoice_shared.models import REQUIRED_SLOTS, CallRecord, Turn, Vehicle


def test_gate_booleans_are_unfilled_until_true() -> None:
    """`confirmed_by_caller=False` means "not yet", not "answered no"."""
    draft = ClaimDraft()
    assert "confirmed_by_caller" in draft.missing_slots(ConversationState.CONFIRM)

    draft.confirmed_by_caller = True
    assert draft.missing_slots(ConversationState.CONFIRM) == []


def test_tristate_booleans_are_filled_by_a_negative_answer() -> None:
    """ "Nobody was injured" is a complete answer and must not re-prompt."""
    draft = ClaimDraft()
    assert draft.missing_slots(ConversationState.TRIAGE) == ["injuries_reported"]

    draft.injuries_reported = False
    assert draft.missing_slots(ConversationState.TRIAGE) == []


def test_vehicle_slot_requires_make_and_model_not_just_an_object() -> None:
    draft = ClaimDraft(insured_vehicle=Vehicle(year=2019))
    assert draft.missing_slots(ConversationState.VEHICLES) == ["insured_vehicle"]

    draft.insured_vehicle = Vehicle(year=2019, make="Honda", model="Civic")
    assert draft.missing_slots(ConversationState.VEHICLES) == []


def test_future_loss_datetime_is_rejected() -> None:
    """Guards against ASR year transposition producing an impossible loss date."""
    with pytest.raises(ValidationError):
        ClaimDraft(loss_datetime=datetime.now(UTC) + timedelta(days=1))


def test_is_filable_requires_every_required_slot() -> None:
    draft = ClaimDraft()
    assert not draft.is_filable()

    draft.policy_id = "pol_001"
    draft.policy_number_confirmed = True
    draft.injuries_reported = False
    draft.loss_datetime = datetime.now(UTC) - timedelta(hours=3)
    draft.loss_location = "I-90 near exit 12, Seattle WA"
    draft.loss_description = "Rear-ended at a red light."
    draft.insured_vehicle = Vehicle(year=2019, make="Honda", model="Civic")
    draft.police_report_filed = False
    draft.damage_description = "Rear bumper crushed, trunk will not close."
    draft.vehicle_drivable = True
    draft.confirmed_by_caller = True

    assert draft.is_filable()


def test_every_required_slot_names_a_real_field() -> None:
    """Cheap guard against REQUIRED_SLOTS drifting when ClaimDraft changes."""
    for state, fields in REQUIRED_SLOTS.items():
        for field in fields:
            assert field in ClaimDraft.model_fields, f"{state}: unknown slot {field!r}"


def test_transcript_excludes_system_turns_by_default() -> None:
    record = CallRecord(
        call_id="call_1",
        turns=[
            Turn(speaker=Speaker.SYSTEM, text="pipeline started"),
            Turn(speaker=Speaker.AGENT, text="Hello."),
            Turn(speaker=Speaker.CALLER, text="Hi."),
        ],
    )
    assert record.transcript() == "agent: Hello.\ncaller: Hi."
    assert not record.escalated
