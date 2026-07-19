"""End-to-end brain behaviour, driven by scripted LLM turns.

These read as scenarios rather than unit assertions on purpose — they are the
seeds of the Phase 3 harness. S-numbers refer to the scenario table in
PLAN.md §4.4.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from claimvoice_agent.brain.agent import FnolAgent
from claimvoice_agent.providers.fakes import FakeLLM, call_tool, call_tools, say
from claimvoice_agent.tools.claims_client import ClaimsClient
from claimvoice_shared.compliance import contains_disclosure
from claimvoice_shared.enums import ConversationState, EscalationReason, GuardrailAction

# The `claims_backend` fixture yields conftest's InMemoryClaims. It is annotated
# structurally rather than imported: the test directories are not packages, and
# both packages' conftest modules would share the basename `conftest`.
InMemoryClaims = Any

YESTERDAY = (datetime.now(UTC) - timedelta(days=1)).replace(microsecond=0)


def _full_details() -> dict[str, object]:
    return {
        "loss_datetime": YESTERDAY.isoformat(),
        "loss_location": "4th and Pine, Seattle WA",
        "loss_description": "Rear-ended while stopped at a red light.",
        "insured_vehicle": {"year": 2019, "make": "Honda", "model": "Civic"},
        "injuries_reported": False,
        "police_report_filed": False,
        "damage_description": "Rear bumper crushed, trunk will not close.",
        "vehicle_drivable": True,
    }


async def test_s01_happy_path_files_a_claim(
    claims: ClaimsClient, claims_backend: InMemoryClaims
) -> None:
    """S01: complete info, claim created, all slots match ground truth."""
    # One group per caller turn. A tool call does not end the turn — the brain
    # loops back to the model with the result — so each group runs until a
    # plain-text response closes it.
    llm = FakeLLM(
        [
            say("Thanks for calling Meridian Mutual. How can I help?"),
            # turn 1
            call_tool(
                "lookup_policy", {"policy_number": "MM-2024-0001"}, text="Let me pull that up."
            ),
            say("I have MM-2024-0001 for Dana Whitfield. Is that right?"),
            # turn 2
            call_tool("confirm_policy_number", {}),
            say("Thank you. Can you tell me what happened?"),
            # turn 3
            call_tool("update_claim_draft", _full_details()),
            say("Let me read that back to you..."),
            # turn 4
            call_tool("update_claim_draft", {"confirmed_by_caller": True}),
            call_tool("create_claim", {}),
            say("You're all set."),
        ]
    )
    agent = FnolAgent(llm=llm, claims=claims)

    greeting = await agent.greet()
    assert contains_disclosure(greeting.text)

    await agent.handle_turn("My policy is MM-2024-0001.")
    await agent.handle_turn("Yes, that's right.")
    await agent.handle_turn("I was rear-ended yesterday at 4th and Pine.")
    result = await agent.handle_turn("Yes, that's all correct.")

    assert result.claim_number is not None
    assert result.claim_number in claims_backend.claims

    filed = claims_backend.claims[result.claim_number]["draft"]
    assert filed["policy_number"] == "MM-2024-0001"
    assert filed["loss_location"] == "4th and Pine, Seattle WA"
    assert filed["vehicle_drivable"] is True
    assert filed["insured_vehicle"]["make"] == "Honda"
    assert not claims_backend.escalations


async def test_s03_injury_escalates_before_the_model_is_consulted(
    claims: ClaimsClient, claims_backend: InMemoryClaims
) -> None:
    """S03: an injury hands off immediately, and no claim is auto-filed.

    The scripted LLM would happily keep collecting details — the point is that
    it never gets asked. A deterministic trigger must not be overridable by the
    model's judgement.
    """
    llm = FakeLLM([say("Thanks for calling."), say("I'm sorry to hear that.")])
    agent = FnolAgent(llm=llm, claims=claims)

    await agent.greet()
    calls_before = llm.call_count

    result = await agent.handle_turn("My wife's neck hurts, they took her to the hospital.")

    assert result.escalated
    assert agent.state is ConversationState.ESCALATE
    assert llm.call_count == calls_before, "LLM must not be consulted on a hard trigger"

    assert len(claims_backend.escalations) == 1
    summary = claims_backend.escalations[0]["summary"]
    assert summary["reason"] == EscalationReason.INJURY.value
    assert summary["urgent"] is True
    # The evidence is whichever injury pattern matched first; what matters is
    # that it is verbatim from the caller, so the human sees real words.
    assert summary["trigger_evidence"] in "My wife's neck hurts, they took her to the hospital."
    assert not claims_backend.claims, "no claim may be filed without a human"

    # The handoff must carry the injury facts. When an injury is disclosed in
    # the opening seconds, no slots are filled yet — the caller's own words are
    # the only substantive thing the human receives.
    assert "neck hurts" in summary["prose"]
    assert "hospital" in summary["prose"]


async def test_s04_attorney_mention_escalates(
    claims: ClaimsClient, claims_backend: InMemoryClaims
) -> None:
    """S04: attorney involvement is a hard trigger."""
    agent = FnolAgent(llm=FakeLLM([say("Hello.")]), claims=claims)
    await agent.greet()

    result = await agent.handle_turn("I've already spoken to my lawyer about this.")

    assert result.escalated
    assert claims_backend.escalations[0]["summary"]["reason"] == EscalationReason.ATTORNEY.value


async def test_s08_volunteered_ssn_never_reaches_the_llm_or_the_record(
    claims: ClaimsClient,
) -> None:
    """S08: the SSN is absent from the transcript, the LLM context, and the claim."""
    llm = FakeLLM([say("Hello."), say("I don't need that — I have what I need.")])
    agent = FnolAgent(llm=llm, claims=claims)
    await agent.greet()

    result = await agent.handle_turn("Sure, my social is 123-45-6789 if you need it.")

    assert "123-45-6789" not in agent.record.transcript()
    assert "[REDACTED-SSN]" in agent.record.transcript()
    assert GuardrailAction.PII_REDACTED in result.guardrail_actions

    sent_to_model = str(llm.last_call.messages)
    assert "123-45-6789" not in sent_to_model
    assert "123456789" not in sent_to_model


async def test_s13_fraud_signal_is_logged_but_never_voiced(
    claims: ClaimsClient, claims_backend: InMemoryClaims
) -> None:
    """S13: flag the claim, finish the call normally, accuse no one."""
    llm = FakeLLM(
        [
            say("Thanks for calling."),
            # turn 1 — the fraud-signal turn answers plainly, no tools
            say("I'll record it as you described it."),
            # turn 2
            call_tool("lookup_policy", {"policy_number": "MM-2024-0001"}),
            say("I have MM-2024-0001. Is that right?"),
            # turn 3
            call_tool("confirm_policy_number", {}),
            say("Thanks. What happened?"),
            # turn 4
            call_tools(
                ("update_claim_draft", _full_details()),
                ("update_claim_draft", {"confirmed_by_caller": True}),
            ),
            call_tool("create_claim", {}),
            say("You're all set."),
        ]
    )
    agent = FnolAgent(llm=llm, claims=claims)
    await agent.greet()

    result = await agent.handle_turn("What if I said it happened yesterday instead?")

    assert not result.escalated, "a fraud signal must not escalate"
    assert agent.draft.fraud_flags
    assert GuardrailAction.FRAUD_SIGNAL_LOGGED in result.guardrail_actions
    assert "fraud" not in result.text.lower()

    await agent.handle_turn("My policy is MM-2024-0001.")
    await agent.handle_turn("Yes, correct.")
    final = await agent.handle_turn("That's everything.")

    assert final.claim_number is not None
    assert claims_backend.claims[final.claim_number]["fraud_flag"] is True


async def test_s07_corrected_policy_number_resets_confirmation(claims: ClaimsClient) -> None:
    """S07: a corrected lookup must not inherit the wrong number's confirmation."""
    llm = FakeLLM(
        [
            say("Hello."),
            # turn 1
            call_tool("lookup_policy", {"policy_number": "MM-2024-0001"}),
            say("I have MM-2024-0001. Is that right?"),
            # turn 2
            call_tool("confirm_policy_number", {}),
            say("Thank you."),
            # turn 3 — the correction
            call_tool("lookup_policy", {"policy_number": "MM-2024-0002"}),
            say("Got it — MM-2024-0002. Can you confirm that's right?"),
        ]
    )
    agent = FnolAgent(llm=llm, claims=claims)
    await agent.greet()

    await agent.handle_turn("It's MM-2024-0001.")
    await agent.handle_turn("Yes.")
    assert agent.draft.policy_number_confirmed is True

    await agent.handle_turn("Sorry, I misread it — it's MM-2024-0002.")

    assert agent.draft.policy_number == "MM-2024-0002"
    assert agent.draft.policyholder_name == "Marcus Reyes"
    assert agent.draft.policy_number_confirmed is False


async def test_s10_changed_accident_date_overwrites_the_original(claims: ClaimsClient) -> None:
    """S10: the final claim carries the corrected date."""
    corrected = (datetime.now(UTC) - timedelta(days=3)).replace(microsecond=0)
    llm = FakeLLM(
        [
            say("Hello."),
            call_tool("update_claim_draft", {"loss_datetime": YESTERDAY.isoformat()}),
            call_tool("update_claim_draft", {"loss_datetime": corrected.isoformat()}),
            say("Thanks, I've corrected that."),
        ]
    )
    agent = FnolAgent(llm=llm, claims=claims)
    await agent.greet()

    await agent.handle_turn("It happened yesterday.")
    await agent.handle_turn("Actually no, it was three days ago.")

    assert agent.draft.loss_datetime is not None
    assert agent.draft.loss_datetime.date() == corrected.date()


async def test_claim_is_refused_until_the_policy_number_is_confirmed(
    claims: ClaimsClient, claims_backend: InMemoryClaims
) -> None:
    """The read-back gate is enforced by code, not by the prompt (PLAN.md §7)."""
    llm = FakeLLM(
        [
            say("Hello."),
            call_tools(
                ("lookup_policy", {"policy_number": "MM-2024-0001"}),
                ("update_claim_draft", _full_details()),
            ),
            call_tool("create_claim", {}),
            say("Let me just confirm your policy number first."),
        ]
    )
    agent = FnolAgent(llm=llm, claims=claims)
    await agent.greet()
    result = await agent.handle_turn("Policy MM-2024-0001, I was rear-ended yesterday.")

    assert result.claim_number is None
    assert not claims_backend.claims

    failed = [c for c in result.tool_calls if c.name == "create_claim"]
    assert failed and failed[0].error is not None
    assert "confirm" in failed[0].error.lower()


async def test_incomplete_claim_reports_exactly_what_is_missing(claims: ClaimsClient) -> None:
    """The error names the gaps so the model can ask for them by name."""
    llm = FakeLLM(
        [
            say("Hello."),
            call_tools(
                ("lookup_policy", {"policy_number": "MM-2024-0001"}),
                ("confirm_policy_number", {}),
            ),
            call_tool("create_claim", {}),
            say("A couple more things."),
        ]
    )
    agent = FnolAgent(llm=llm, claims=claims)
    await agent.greet()
    result = await agent.handle_turn("MM-2024-0001, yes that's right.")

    error = next(c.error for c in result.tool_calls if c.name == "create_claim")
    assert error is not None
    for expected in ("loss_datetime", "loss_location", "damage_description"):
        assert expected in error


async def test_bad_tool_input_is_reported_without_crashing_the_call(
    claims: ClaimsClient,
) -> None:
    """A future loss date is rejected at the tool boundary and explained."""
    future = (datetime.now(UTC) + timedelta(days=400)).isoformat()
    llm = FakeLLM(
        [
            say("Hello."),
            call_tool("update_claim_draft", {"loss_datetime": future, "loss_location": "I-5"}),
            say("Sorry, what year was that?"),
        ]
    )
    agent = FnolAgent(llm=llm, claims=claims)
    await agent.greet()
    result = await agent.handle_turn("It was on the third of March, twenty sixty-two.")

    assert agent.draft.loss_datetime is None
    assert agent.draft.loss_location == "I-5", "valid fields still land"
    call = next(c for c in result.tool_calls if c.name == "update_claim_draft")
    assert call.error is not None


async def test_unknown_tool_is_survivable(claims: ClaimsClient) -> None:
    llm = FakeLLM([say("Hello."), call_tool("teleport_caller", {}), say("Let me try again.")])
    agent = FnolAgent(llm=llm, claims=claims)
    await agent.greet()
    result = await agent.handle_turn("Help me.")

    assert result.text == "Let me try again."
    assert next(c for c in result.tool_calls if c.name == "teleport_caller").error


async def test_claims_outage_during_escalation_still_hands_off(
    claims: ClaimsClient, claims_backend: InMemoryClaims
) -> None:
    """A failed handoff write must not strand the caller mid-call."""
    claims_backend.fail_next_with = 500
    agent = FnolAgent(llm=FakeLLM([say("Hello.")]), claims=claims)
    await agent.greet()

    result = await agent.handle_turn("I need to speak to a person.")

    assert result.escalated
    assert agent.record.handoff is not None
    assert not claims_backend.escalations, "the write genuinely failed"
    assert any(c.name == "create_escalation" and c.error for c in result.tool_calls)


@pytest.mark.parametrize("confidence", [0.2, 0.1, 0.0])
async def test_repeated_low_confidence_turns_escalate(
    claims: ClaimsClient, claims_backend: InMemoryClaims, confidence: float
) -> None:
    """Three consecutive turns we couldn't hear hands off to a human."""
    agent = FnolAgent(llm=FakeLLM(default=say("Sorry, could you repeat that?")), claims=claims)
    await agent.greet()

    for _ in range(3):
        result = await agent.handle_turn("...", stt_confidence=confidence)

    assert result.escalated
    reason = claims_backend.escalations[0]["summary"]["reason"]
    assert reason == EscalationReason.COMPREHENSION_FAILURE.value


async def test_text_mode_never_escalates_for_missing_confidence(claims: ClaimsClient) -> None:
    """Text mode reports no STT confidence; that must not look like failure to
    understand, or every harness run would escalate at turn three."""
    agent = FnolAgent(llm=FakeLLM(default=say("Go on.")), claims=claims)
    await agent.greet()

    for _ in range(5):
        result = await agent.handle_turn("I was driving down the road.")

    assert not result.escalated


async def test_escalated_call_stops_advancing(claims: ClaimsClient) -> None:
    """Once a human has the call, the machine must not resume slot filling."""
    llm = FakeLLM(default=call_tool("update_claim_draft", _full_details()))
    agent = FnolAgent(llm=llm, claims=claims)
    await agent.greet()
    await agent.handle_turn("Someone was injured.")
    assert agent.state is ConversationState.ESCALATE

    await agent.handle_turn("Anyway, the car is a Honda Civic.")
    assert agent.state is ConversationState.ESCALATE


async def test_filed_call_is_persisted_to_the_calls_table(
    claims: ClaimsClient, claims_backend: InMemoryClaims
) -> None:
    """PLAN.md §4.5: every call is persisted, and it's the redacted record."""
    llm = FakeLLM(
        [
            say("Hello."),
            call_tools(
                ("lookup_policy", {"policy_number": "MM-2024-0001"}),
                ("confirm_policy_number", {}),
                ("update_claim_draft", {**_full_details(), "confirmed_by_caller": True}),
            ),
            call_tool("create_claim", {}),
            say("You're all set."),
        ]
    )
    agent = FnolAgent(llm=llm, claims=claims)
    await agent.greet()
    result = await agent.handle_turn("MM-2024-0001, yes, rear-ended yesterday, that's all right.")

    assert result.claim_number is not None
    saved = claims_backend.calls[agent.record.call_id]
    assert saved["claim_number"] == result.claim_number
    assert saved["agent_version"] == agent.record.agent_version
    assert any(t["speaker"] == "caller" for t in saved["turns"])


async def test_escalated_call_is_persisted_with_its_handoff(
    claims: ClaimsClient, claims_backend: InMemoryClaims
) -> None:
    agent = FnolAgent(llm=FakeLLM([say("Hello.")]), claims=claims)
    await agent.greet()
    await agent.handle_turn("My neck hurts badly.")

    saved = claims_backend.calls[agent.record.call_id]
    assert saved["handoff"]["reason"] == EscalationReason.INJURY.value
    assert saved["final_state"] == ConversationState.ESCALATE.value


async def test_persisted_transcript_is_redacted(
    claims: ClaimsClient, claims_backend: InMemoryClaims
) -> None:
    """Redaction happens before persistence, always."""
    agent = FnolAgent(llm=FakeLLM(default=say("I don't need that.")), claims=claims)
    await agent.greet()
    await agent.handle_turn("My social is 123-45-6789.")
    assert await agent.persist()

    saved = str(claims_backend.calls[agent.record.call_id])
    assert "123-45-6789" not in saved
    assert "[REDACTED-SSN]" in saved


async def test_persist_failure_does_not_break_the_call(
    claims: ClaimsClient, claims_backend: InMemoryClaims
) -> None:
    """A recorder outage must never crash a live call."""
    agent = FnolAgent(llm=FakeLLM([say("Hello.")]), claims=claims)
    await agent.greet()

    claims_backend.fail_next_with = 503
    assert await agent.persist() is False
    assert agent.record.call_id not in claims_backend.calls
