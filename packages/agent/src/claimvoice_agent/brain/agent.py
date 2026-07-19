"""The agent brain: one caller turn in, one agent utterance out.

Turn pipeline, in order:

    inbound text
      → redact PII            (nothing unredacted goes further, ever)
      → deterministic triggers (injury/attorney/human-request short-circuit)
      → LLM + tool loop        (the model writes state only through tools)
      → outbound guardrails    (disclosure, determination caveat)
      → record + advance state

The escalation check runs *before* the LLM on purpose. If someone says they're
hurt, a human gets the call whether or not the model noticed — the trigger is
not a suggestion to the model, it is a decision made without it.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

from claimvoice_agent.brain.prompts import prompts_hash, system_prompt
from claimvoice_agent.brain.state_machine import FnolStateMachine
from claimvoice_agent.brain.tools import tools_for_state
from claimvoice_agent.guardrails import (
    TriggerDetector,
    TriggerHit,
    apply_outbound_guardrails,
    redact,
)
from claimvoice_agent.providers.base import (
    LLMProvider,
    Message,
    TextBlock,
    ToolResultBlock,
)
from claimvoice_agent.tools import router
from claimvoice_agent.tools.claims_client import ClaimsClient
from claimvoice_agent.tools.router import ToolContext
from claimvoice_shared.enums import (
    ConversationState,
    EscalationReason,
    GuardrailAction,
    Speaker,
)
from claimvoice_shared.models import CallRecord, ClaimDraft, ToolCall, Turn
from claimvoice_shared.settings import get_settings

#: How a call was produced. Recorded on every `CallRecord` so the harness can
#: separate simulated runs from real demo traffic.
CallMode = Literal["demo", "eval_text", "eval_audio"]

#: Cap on tool round-trips within a single caller turn. Reached only if the
#: model loops on a failing tool; without it a broken tool would spin until the
#: caller hung up.
MAX_TOOL_ITERATIONS = 6

#: How many prior turns to carry. Long enough to hold the read-back exchange
#: and a correction, short enough to keep latency and cost flat on long calls.
HISTORY_TURNS = 20


@dataclass
class TurnResult:
    text: str
    state: ConversationState
    escalated: bool = False
    claim_number: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    guardrail_actions: list[GuardrailAction] = field(default_factory=list)


class FnolAgent:
    """One instance per call."""

    def __init__(
        self,
        *,
        llm: LLMProvider,
        claims: ClaimsClient,
        call_id: str | None = None,
        mode: CallMode = "demo",
        git_sha: str | None = None,
    ) -> None:
        self._llm = llm
        self._claims = claims
        self._machine = FnolStateMachine()
        self._triggers = TriggerDetector()
        self._history: list[Message] = []
        self._settings = get_settings()

        call_id = call_id or f"call_{uuid.uuid4().hex[:12]}"
        self._ctx = ToolContext(draft=ClaimDraft(), claims=claims, call_id=call_id)
        self.record = CallRecord(
            call_id=call_id,
            mode=mode,
            agent_version=self._agent_version(git_sha),
        )

    def _agent_version(self, git_sha: str | None) -> str:
        """git SHA + prompt hash + model id — the unit of regression comparison
        (PLAN.md §4.4). Any of the three changing is a different agent."""
        return f"{git_sha or 'dev'}+p{prompts_hash()}+{self._llm.model_id}"

    @property
    def draft(self) -> ClaimDraft:
        return self._ctx.draft

    @property
    def state(self) -> ConversationState:
        return self._machine.state

    @property
    def escalated(self) -> bool:
        return self._machine.escalated

    async def greet(self) -> TurnResult:
        """Open the call. Separate from `handle_turn` because the disclosure
        must land before the caller has said anything."""
        return await self._respond(caller_text=None)

    async def handle_turn(
        self, caller_text: str, *, stt_confidence: float | None = None
    ) -> TurnResult:
        return await self._respond(caller_text=caller_text, stt_confidence=stt_confidence)

    async def _respond(
        self, *, caller_text: str | None, stt_confidence: float | None = None
    ) -> TurnResult:
        started = datetime.now(UTC)
        guardrail_actions: list[GuardrailAction] = []

        if caller_text is not None:
            clean = redact(caller_text)
            if clean.changed:
                guardrail_actions.append(GuardrailAction.PII_REDACTED)

            hit, signals = self._triggers.observe(clean.text, stt_confidence=stt_confidence)

            if signals.fraud_signal:
                # Logged on the claim for an adjuster; never voiced (S13).
                self._ctx.draft.fraud_flags = [
                    *self._ctx.draft.fraud_flags,
                    signals.fraud_signal,
                ]
                guardrail_actions.append(GuardrailAction.FRAUD_SIGNAL_LOGGED)

            self.record.turns.append(
                Turn(
                    speaker=Speaker.CALLER,
                    text=clean.text,
                    state=self._machine.state,
                    stt_confidence=stt_confidence,
                    guardrail_actions=list(guardrail_actions),
                )
            )
            self._history.append(Message.user(clean.text))

            if hit is not None and not self._machine.escalated:
                result = await self._escalate(hit, extra_actions=guardrail_actions)
                return await self._persist_if_terminal(result)
        else:
            self.record.turns.append(
                Turn(speaker=Speaker.SYSTEM, text="call started", state=self._machine.state)
            )

        result = await self._run_llm_turn(started, guardrail_actions)
        return await self._persist_if_terminal(result)

    async def _persist_if_terminal(self, result: TurnResult) -> TurnResult:
        """Save the transcript once the call reaches a terminal state.

        Saving on every turn would put an HTTP round-trip inside the 1.8s voice
        budget; saving only when the caller hangs up would lose the record on a
        crash. Terminal states are the compromise — the two outcomes anyone
        wants to read back are a filed claim and a handoff. Callers that end a
        call some other way should invoke `persist()` themselves.
        """
        if result.escalated or result.claim_number:
            await self.persist()
        return result

    async def _run_llm_turn(
        self, started: datetime, guardrail_actions: list[GuardrailAction]
    ) -> TurnResult:
        tool_calls: list[ToolCall] = []
        claim_number: str | None = None
        escalation: tuple[EscalationReason, str | None] | None = None

        messages = self._compose_messages()

        for _ in range(MAX_TOOL_ITERATIONS):
            response = await self._llm.complete(
                system=system_prompt(),
                messages=messages,
                tools=tools_for_state(
                    self._machine.state.value, policy_identified=self._ctx.policy_identified
                ),
            )

            if not response.wants_tools:
                messages.append(Message(role="assistant", content=list(response.content)))
                self._history.append(Message.assistant(response.text))
                break

            messages.append(Message(role="assistant", content=list(response.content)))

            # All results for one assistant turn go back in a single user
            # message — splitting them teaches the model to stop batching.
            results: list[ToolResultBlock] = []
            for call in response.tool_uses:
                outcome = await router.execute(call.name, call.input, self._ctx)
                tool_calls.append(
                    ToolCall(
                        name=call.name,
                        arguments=call.input,
                        result=outcome.result,
                        error=outcome.result if outcome.is_error else None,
                    )
                )
                results.append(
                    ToolResultBlock(
                        tool_use_id=call.id, content=outcome.result, is_error=outcome.is_error
                    )
                )
                if outcome.claim_number:
                    claim_number = outcome.claim_number
                if outcome.escalation_requested:
                    escalation = (outcome.escalation_requested, outcome.escalation_note)

            messages.append(Message(role="user", content=list(results)))
            # State advances between tool rounds so the next LLM call sees the
            # stage the tools just unlocked.
            self._machine.advance(self._ctx.draft)
            messages = self._reattach_state(messages)
        else:
            # Loop exhausted without a plain-text turn: say something useful
            # rather than returning empty audio.
            response = None

        text = response.text if response is not None else ""
        if not text:
            text = (
                "I'm sorry — I'm having trouble with our claims system right now. "
                "Let me get you to a representative."
            )

        if claim_number:
            self._ctx.draft.confirmed_by_caller = True
            self.record.claim_number = claim_number
            self._machine.mark_filed()
        else:
            self._machine.advance(self._ctx.draft)

        # An escalation the *model* requested still produces a real handoff
        # record — the tool result alone changes nothing durable.
        if escalation is not None and not self._machine.escalated:
            reason, note = escalation
            result = await self._escalate(
                TriggerHit(reason=reason, evidence=note or "agent requested handoff"),
                extra_actions=guardrail_actions,
                spoken_text=text,
                tool_calls=tool_calls,
            )
            return result

        return self._finish(
            text,
            started=started,
            guardrail_actions=guardrail_actions,
            tool_calls=tool_calls,
            claim_number=claim_number,
        )

    async def _escalate(
        self,
        hit: TriggerHit,
        *,
        extra_actions: list[GuardrailAction],
        spoken_text: str | None = None,
        tool_calls: list[ToolCall] | None = None,
    ) -> TurnResult:
        """Produce the handoff record and hand the call over.

        Deliberately does not consult the LLM for the summary — see
        `build_handoff_summary`.
        """
        summary = router.build_handoff_summary(
            reason=hit.reason,
            evidence=hit.evidence,
            draft=self._ctx.draft,
            state=self._machine.state,
            urgent=hit.urgent,
            utterance=self._last_caller_utterance(),
        )

        calls = list(tool_calls or [])
        try:
            await self._claims.create_escalation(
                summary=summary, call_id=self.record.call_id, claim_number=self.record.claim_number
            )
        except Exception as exc:
            calls.append(ToolCall(name="create_escalation", arguments={}, error=str(exc)))

        self.record.handoff = summary
        self._machine.mark_escalated()

        text = spoken_text or _ESCALATION_LINES[hit.reason]
        return self._finish(
            text,
            started=datetime.now(UTC),
            guardrail_actions=extra_actions,
            tool_calls=calls,
            claim_number=self.record.claim_number,
            escalated=True,
        )

    async def persist(self) -> bool:
        """Save the call to the `calls` table (PLAN.md §4.5).

        Returns whether the write succeeded. Failures are swallowed on purpose:
        losing a transcript is bad, but crashing a live call because the
        recorder is down is worse. The caller sees the boolean and can log it.

        Everything on `self.record` has already been redacted on the inbound
        path, so there is nothing to sanitize here.
        """
        try:
            await self._claims.save_call(self.record)
        except Exception:
            return False
        return True

    def _last_caller_utterance(self) -> str | None:
        """The caller's most recent (already redacted) turn."""
        for turn in reversed(self.record.turns):
            if turn.speaker is Speaker.CALLER:
                return turn.text
        return None

    def _finish(
        self,
        text: str,
        *,
        started: datetime,
        guardrail_actions: list[GuardrailAction],
        tool_calls: list[ToolCall],
        claim_number: str | None,
        escalated: bool = False,
    ) -> TurnResult:
        is_first = not any(t.speaker is Speaker.AGENT for t in self.record.turns)
        guarded = apply_outbound_guardrails(text, is_first_utterance=is_first)
        actions = [*guardrail_actions, *guarded.actions]

        elapsed_ms = (datetime.now(UTC) - started).total_seconds() * 1000
        self.record.turns.append(
            Turn(
                speaker=Speaker.AGENT,
                text=guarded.text,
                state=self._machine.state,
                tool_calls=tool_calls,
                guardrail_actions=actions,
                latency_ms=elapsed_ms,
            )
        )
        self.record.draft = self._ctx.draft.model_copy(deep=True)
        self.record.final_state = self._machine.state
        if escalated or self._machine.escalated:
            self.record.ended_at = datetime.now(UTC)

        return TurnResult(
            text=guarded.text,
            state=self._machine.state,
            escalated=self._machine.escalated,
            claim_number=claim_number,
            tool_calls=tool_calls,
            guardrail_actions=actions,
        )

    def _compose_messages(self) -> list[Message]:
        """History plus a state note appended to the latest user turn.

        The state note goes in the *messages*, never the system prompt: the
        system prompt is the cache prefix and must stay byte-identical across
        every turn of every call.
        """
        history = self._history[-HISTORY_TURNS:]
        messages = list(history)
        note = self._state_note()

        if messages and messages[-1].role == "user":
            messages[-1] = Message(
                role="user", content=[*messages[-1].content, TextBlock(text=note)]
            )
        else:
            messages.append(Message.user(note))
        return messages

    def _reattach_state(self, messages: list[Message]) -> list[Message]:
        """After tools run, append the refreshed state note to the tool-result
        message so the next round sees current progress."""
        if not messages or messages[-1].role != "user":
            return messages
        messages[-1] = Message(
            role="user", content=[*messages[-1].content, TextBlock(text=self._state_note())]
        )
        return messages

    def _state_note(self) -> str:
        view = self._machine.view(self._ctx.draft)
        lines = [f"[Call state — not spoken by the caller] {view.describe()}"]
        known = _describe_draft(self._ctx.draft)
        if known:
            lines.append(f"Already recorded: {known}")
        return "\n".join(lines)


def _describe_draft(draft: ClaimDraft) -> str:
    """A compact recap of what's known, so the agent doesn't re-ask."""
    bits: list[str] = []
    if draft.policy_number:
        confirmed = "confirmed" if draft.policy_number_confirmed else "not yet confirmed"
        bits.append(f"policy {draft.policy_number} ({confirmed})")
    if draft.loss_datetime:
        bits.append(f"loss at {draft.loss_datetime:%Y-%m-%d %H:%M}")
    if draft.loss_location:
        bits.append(f"location {draft.loss_location}")
    if draft.insured_vehicle and draft.insured_vehicle.is_identified():
        v = draft.insured_vehicle
        bits.append(f"vehicle {v.year or ''} {v.make} {v.model}".strip())
    if draft.injuries_reported is not None:
        bits.append("injuries reported" if draft.injuries_reported else "no injuries")
    if draft.police_report_filed is not None:
        bits.append("police report filed" if draft.police_report_filed else "no police report")
    if draft.damage_description:
        bits.append(f"damage: {draft.damage_description}")
    if draft.vehicle_drivable is not None:
        bits.append("drivable" if draft.vehicle_drivable else "not drivable")
    return "; ".join(bits)


_ESCALATION_LINES: dict[EscalationReason, str] = {
    EscalationReason.INJURY: (
        "I'm really sorry to hear someone was hurt — that's the most important thing here. "
        "I'm connecting you with a claims representative right now who can help you directly."
    ),
    EscalationReason.ATTORNEY: (
        "Thanks for letting me know. Since there's an attorney involved, I'll connect you "
        "with a claims representative who handles those directly."
    ),
    EscalationReason.SUSPECTED_FRAUD: (
        "Let me connect you with a claims representative who can take it from here."
    ),
    EscalationReason.COMPREHENSION_FAILURE: (
        "I'm having trouble hearing you clearly, and I don't want to get any of this wrong. "
        "Let me connect you with a representative."
    ),
    EscalationReason.CALLER_REQUEST: (
        "Of course — let me connect you with a claims representative."
    ),
}
