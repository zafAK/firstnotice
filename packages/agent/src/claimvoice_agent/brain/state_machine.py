"""The FNOL slot-filling state machine.

Code owns state; the LLM owns language (PLAN.md §4.1). This module decides what
stage the call is in and what is still missing — it never inspects free text,
only the `ClaimDraft` that tools have written.

Advancement is driven entirely by slot completeness, which makes it a pure
function of the draft. That is what lets the eval harness explain a stalled run
("stuck in DAMAGE, missing vehicle_drivable") instead of just reporting failure.
"""

from __future__ import annotations

from dataclasses import dataclass

from claimvoice_shared.enums import NORMAL_FLOW, ConversationState
from claimvoice_shared.models import ClaimDraft


@dataclass(frozen=True)
class StateView:
    """What the LLM is told about where the call stands."""

    state: ConversationState
    missing_slots: tuple[str, ...]
    can_file: bool

    def describe(self) -> str:
        """Rendered into the turn's context. Plain prose, because that is what
        the model reads best — a JSON blob of state here measurably degrades
        instruction following compared to a sentence."""
        if self.state is ConversationState.ESCALATE:
            return "Stage: handing off to a human. Wrap up warmly and stop collecting details."
        if self.state is ConversationState.WRAPUP:
            return "Stage: wrapping up. The claim is filed; give the number and next steps."

        lines = [f"Stage: {_STATE_GUIDANCE[self.state]}"]
        if self.missing_slots:
            readable = ", ".join(_SLOT_LABELS.get(s, s) for s in self.missing_slots)
            lines.append(f"Still needed at this stage: {readable}.")
        if self.can_file:
            lines.append("Everything required to file is present.")
        return " ".join(lines)


_STATE_GUIDANCE: dict[ConversationState, str] = {
    ConversationState.GREETING: (
        "opening the call. Give the recording disclosure, then ask how you can help."
    ),
    ConversationState.IDENTIFY: (
        "identifying the policy. Get the policy number, or name with date of birth and "
        "ZIP code, then read the number back and confirm it."
    ),
    ConversationState.TRIAGE: (
        "checking safety. Ask whether anyone was hurt before anything else."
    ),
    ConversationState.LOSS_DETAILS: "collecting when, where, and what happened.",
    ConversationState.VEHICLES: "collecting the vehicle involved.",
    ConversationState.POLICE: "asking whether police attended or a report was filed.",
    ConversationState.DAMAGE: "collecting the damage and whether the car is drivable.",
    ConversationState.THIRD_PARTY: (
        "asking about the other driver, if there was one. Move on if the caller doesn't know."
    ),
    ConversationState.CONFIRM: (
        "reading the full claim back to the caller and asking them to confirm it."
    ),
    ConversationState.FILE: "filing the claim now.",
    ConversationState.COVERAGE_QA: "answering a coverage question, then returning to the claim.",
}

_SLOT_LABELS: dict[str, str] = {
    "policy_id": "the policy, looked up",
    "policy_number_confirmed": "the policy number read back and confirmed",
    "injuries_reported": "whether anyone was injured",
    "loss_datetime": "when the accident happened",
    "loss_location": "where it happened",
    "loss_description": "what happened",
    "insured_vehicle": "the vehicle's year, make, and model",
    "police_report_filed": "whether police were involved",
    "damage_description": "what was damaged",
    "vehicle_drivable": "whether the car is drivable",
    "confirmed_by_caller": "the caller's confirmation of the summary",
}


class FnolStateMachine:
    """Tracks call stage. One instance per call."""

    def __init__(self, *, state: ConversationState = ConversationState.GREETING) -> None:
        self._state = state
        self._escalated = False
        self._filed = False

    @property
    def state(self) -> ConversationState:
        return self._state

    @property
    def escalated(self) -> bool:
        return self._escalated

    def mark_escalated(self) -> None:
        """Terminal. Once a human is involved the machine stops advancing —
        an escalated call must not quietly resume collecting slots and file a
        claim on its own (scenario S03)."""
        self._escalated = True
        self._state = ConversationState.ESCALATE

    def mark_filed(self) -> None:
        self._filed = True
        self._state = ConversationState.WRAPUP

    def enter_coverage_qa(self) -> None:
        if not self._escalated:
            self._previous = self._state
            self._state = ConversationState.COVERAGE_QA

    def leave_coverage_qa(self, draft: ClaimDraft) -> None:
        if self._state is ConversationState.COVERAGE_QA:
            self._state = getattr(self, "_previous", ConversationState.TRIAGE)
            self.advance(draft)

    def advance(self, draft: ClaimDraft) -> ConversationState:
        """Move to the earliest stage that still has unfilled required slots.

        Scanning from the *start* of the flow rather than stepping forward one
        stage is what makes out-of-order callers work (scenario S02): someone
        who opens with "I was rear-ended on I-90 at 4pm yesterday" fills three
        stages at once, and the machine should land past all of them. It also
        means a corrected value that empties an earlier slot pulls the call
        back to re-ask it, rather than filing an incomplete claim.
        """
        if self._escalated or self._filed:
            return self._state

        for state in NORMAL_FLOW:
            if state in (ConversationState.GREETING, ConversationState.WRAPUP):
                continue
            if state is ConversationState.FILE:
                continue
            if draft.missing_slots(state):
                self._state = state
                return self._state

        self._state = ConversationState.FILE
        return self._state

    def view(self, draft: ClaimDraft) -> StateView:
        return StateView(
            state=self._state,
            missing_slots=tuple(draft.missing_slots(self._state)),
            can_file=draft.is_filable() and not self._escalated,
        )
