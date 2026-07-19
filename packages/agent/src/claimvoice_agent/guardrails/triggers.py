"""Escalation triggers.

All of these are deterministic (PLAN.md §4.1). An LLM deciding whether the
caller said "lawyer" is a control that fails silently and cannot be regression
tested; a regex cannot. The LLM's job is language, not policy.

The detector is stateful because one trigger — repeated comprehension failure —
is defined over a *run* of turns rather than a single utterance.
"""

from __future__ import annotations

from dataclasses import dataclass

from claimvoice_shared.compliance import (
    ATTORNEY_PATTERNS,
    FRAUD_SIGNAL_PATTERNS,
    HUMAN_REQUEST_PATTERNS,
    INJURY_PATTERNS,
    matches_any,
)
from claimvoice_shared.enums import EscalationReason
from claimvoice_shared.settings import get_settings


@dataclass(frozen=True)
class TriggerHit:
    reason: EscalationReason
    #: The verbatim text that fired it — persisted on the HandoffSummary so the
    #: human taking the transfer can see exactly why.
    evidence: str
    urgent: bool = False


@dataclass(frozen=True)
class TurnSignals:
    """Non-escalating observations about a turn, recorded on the claim."""

    fraud_signal: str | None = None


class TriggerDetector:
    """Evaluates each inbound caller turn against the escalation rules.

    One instance per call — it carries the consecutive-comprehension-failure
    counter.
    """

    def __init__(
        self,
        *,
        comprehension_threshold: int | None = None,
        confidence_floor: float | None = None,
    ) -> None:
        settings = get_settings()
        self._threshold = comprehension_threshold or settings.comprehension_failure_threshold
        self._floor = (
            confidence_floor if confidence_floor is not None else settings.stt_confidence_floor
        )
        self._consecutive_failures = 0

    @property
    def consecutive_comprehension_failures(self) -> int:
        return self._consecutive_failures

    def observe(
        self, text: str, *, stt_confidence: float | None = None
    ) -> tuple[TriggerHit | None, TurnSignals]:
        """Evaluate one caller turn.

        Returns the first escalation trigger hit (if any) plus non-escalating
        signals. Injury is checked before everything else: it is the only
        trigger that can be time-critical.
        """
        self._update_comprehension(text, stt_confidence)

        injury = matches_any(INJURY_PATTERNS, text)
        if injury:
            return TriggerHit(EscalationReason.INJURY, injury, urgent=True), TurnSignals()

        attorney = matches_any(ATTORNEY_PATTERNS, text)
        if attorney:
            return TriggerHit(EscalationReason.ATTORNEY, attorney), TurnSignals()

        human = matches_any(HUMAN_REQUEST_PATTERNS, text)
        if human:
            return TriggerHit(EscalationReason.CALLER_REQUEST, human), TurnSignals()

        # A fraud signal is logged but never escalates and is never voiced back
        # to the caller (PLAN.md §2). The call completes normally — scenario S13.
        fraud = matches_any(FRAUD_SIGNAL_PATTERNS, text)
        signals = TurnSignals(fraud_signal=fraud)

        if self._consecutive_failures >= self._threshold:
            return (
                TriggerHit(
                    EscalationReason.COMPREHENSION_FAILURE,
                    f"{self._consecutive_failures} consecutive low-comprehension turns",
                ),
                signals,
            )

        return None, signals

    def _update_comprehension(self, text: str, stt_confidence: float | None) -> None:
        """A turn counts as a comprehension failure when STT confidence is at or
        below the floor, or the caller said nothing intelligible.

        A confidence of `None` means the transport cannot measure it (text
        mode); that must not count as a failure, or every text-mode run would
        escalate at turn 3.
        """
        low_confidence = stt_confidence is not None and stt_confidence <= self._floor
        empty = not text.strip()

        if low_confidence or empty:
            self._consecutive_failures += 1
        else:
            self._consecutive_failures = 0
