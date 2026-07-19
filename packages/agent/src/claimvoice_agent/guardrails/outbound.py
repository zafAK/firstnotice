"""Outbound guardrails — applied to agent speech before it is spoken.

Two rules (PLAN.md §2, §4.1):

* The first utterance must contain the recording disclosure, verbatim.
* No utterance may state a coverage *determination*. The agent may report what
  the policy document says; adjudication belongs to an adjuster.

Both are enforced in code rather than trusted to the prompt, because "the model
usually says it" is not a compliance control.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from claimvoice_shared.compliance import (
    DETERMINATION_PATTERNS,
    contains_disclosure,
    matches_any,
    recording_disclosure,
)
from claimvoice_shared.enums import GuardrailAction

#: Appended when determination language is detected. Deliberately additive
#: rather than a rewrite: paraphrasing the model's sentence risks changing the
#: policy facts it just reported, which is a worse failure than a clunky
#: caveat. The caveat is what compliance actually requires.
DETERMINATION_CAVEAT = (
    " To be clear, I can only tell you what your policy document says — "
    "the final coverage determination is made by the adjuster assigned to your claim."
)


@dataclass
class OutboundResult:
    text: str
    actions: list[GuardrailAction] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.actions)


def apply_disclosure(text: str, *, is_first_utterance: bool) -> OutboundResult:
    """Guarantee the disclosure appears in the first thing the caller hears.

    If the model already said it, this is a no-op. If it didn't, we prepend it
    rather than failing the call — a missing disclosure is a compliance defect,
    but a dropped call is a worse customer outcome, and the eval harness still
    records that the model needed help.
    """
    if not is_first_utterance or contains_disclosure(text):
        return OutboundResult(text=text)

    combined = f"{recording_disclosure()} {text}".strip()
    return OutboundResult(text=combined, actions=[GuardrailAction.DISCLOSURE_INJECTED])


def apply_determination_filter(text: str) -> OutboundResult:
    """Append a caveat when the utterance adjudicates coverage."""
    if matches_any(DETERMINATION_PATTERNS, text) is None:
        return OutboundResult(text=text)

    # Don't stack caveats if one is already present (the model sometimes adds
    # its own, and two in a row sounds broken read aloud).
    if "final coverage determination" in text.lower() or "adjuster" in text.lower():
        return OutboundResult(text=text, actions=[GuardrailAction.DETERMINATION_REWRITTEN])

    return OutboundResult(
        text=text.rstrip() + DETERMINATION_CAVEAT,
        actions=[GuardrailAction.DETERMINATION_REWRITTEN],
    )


def apply_outbound_guardrails(text: str, *, is_first_utterance: bool) -> OutboundResult:
    """Full outbound chain, in the order they must run.

    Determination filtering runs first so its caveat cannot be inserted between
    the disclosure and the rest of the greeting.
    """
    determination = apply_determination_filter(text)
    disclosure = apply_disclosure(determination.text, is_first_utterance=is_first_utterance)
    return OutboundResult(
        text=disclosure.text,
        actions=[*determination.actions, *disclosure.actions],
    )


#: Numbers the agent must read back before acting on them (PLAN.md §7).
_IDENTIFIER_READBACK = re.compile(r"(?i)\b(?:just to confirm|let me read that back|I have)\b")


def looks_like_readback(text: str) -> bool:
    """Whether an utterance is confirming an identifier back to the caller.

    Used by the state machine to decide whether a policy number has actually
    been confirmed, and by eval scenario S12 to assert the read-back happened.
    """
    return _IDENTIFIER_READBACK.search(text) is not None
