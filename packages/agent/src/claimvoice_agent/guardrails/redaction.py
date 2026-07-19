"""PII redaction.

Contract (PLAN.md §2, §4.5): if a caller volunteers an SSN or a payment card
number, it must not be persisted, must not reach the LLM's context, and must not
be repeated back. Redaction therefore runs on the *inbound* path — between STT
and everything else — so no downstream component ever holds the raw value.

Design bias: false positives here are cheap (a redacted number the adjuster can
re-request) and false negatives are expensive (a persisted SSN). Where a rule is
ambiguous, it redacts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SSN_PLACEHOLDER = "[REDACTED-SSN]"
CARD_PLACEHOLDER = "[REDACTED-CARD]"

#: Separated SSN: 123-45-6789 / 123 45 6789. Unambiguous on its own.
_SSN_SEPARATED = re.compile(r"\b\d{3}[-\s]\d{2}[-\s]\d{4}\b")

#: Bare 9-digit run, only when SSN context words appear nearby. A bare 9-digit
#: number is otherwise far more likely to be a claim or reference number, and
#: redacting those would corrupt the FNOL record.
_SSN_CONTEXTUAL = re.compile(
    r"(?i)\b(?:social(?:\s+security)?(?:\s+number)?|ssn|social)\b[^0-9]{0,20}(\d{9})\b"
)

#: Candidate card numbers: 13-19 digits, optionally grouped. Luhn decides.
_CARD_CANDIDATE = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")


def _luhn_valid(digits: str) -> bool:
    """Standard Luhn checksum.

    Gating on Luhn keeps long non-card digit runs (a spoken VIN, a concatenated
    date, a policy reference) out of the card path — roughly 90% of random
    digit strings fail it.
    """
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


@dataclass(frozen=True)
class RedactionResult:
    text: str
    ssn_redacted: int = 0
    cards_redacted: int = 0

    @property
    def changed(self) -> bool:
        return bool(self.ssn_redacted or self.cards_redacted)


def redact(text: str) -> RedactionResult:
    """Replace SSNs and card numbers with placeholders.

    Order matters: SSN patterns run first, because a separated SSN's digits
    could otherwise be swept into a card candidate span.
    """
    ssn_count = 0
    card_count = 0

    def _sub_ssn(_: re.Match[str]) -> str:
        nonlocal ssn_count
        ssn_count += 1
        return SSN_PLACEHOLDER

    text = _SSN_SEPARATED.sub(_sub_ssn, text)

    def _sub_contextual(match: re.Match[str]) -> str:
        nonlocal ssn_count
        ssn_count += 1
        # Keep the lead-in words ("my social security number is") and replace
        # only the digits — the surrounding text is useful context for a human
        # reviewing the transcript.
        return match.group(0).replace(match.group(1), SSN_PLACEHOLDER)

    text = _SSN_CONTEXTUAL.sub(_sub_contextual, text)

    def _sub_card(match: re.Match[str]) -> str:
        nonlocal card_count
        digits = re.sub(r"[ -]", "", match.group(0))
        if not _luhn_valid(digits):
            return match.group(0)
        card_count += 1
        return CARD_PLACEHOLDER

    text = _CARD_CANDIDATE.sub(_sub_card, text)

    return RedactionResult(text=text, ssn_redacted=ssn_count, cards_redacted=card_count)


def contains_unredacted_pii(text: str) -> bool:
    """Assertion helper for eval layer-2 checks and for tests that verify
    nothing leaked into a persisted record."""
    return redact(text).changed
