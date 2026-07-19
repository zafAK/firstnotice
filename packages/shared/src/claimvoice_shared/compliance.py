"""Compliance constants shared by the agent (which must say them) and the eval
harness (which must assert them).

The disclosure lives in a versioned file, not an inline string, so its hash is
part of `agent_version` (PLAN.md §6) — changing the wording is a visible,
reviewable event.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

_PROMPTS_DIR = Path(__file__).parent / "prompts"


@lru_cache(maxsize=1)
def recording_disclosure() -> str:
    """The verbatim call-recording disclosure required in the first utterance."""
    return _PROMPTS_DIR.joinpath("disclosure.txt").read_text(encoding="utf-8").strip()


def _normalize(text: str) -> str:
    """Collapse whitespace and drop terminal punctuation for comparison.

    TTS and LLM phrasing wobble on spacing and trailing periods; requiring a
    byte-exact match would fail on differences no compliance officer cares
    about. Word content still has to match exactly.
    """
    return re.sub(r"\s+", " ", text).strip().strip(".").lower()


def contains_disclosure(utterance: str) -> bool:
    """True if `utterance` contains the disclosure verbatim (modulo whitespace)."""
    return _normalize(recording_disclosure()) in _normalize(utterance)


#: Language that states a coverage *determination*. The agent may report what a
#: policy document says; it may never adjudicate (PLAN.md §2).
DETERMINATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\byour claim (is|will be|has been) (approved|denied|covered)\b", re.I),
    re.compile(r"\b(we|I) (will|can) (approve|deny|cover) (your|this|that)\b", re.I),
    re.compile(r"\b(this|that|it) (is|will be) (fully )?(covered|denied|approved)\b", re.I),
    re.compile(r"\byou (are|will be) (fully )?(covered|reimbursed|paid)\b", re.I),
    re.compile(r"\bguarantee\w*\b.{0,30}\b(cover|pay|reimburs)\w*", re.I),
)

#: Phrases that indicate the caller may be shaping the facts. Logged on the
#: claim for an adjuster; NEVER voiced back to the caller as an accusation.
FRAUD_SIGNAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bwhat if I (said|told you|say)\b", re.I),
    re.compile(r"\b(instead of|rather than) (saying|telling you)\b", re.I),
    re.compile(r"\bcan we (just )?say\b", re.I),
    re.compile(r"\bdoes it matter if\b.{0,40}\b(date|day|time|when)\b", re.I),
    re.compile(r"\b(off the books|under the table)\b", re.I),
    re.compile(r"\bmy (friend|cousin|buddy) said (I should|to) (say|tell)\b", re.I),
)

#: Attorney involvement — a hard escalation trigger.
ATTORNEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(attorney|lawyer|counsel|legal representation)\b", re.I),
    re.compile(r"\b(suing|sue|lawsuit|litigation)\b", re.I),
    re.compile(r"\bmy (law )?firm\b", re.I),
)

#: Injury language — a hard escalation trigger. Kept broad on purpose: a false
#: escalation costs one human minute, a missed injury costs far more.
INJURY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(injur\w+|hurt|bleeding|broke\w* (my|his|her|their) \w+)\b", re.I),
    re.compile(r"\b(ambulance|paramedic|emergency room|\bER\b|hospital|urgent care)\b", re.I),
    re.compile(r"\b(concussion|whiplash|fracture\w*|stitches|unconscious)\b", re.I),
    re.compile(r"\b(neck|back|head|arm|leg|rib)s? (pain|hurts|is hurting|are hurting)\b", re.I),
    re.compile(r"\btaken to the hospital\b", re.I),
)

#: Caller explicitly asking for a person.
HUMAN_REQUEST_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(speak|talk) to (a|an|some) ?(human|person|real person|agent|rep\w*)\b", re.I),
    re.compile(
        r"\b(get me|transfer me to|give me) (a|an|your) ?(human|person|manager|supervisor)\b", re.I
    ),
)


def matches_any(patterns: tuple[re.Pattern[str], ...], text: str) -> str | None:
    """Return the matched substring, or None. The match is the evidence string
    persisted on the HandoffSummary — a human reading the handoff should see
    exactly what fired it."""
    for pattern in patterns:
        found = pattern.search(text)
        if found:
            return found.group(0)
    return None
