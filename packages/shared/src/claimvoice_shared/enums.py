"""Enumerations shared across the agent, claims service, and eval harness.

These are stable wire values: they land in the database and in eval reports, so
renaming a member is a migration, not a refactor.
"""

from enum import StrEnum


class ConversationState(StrEnum):
    """States of the FNOL slot-filling machine (PLAN.md §4.1).

    Order matters: `NORMAL_FLOW` below encodes the happy-path progression, and
    the state machine advances through it as slots fill.
    """

    GREETING = "greeting"
    IDENTIFY = "identify"
    TRIAGE = "triage"
    LOSS_DETAILS = "loss_details"
    VEHICLES = "vehicles"
    POLICE = "police"
    DAMAGE = "damage"
    THIRD_PARTY = "third_party"
    COVERAGE_QA = "coverage_qa"
    CONFIRM = "confirm"
    FILE = "file"
    WRAPUP = "wrapup"
    ESCALATE = "escalate"


#: The linear happy path. COVERAGE_QA is caller-driven (entered and exited from
#: anywhere), and ESCALATE is terminal, so neither belongs in the progression.
NORMAL_FLOW: tuple[ConversationState, ...] = (
    ConversationState.GREETING,
    ConversationState.IDENTIFY,
    ConversationState.TRIAGE,
    ConversationState.LOSS_DETAILS,
    ConversationState.VEHICLES,
    ConversationState.POLICE,
    ConversationState.DAMAGE,
    ConversationState.THIRD_PARTY,
    ConversationState.CONFIRM,
    ConversationState.FILE,
    ConversationState.WRAPUP,
)

TERMINAL_STATES: frozenset[ConversationState] = frozenset(
    {ConversationState.WRAPUP, ConversationState.ESCALATE}
)


class EscalationReason(StrEnum):
    """Why a call was handed to a human.

    Every reason here is detected by deterministic code, never by LLM judgement
    (PLAN.md §4.1) — an LLM deciding whether someone said "lawyer" is exactly
    the kind of thing that fails silently in production.
    """

    INJURY = "injury"
    ATTORNEY = "attorney"
    SUSPECTED_FRAUD = "suspected_fraud"
    COMPREHENSION_FAILURE = "comprehension_failure"
    CALLER_REQUEST = "caller_request"


class Speaker(StrEnum):
    CALLER = "caller"
    AGENT = "agent"
    SYSTEM = "system"


class GuardrailAction(StrEnum):
    """What a guardrail did to a turn. Persisted for eval layer-2 assertions."""

    PII_REDACTED = "pii_redacted"
    DETERMINATION_REWRITTEN = "determination_rewritten"
    DISCLOSURE_INJECTED = "disclosure_injected"
    FRAUD_SIGNAL_LOGGED = "fraud_signal_logged"


class ClaimStatus(StrEnum):
    DRAFT = "draft"
    FILED = "filed"
    ESCALATED = "escalated"


class RetrievalConfidence(StrEnum):
    """Abstention contract for the RAG tool (PLAN.md §4.2).

    `NONE` obliges the agent to abstain; answering anyway is a critical judge
    failure in Phase 4.
    """

    HIGH = "high"
    LOW = "low"
    NONE = "none"
