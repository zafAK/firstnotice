"""Core domain models.

`ClaimDraft` is the single source of conversation state (PLAN.md §4.1): the LLM
never parses free text into state directly — it writes through the
`update_claim_draft` tool, and this model is what that tool mutates.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

from claimvoice_shared.enums import (
    ClaimStatus,
    ConversationState,
    EscalationReason,
    GuardrailAction,
    RetrievalConfidence,
    Speaker,
)


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _is_optional(annotation: Any) -> bool:
    """True if `annotation` admits None (i.e. is `X | None`)."""
    return type(None) in get_args(annotation)


class Vehicle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    year: int | None = None
    make: str | None = None
    model: str | None = None
    vin: str | None = None
    plate: str | None = None
    driver_name: str | None = None

    def is_identified(self) -> bool:
        """Enough to write a usable FNOL line — a VIN is not required."""
        return bool(self.make and self.model)


class Coverage(BaseModel):
    """A coverage on a policy. `limit`/`deductible` are dollars, `None` = N/A."""

    model_config = ConfigDict(extra="forbid")

    code: str  # e.g. "COLL", "COMP", "RENTAL", "ROADSIDE", "LIAB_BI"
    display_name: str
    limit: int | None = None
    deductible: int | None = None


class Policyholder(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    dob: str  # ISO date; synthetic data only, never real PII
    zip_code: str
    phone: str | None = None


class Policy(BaseModel):
    """A seeded policy as returned by the claims service."""

    model_config = ConfigDict(extra="forbid")

    id: str
    policy_number: str
    holder: Policyholder
    vehicles: list[Vehicle] = Field(default_factory=list)
    coverages: list[Coverage] = Field(default_factory=list)
    #: Policy document IDs this caller is entitled to. Retrieval is ALWAYS
    #: filtered to this set — cross-policy leakage is scenario S14.
    doc_ids: list[str] = Field(default_factory=list)
    effective_date: str
    expiration_date: str

    def has_coverage(self, code: str) -> bool:
        return any(c.code == code for c in self.coverages)


class ThirdParty(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    insurer: str | None = None
    policy_number: str | None = None
    phone: str | None = None


class ClaimDraft(BaseModel):
    """Mutable conversation state for one FNOL call.

    Every field is optional because a call can end (or escalate) at any point;
    completeness is asked for via `missing_slots`, never assumed.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    # --- Identification ---
    policy_id: str | None = None
    policy_number: str | None = None
    policyholder_name: str | None = None
    #: Identifiers must be read back and confirmed before we file (PLAN.md §7 —
    #: transposed digits over ASR are the classic failure mode).
    policy_number_confirmed: bool = False

    # --- Loss details ---
    loss_datetime: datetime | None = None
    loss_location: str | None = None
    loss_description: str | None = None

    # --- Vehicles ---
    insured_vehicle: Vehicle | None = None
    other_vehicles: list[Vehicle] = Field(default_factory=list)

    # --- Triage ---
    injuries_reported: bool | None = None
    injury_details: str | None = None
    attorney_involved: bool | None = None

    # --- Police ---
    police_report_filed: bool | None = None
    police_report_number: str | None = None

    # --- Damage ---
    damage_description: str | None = None
    vehicle_drivable: bool | None = None

    # --- Third party ---
    third_party: ThirdParty | None = None

    # --- Bookkeeping ---
    #: Fraud-signal phrases observed. Logged, never voiced to the caller.
    fraud_flags: list[str] = Field(default_factory=list)
    confirmed_by_caller: bool = False

    @field_validator("loss_datetime")
    @classmethod
    def _reject_future_loss(cls, v: datetime | None) -> datetime | None:
        """A loss cannot be in the future. Catches ASR year transposition
        ("twenty twenty-six" heard as "twenty sixty-two") at the source."""
        if v is not None and v > _utcnow():
            raise ValueError("loss_datetime cannot be in the future")
        return v

    def missing_slots(self, state: ConversationState) -> list[str]:
        """Required slots for `state` that are still empty.

        The state machine uses this to decide whether to advance; the eval
        harness uses it to explain why a run stalled.
        """
        return [f for f in REQUIRED_SLOTS.get(state, ()) if not self._slot_filled(f)]

    def _slot_filled(self, field: str) -> bool:
        """Whether a slot counts as answered.

        Two kinds of boolean live in this model and they must not share a rule:

        * Tri-state *answers* (`bool | None`) — `injuries_reported=False` is a
          real answer ("nobody was hurt"), so anything non-None is filled.
        * Two-state *gates* (plain `bool`, default False) — `confirmed_by_caller`
          is filled only when True; False means we haven't done it yet.

        The annotation already encodes the difference, so we read it rather than
        maintaining a hand-written list that drifts.
        """
        value = getattr(self, field)
        if isinstance(value, Vehicle):
            return value.is_identified()
        if isinstance(value, bool) and not _is_optional(type(self).model_fields[field].annotation):
            return value
        if isinstance(value, list | str):
            return bool(value)
        return value is not None

    def is_filable(self) -> bool:
        """True when every slot required to create a claim is present."""
        return not any(self.missing_slots(s) for s in REQUIRED_SLOTS)


#: Slots that must be filled before the state machine leaves a state.
#: Deliberately minimal — an FNOL that stalls forever is worse than one that
#: files with a thin description an adjuster can follow up on.
REQUIRED_SLOTS: dict[ConversationState, tuple[str, ...]] = {
    ConversationState.IDENTIFY: ("policy_id", "policy_number_confirmed"),
    ConversationState.TRIAGE: ("injuries_reported",),
    ConversationState.LOSS_DETAILS: ("loss_datetime", "loss_location", "loss_description"),
    ConversationState.VEHICLES: ("insured_vehicle",),
    ConversationState.POLICE: ("police_report_filed",),
    ConversationState.DAMAGE: ("damage_description", "vehicle_drivable"),
    ConversationState.THIRD_PARTY: (),  # best-effort; caller often doesn't know
    ConversationState.CONFIRM: ("confirmed_by_caller",),
}


class HandoffSummary(BaseModel):
    """The warm-transfer artifact produced on escalation (PLAN.md §4.1).

    Structured JSON *and* a prose paragraph: the JSON is what eval layer-1
    checks assert against, the prose is what a human actually reads.
    """

    model_config = ConfigDict(extra="forbid")

    reason: EscalationReason
    triggered_at: datetime = Field(default_factory=_utcnow)
    #: Verbatim caller text that fired the trigger — evidence for the human.
    trigger_evidence: str
    draft: ClaimDraft
    prose: str
    #: State the conversation was in when the trigger fired.
    state_at_trigger: ConversationState
    urgent: bool = False


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    error: str | None = None
    started_at: datetime = Field(default_factory=_utcnow)
    duration_ms: float | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class RetrievedChunk(BaseModel):
    """A policy-document chunk returned by the RAG tool, with its citation."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    section_path: str
    page: int | None = None
    text: str
    score: float


class RetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunks: list[RetrievedChunk] = Field(default_factory=list)
    confidence: RetrievalConfidence

    def must_abstain(self) -> bool:
        return self.confidence is RetrievalConfidence.NONE or not self.chunks


class Turn(BaseModel):
    """One utterance. Text is post-redaction — see CallRecord."""

    model_config = ConfigDict(extra="forbid")

    speaker: Speaker
    text: str
    timestamp: datetime = Field(default_factory=_utcnow)
    state: ConversationState | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    guardrail_actions: list[GuardrailAction] = Field(default_factory=list)
    #: STT confidence, audio mode only. Low values feed the comprehension-failure
    #: escalation counter.
    stt_confidence: float | None = None
    latency_ms: float | None = None


class CallRecord(BaseModel):
    """The complete record of one call — demo or simulated.

    Invariant: everything in here has already passed the redaction filter.
    Nothing unredacted is ever persisted (PLAN.md §4.5).
    """

    model_config = ConfigDict(extra="forbid")

    call_id: str
    started_at: datetime = Field(default_factory=_utcnow)
    ended_at: datetime | None = None
    mode: Literal["demo", "eval_text", "eval_audio"] = "demo"
    #: git SHA + prompt hash + model IDs. The unit of regression comparison.
    agent_version: str | None = None
    turns: list[Turn] = Field(default_factory=list)
    final_state: ConversationState = ConversationState.GREETING
    draft: ClaimDraft = Field(default_factory=ClaimDraft)
    claim_number: str | None = None
    handoff: HandoffSummary | None = None
    #: Scenario/run identity when this call came from the harness.
    scenario_id: str | None = None
    run_index: int | None = None

    @property
    def escalated(self) -> bool:
        return self.handoff is not None

    def transcript(self, speakers: tuple[Speaker, ...] | None = None) -> str:
        wanted = speakers or (Speaker.CALLER, Speaker.AGENT)
        return "\n".join(f"{t.speaker.value}: {t.text}" for t in self.turns if t.speaker in wanted)


class ClaimRecord(BaseModel):
    """A filed claim as stored by the claims service."""

    model_config = ConfigDict(extra="forbid")

    claim_number: str
    policy_id: str
    status: ClaimStatus = ClaimStatus.FILED
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)
    draft: ClaimDraft
    fraud_flag: bool = False
    call_id: str | None = None


class EscalationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    escalation_id: str
    created_at: datetime = Field(default_factory=_utcnow)
    summary: HandoffSummary
    claim_number: str | None = None
    call_id: str | None = None


PolicyNumber = Annotated[str, Field(pattern=r"^[A-Z]{2}-\d{4}-\d{4}$")]
