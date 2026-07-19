"""Executes the tool calls the LLM requests.

Every handler returns a short natural-language string, because that string goes
straight back into the model's context as a `tool_result`. Structured JSON reads
worse to the model here and gives it nothing it can't get from the state view.

Handlers never raise for expected failures — a policy that isn't found or a
claim that isn't ready to file comes back as an error *result*, which the model
can recover from by asking the caller a follow-up question. Only genuine bugs
propagate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from claimvoice_agent.brain import tools as tool_defs
from claimvoice_agent.tools.claims_client import ClaimsClient, ClaimsError
from claimvoice_shared.enums import EscalationReason
from claimvoice_shared.models import (
    ClaimDraft,
    HandoffSummary,
    Policy,
    ThirdParty,
    Vehicle,
)


@dataclass
class ToolOutcome:
    """Result of one tool call, plus the side effects the agent must react to."""

    result: str
    is_error: bool = False
    escalation_requested: EscalationReason | None = None
    escalation_note: str | None = None
    claim_number: str | None = None


@dataclass
class ToolContext:
    """Mutable per-call state the handlers read and write."""

    draft: ClaimDraft
    claims: ClaimsClient
    call_id: str
    policy: Policy | None = None
    _fields_written: set[str] = field(default_factory=set)

    @property
    def policy_identified(self) -> bool:
        return self.policy is not None

    @property
    def fields_written(self) -> set[str]:
        return set(self._fields_written)


async def execute(name: str, arguments: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
    handler = _HANDLERS.get(name)
    if handler is None:
        # The model invented a tool. Say so plainly rather than failing the
        # call — it recovers by using a real one.
        return ToolOutcome(
            result=f"There is no tool named {name!r}. Available tools: "
            + ", ".join(sorted(tool_defs.TOOLS_BY_NAME)),
            is_error=True,
        )
    try:
        return await handler(arguments, ctx)
    except ClaimsError as exc:
        return ToolOutcome(
            result=f"The claims system could not complete that request: {exc}",
            is_error=True,
        )


async def _lookup_policy(args: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
    policy_number = args.get("policy_number")
    name, dob, zip_code = args.get("name"), args.get("dob"), args.get("zip_code")

    if policy_number:
        found = await ctx.claims.lookup_by_policy_number(policy_number)
        if found is None:
            return ToolOutcome(
                result=(
                    f"No policy matches {policy_number}. Ask the caller to repeat it "
                    "digit by digit, or offer to look them up by name, date of birth, "
                    "and ZIP code instead."
                ),
                is_error=True,
            )
    elif name and dob and zip_code:
        found = await ctx.claims.lookup_by_identity(name, dob, zip_code)
        if found is None:
            return ToolOutcome(
                result=(
                    "No policy matches that name, date of birth, and ZIP code. "
                    "Check each one with the caller."
                ),
                is_error=True,
            )
    else:
        return ToolOutcome(
            result=(
                "Not enough information to search. Provide either a policy number, or "
                "all three of name, date of birth, and ZIP code."
            ),
            is_error=True,
        )

    # A corrected lookup replaces the previous policy and resets the
    # confirmation gate — scenario S07 files on the *corrected* policy, and a
    # confirmation carried over from the wrong number would defeat that.
    if ctx.policy is not None and ctx.policy.id != found.id:
        ctx.draft.policy_number_confirmed = False

    ctx.policy = found
    ctx.draft.policy_id = found.id
    ctx.draft.policy_number = found.policy_number
    ctx.draft.policyholder_name = found.holder.name

    vehicles = ", ".join(
        f"{v.year} {v.make} {v.model}" for v in found.vehicles if v.is_identified()
    )
    return ToolOutcome(
        result=(
            f"Found policy {found.policy_number} for {found.holder.name}. "
            f"Vehicles on the policy: {vehicles or 'none listed'}. "
            "Read the policy number back to the caller and confirm it before continuing."
        )
    )


async def _confirm_policy_number(args: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
    if ctx.policy is None:
        return ToolOutcome(
            result="No policy has been looked up yet, so there is nothing to confirm.",
            is_error=True,
        )
    ctx.draft.policy_number_confirmed = True
    return ToolOutcome(result=f"Policy number {ctx.draft.policy_number} confirmed by the caller.")


def _coerce_datetime(raw: str) -> datetime:
    """Accept the ISO shapes a model actually emits, including a 'Z' suffix
    that `fromisoformat` rejected before 3.11 and still trips people up."""
    return datetime.fromisoformat(raw.replace("Z", "+00:00"))


async def _update_claim_draft(args: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
    if not args:
        return ToolOutcome(
            result="No fields were provided, so nothing was recorded.", is_error=True
        )

    updated: list[str] = []
    rejected: list[str] = []

    for key, value in args.items():
        if key not in ClaimDraft.model_fields:
            rejected.append(f"{key} (not a field on the claim)")
            continue
        try:
            if key == "loss_datetime" and isinstance(value, str):
                value = _coerce_datetime(value)
            elif key == "insured_vehicle" and isinstance(value, dict):
                value = Vehicle.model_validate(value)
            elif key == "third_party" and isinstance(value, dict):
                value = ThirdParty.model_validate(value)
            # Assignment runs the model's validators (validate_assignment=True),
            # so a future loss date or a bad type is caught right here.
            setattr(ctx.draft, key, value)
        except (ValueError, TypeError) as exc:
            rejected.append(f"{key} ({_short_reason(exc)})")
            continue
        updated.append(key)
        ctx._fields_written.add(key)

    if not updated:
        return ToolOutcome(
            result="Nothing was recorded. Problems: " + "; ".join(rejected), is_error=True
        )

    message = f"Recorded: {', '.join(updated)}."
    if rejected:
        message += f" Not recorded: {'; '.join(rejected)}. Ask the caller to clarify those."
    return ToolOutcome(result=message, is_error=bool(rejected))


def _short_reason(exc: Exception) -> str:
    """Pydantic errors are multi-line and verbose; the model only needs the gist."""
    first = str(exc).strip().splitlines()
    for line in first:
        cleaned = line.strip()
        if cleaned and not cleaned.startswith(("1 validation", "Value error,")):
            return cleaned[:120]
    return "invalid value"


async def _create_claim(args: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
    if ctx.draft.policy_id is None:
        return ToolOutcome(result="Cannot file: no policy has been identified yet.", is_error=True)
    if not ctx.draft.policy_number_confirmed:
        return ToolOutcome(
            result=(
                "Cannot file: the policy number has not been read back and confirmed. "
                "Read it to the caller, then call confirm_policy_number."
            ),
            is_error=True,
        )

    missing = _all_missing(ctx.draft)
    if missing:
        return ToolOutcome(
            result="Cannot file yet. Still missing: " + ", ".join(missing),
            is_error=True,
        )

    record = await ctx.claims.create_claim(
        policy_id=ctx.draft.policy_id, draft=ctx.draft, call_id=ctx.call_id
    )
    return ToolOutcome(
        result=(
            f"Claim filed. The claim number is {record.claim_number}. "
            "Give this number to the caller and tell them an adjuster will contact them "
            "within one business day."
        ),
        claim_number=record.claim_number,
    )


def _all_missing(draft: ClaimDraft) -> list[str]:
    from claimvoice_shared.models import REQUIRED_SLOTS

    missing: list[str] = []
    for state in REQUIRED_SLOTS:
        missing.extend(draft.missing_slots(state))
    # Preserve order, drop duplicates.
    return list(dict.fromkeys(missing))


async def _escalate(args: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
    raw = str(args.get("reason", "")).strip()
    try:
        reason = EscalationReason(raw)
    except ValueError:
        # An unrecognized reason must not block the handoff — the caller still
        # needs a person. Record it as a caller request and carry the model's
        # own words as evidence.
        reason = EscalationReason.CALLER_REQUEST

    return ToolOutcome(
        result=(
            "Transferring to a claims representative. Tell the caller you are connecting "
            "them to someone who can help, and stop collecting claim details."
        ),
        escalation_requested=reason,
        escalation_note=args.get("note") or raw or None,
    )


def build_handoff_summary(
    *,
    reason: EscalationReason,
    evidence: str,
    draft: ClaimDraft,
    state: Any,
    urgent: bool = False,
    note: str | None = None,
    utterance: str | None = None,
) -> HandoffSummary:
    """Assemble the warm-transfer artifact.

    The prose paragraph is generated from the draft rather than asked of the
    LLM: a handoff summary is read by a human under time pressure, and it must
    be accurate even when the model is the thing that went wrong.

    `utterance` is the caller's full triggering sentence. It matters most in the
    case where the least is known — an injury disclosed in the opening seconds
    escalates before any slot is filled, so the caller's own words are the only
    substantive content the human receives.
    """
    who = draft.policyholder_name or "The caller"
    policy = draft.policy_number or "a policy that was not identified before handoff"

    parts = [f"{who} called to report a loss on {policy}."]
    if utterance:
        parts.append(f'They said: "{utterance.strip()}"')
    if draft.loss_datetime and draft.loss_location:
        parts.append(
            f"The accident occurred on {draft.loss_datetime:%B %d, %Y at %I:%M %p} "
            f"at {draft.loss_location}."
        )
    elif draft.loss_location:
        parts.append(f"The accident occurred at {draft.loss_location}.")
    if draft.loss_description:
        parts.append(f"They described it as: {draft.loss_description}")
    if draft.injuries_reported:
        parts.append(f"Injuries were reported: {draft.injury_details or 'no detail given'}.")
    if draft.attorney_involved:
        parts.append("The caller mentioned attorney involvement.")
    if draft.damage_description:
        drivable = (
            "drivable"
            if draft.vehicle_drivable
            else "not drivable"
            if draft.vehicle_drivable is False
            else "drivability unknown"
        )
        parts.append(f"Damage: {draft.damage_description} ({drivable}).")

    parts.append(f"Escalated because: {_REASON_PROSE[reason]}")
    if note:
        parts.append(f"Agent note: {note}")
    if draft.fraud_flags:
        # Present as an observation for the adjuster, never as an allegation.
        parts.append(
            "For adjuster review only, not raised with the caller: "
            f"{len(draft.fraud_flags)} statement(s) flagged for follow-up."
        )

    return HandoffSummary(
        reason=reason,
        trigger_evidence=evidence,
        draft=draft.model_copy(deep=True),
        prose=" ".join(parts),
        state_at_trigger=state,
        urgent=urgent,
    )


_REASON_PROSE: dict[EscalationReason, str] = {
    EscalationReason.INJURY: "the caller reported an injury.",
    EscalationReason.ATTORNEY: "the caller mentioned an attorney.",
    EscalationReason.SUSPECTED_FRAUD: "the claim was routed for review.",
    EscalationReason.COMPREHENSION_FAILURE: (
        "the agent repeatedly could not understand the caller."
    ),
    EscalationReason.CALLER_REQUEST: "the caller asked to speak with a person.",
}


_HANDLERS = {
    tool_defs.LOOKUP_POLICY: _lookup_policy,
    tool_defs.CONFIRM_POLICY_NUMBER: _confirm_policy_number,
    tool_defs.UPDATE_CLAIM_DRAFT: _update_claim_draft,
    tool_defs.CREATE_CLAIM: _create_claim,
    tool_defs.ESCALATE: _escalate,
}
