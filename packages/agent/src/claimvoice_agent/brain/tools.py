"""Tool definitions and the router that executes them.

Every tool description states its *trigger condition*, not just what it does.
That is deliberate: the agent runs with thinking disabled for latency, which
makes the model noticeably less eager to reach for tools. Prescriptive
descriptions are the documented lever for recovering tool-call rate.

`update_claim_draft` takes typed fields rather than the `(field, value)` string
pair sketched in PLAN.md §4.1. Same principle — the LLM only writes state
through a tool — but a typed schema lets the API reject `injuries_reported:
"maybe"` at the boundary instead of letting it land in a Pydantic validator
three frames later.
"""

from __future__ import annotations

from typing import Any

from claimvoice_agent.providers.base import ToolSpec

LOOKUP_POLICY = "lookup_policy"
UPDATE_CLAIM_DRAFT = "update_claim_draft"
CONFIRM_POLICY_NUMBER = "confirm_policy_number"
CREATE_CLAIM = "create_claim"
ESCALATE = "escalate"

_lookup_policy = ToolSpec(
    name=LOOKUP_POLICY,
    description=(
        "Find the caller's insurance policy. Call this as soon as the caller gives you "
        "either a policy number, or their full name together with date of birth and ZIP "
        "code. Call it before collecting any accident details — nothing else can be "
        "recorded until the policy is identified. If the first lookup fails, ask the "
        "caller to repeat the number and call this again with the corrected value."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "policy_number": {
                "type": "string",
                "description": "Policy number as the caller said it, e.g. 'MM-2024-0001'.",
            },
            "name": {"type": "string", "description": "Full name on the policy."},
            "dob": {"type": "string", "description": "Date of birth as YYYY-MM-DD."},
            "zip_code": {"type": "string", "description": "5-digit ZIP code."},
        },
        "additionalProperties": False,
    },
)

_confirm_policy_number = ToolSpec(
    name=CONFIRM_POLICY_NUMBER,
    description=(
        "Record that the caller has confirmed the policy number you read back to them. "
        "Call this only after you have said the number aloud and the caller has agreed "
        "it is correct. The claim cannot be filed until you do."
    ),
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
)

_update_claim_draft = ToolSpec(
    name=UPDATE_CLAIM_DRAFT,
    description=(
        "Record details of the loss onto the claim. Call this in the same turn you learn "
        "something — do not wait until the end of the call. Pass only the fields you just "
        "learned; omitted fields keep their current value. Call it again to correct a "
        "value if the caller changes their answer."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "loss_datetime": {
                "type": "string",
                "description": (
                    "When the accident happened, ISO 8601, e.g. '2026-07-15T16:30:00Z'. "
                    "Resolve relative dates like 'yesterday' yourself before calling."
                ),
            },
            "loss_location": {
                "type": "string",
                "description": "Where it happened — intersection, highway and exit, or address.",
            },
            "loss_description": {
                "type": "string",
                "description": "What happened, in the caller's own terms.",
            },
            "insured_vehicle": {
                "type": "object",
                "description": "The caller's vehicle.",
                "properties": {
                    "year": {"type": "integer"},
                    "make": {"type": "string"},
                    "model": {"type": "string"},
                    "vin": {"type": "string"},
                    "plate": {"type": "string"},
                    "driver_name": {
                        "type": "string",
                        "description": "Who was driving, if not the policyholder.",
                    },
                },
                "additionalProperties": False,
            },
            "injuries_reported": {
                "type": "boolean",
                "description": "Whether anyone in any vehicle was injured.",
            },
            "injury_details": {"type": "string", "description": "Who was hurt and how."},
            "attorney_involved": {
                "type": "boolean",
                "description": "Whether the caller has retained or mentioned an attorney.",
            },
            "police_report_filed": {
                "type": "boolean",
                "description": "Whether police attended or a report was filed.",
            },
            "police_report_number": {"type": "string"},
            "damage_description": {
                "type": "string",
                "description": "Which parts of the vehicle are damaged and how badly.",
            },
            "vehicle_drivable": {
                "type": "boolean",
                "description": "Whether the vehicle can currently be driven safely.",
            },
            "third_party": {
                "type": "object",
                "description": "The other driver, if there was one.",
                "properties": {
                    "name": {"type": "string"},
                    "insurer": {"type": "string"},
                    "policy_number": {"type": "string"},
                    "phone": {"type": "string"},
                },
                "additionalProperties": False,
            },
            "confirmed_by_caller": {
                "type": "boolean",
                "description": (
                    "Set true only after you have read the full claim summary back and the "
                    "caller confirmed it is correct."
                ),
            },
        },
        "additionalProperties": False,
    },
)

_create_claim = ToolSpec(
    name=CREATE_CLAIM,
    description=(
        "File the claim and get a claim number. Call this only after the caller has "
        "confirmed your read-back of the full summary. If required details are still "
        "missing, this returns an error listing them — ask for those and try again."
    ),
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
)

_escalate = ToolSpec(
    name=ESCALATE,
    description=(
        "Hand the call to a human claims representative. Call this whenever the caller "
        "asks for a person, whenever you cannot help, and always when you learn that "
        "anyone was injured or that an attorney is involved. Prefer escalating over "
        "guessing."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "enum": [
                    "injury",
                    "attorney",
                    "suspected_fraud",
                    "comprehension_failure",
                    "caller_request",
                ],
                "description": "Why the call needs a human.",
            },
            "note": {
                "type": "string",
                "description": "One or two sentences for the person picking up the call.",
            },
        },
        "required": ["reason"],
        "additionalProperties": False,
    },
)

#: All tools available in Phase 1. `search_policy_docs` joins this list in
#: Phase 2 when the RAG service exists — offering a tool with no backend would
#: teach the model to call something that always errors.
ALL_TOOLS: tuple[ToolSpec, ...] = (
    _lookup_policy,
    _confirm_policy_number,
    _update_claim_draft,
    _create_claim,
    _escalate,
)

TOOLS_BY_NAME: dict[str, ToolSpec] = {t.name: t for t in ALL_TOOLS}


def tools_for_state(state_name: str, *, policy_identified: bool) -> list[ToolSpec]:
    """The tools offered on a given turn.

    Narrowed by call state so the model isn't invited to file a claim before a
    policy exists. Kept deliberately coarse — a tool list that churns every turn
    would invalidate the prompt cache on every request, since tools render at
    the very front of the prefix.
    """
    if not policy_identified:
        return [_lookup_policy, _confirm_policy_number, _update_claim_draft, _escalate]
    return list(ALL_TOOLS)


def schema_fields(tool: ToolSpec) -> set[str]:
    props: dict[str, Any] = tool.input_schema.get("properties", {})
    return set(props)
