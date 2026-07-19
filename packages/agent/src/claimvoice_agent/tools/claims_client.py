"""HTTP client for the claims service.

The agent talks to claims over HTTP even when both run in one process. That is
deliberate: the eval harness's layer-1 checks assert against the same REST
surface, so "what the agent wrote" and "what the harness reads" cannot drift
apart into two code paths.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import httpx

from claimvoice_shared.models import (
    CallRecord,
    ClaimDraft,
    ClaimRecord,
    EscalationRecord,
    HandoffSummary,
    Policy,
)
from claimvoice_shared.settings import get_settings


class ClaimsError(RuntimeError):
    """A claims-service call failed in a way the agent must handle.

    Kept distinct from httpx errors so the tool router can turn it into a
    `tool_result` with `is_error=True` (which the model can recover from)
    rather than crashing the call.
    """


class ClaimsClient:
    def __init__(
        self, *, base_url: str | None = None, client: httpx.AsyncClient | None = None
    ) -> None:
        self._base_url = (base_url or get_settings().claims_api_url).rstrip("/")
        # Short timeout: this sits inside a voice turn with a 1.8s p95 budget.
        # Waiting 30s on a hung claims service is never the right answer — fail
        # fast and let the agent tell the caller it is having trouble.
        self._client = client or httpx.AsyncClient(timeout=5.0)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> ClaimsClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self._base_url}{path}"
        try:
            response = await self._client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            raise ClaimsError(f"claims service unreachable: {exc}") from exc

        if response.status_code == 404:
            return None
        if response.status_code >= 400:
            raise ClaimsError(
                f"claims service returned {response.status_code}: {response.text[:200]}"
            )
        return response.json()

    # ---------------- Policies ----------------

    async def lookup_by_policy_number(self, policy_number: str) -> Policy | None:
        data = await self._request(
            "GET", "/policies/lookup", params={"policy_number": policy_number}
        )
        return Policy.model_validate(data) if data else None

    async def lookup_by_identity(self, name: str, dob: str, zip_code: str) -> Policy | None:
        data = await self._request(
            "GET", "/policies/lookup", params={"name": name, "dob": dob, "zip": zip_code}
        )
        return Policy.model_validate(data) if data else None

    async def get_policy(self, policy_id: str) -> Policy | None:
        data = await self._request("GET", f"/policies/{policy_id}")
        return Policy.model_validate(data) if data else None

    # ---------------- Claims ----------------

    async def create_claim(
        self, *, policy_id: str, draft: ClaimDraft, call_id: str | None = None
    ) -> ClaimRecord:
        data = await self._request(
            "POST",
            "/claims",
            json={
                "policy_id": policy_id,
                "draft": draft.model_dump(mode="json"),
                "call_id": call_id,
            },
        )
        if data is None:
            raise ClaimsError(f"cannot file a claim: policy {policy_id} not found")
        return ClaimRecord.model_validate(data)

    async def get_claim(self, claim_number: str) -> ClaimRecord | None:
        data = await self._request("GET", f"/claims/{claim_number}")
        return ClaimRecord.model_validate(data) if data else None

    async def list_claims(
        self, *, since: datetime | None = None, call_id: str | None = None
    ) -> list[ClaimRecord]:
        params: dict[str, Any] = {}
        if since is not None:
            params["since"] = since.isoformat()
        if call_id is not None:
            params["call_id"] = call_id
        data = await self._request("GET", "/claims", params=params) or []
        return [ClaimRecord.model_validate(c) for c in data]

    # ---------------- Calls ----------------

    async def save_call(self, record: CallRecord) -> CallRecord:
        """Persist (or update) a call transcript.

        The record must already be redacted — this is the last stop before the
        database, not the place to start sanitizing (PLAN.md §4.5).
        """
        data = await self._request(
            "PUT", f"/calls/{record.call_id}", json=record.model_dump(mode="json")
        )
        if data is None:
            raise ClaimsError(f"call {record.call_id} could not be saved")
        return CallRecord.model_validate(data)

    async def get_call(self, call_id: str) -> CallRecord | None:
        data = await self._request("GET", f"/calls/{call_id}")
        return CallRecord.model_validate(data) if data else None

    async def list_calls(
        self,
        *,
        since: datetime | None = None,
        scenario_id: str | None = None,
        agent_version: str | None = None,
    ) -> list[CallRecord]:
        params: dict[str, Any] = {}
        if since is not None:
            params["since"] = since.isoformat()
        if scenario_id is not None:
            params["scenario_id"] = scenario_id
        if agent_version is not None:
            params["agent_version"] = agent_version
        data = await self._request("GET", "/calls", params=params) or []
        return [CallRecord.model_validate(c) for c in data]

    # ---------------- Escalations ----------------

    async def create_escalation(
        self,
        *,
        summary: HandoffSummary,
        claim_number: str | None = None,
        call_id: str | None = None,
    ) -> EscalationRecord:
        data = await self._request(
            "POST",
            "/escalations",
            json={
                "summary": summary.model_dump(mode="json"),
                "claim_number": claim_number,
                "call_id": call_id,
            },
        )
        if data is None:
            raise ClaimsError("escalation was rejected by the claims service")
        return EscalationRecord.model_validate(data)
