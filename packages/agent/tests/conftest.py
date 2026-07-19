"""Agent test fixtures.

The claims service is stubbed with `httpx.MockTransport` rather than a
hand-written fake client. That keeps `ClaimsClient`'s own request building,
status handling, and response parsing under test — a fake client would let a
serialization bug ship because the tests never touched the wire format.

No network, no database (PLAN.md §6).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from claimvoice_agent.tools.claims_client import ClaimsClient
from claimvoice_claims.repository import normalize_policy_number
from claimvoice_claims.seed.data import build_policies
from claimvoice_shared.settings import get_settings


class InMemoryClaims:
    """Just enough claims service to drive the agent."""

    def __init__(self) -> None:
        self.policies = {p.policy_number: p for p in build_policies()}
        self.by_id = {p.id: p for p in self.policies.values()}
        self.claims: dict[str, dict[str, Any]] = {}
        self.escalations: list[dict[str, Any]] = []
        self.calls: dict[str, dict[str, Any]] = {}
        self._counter = 1000
        #: Set to a status code to make the next write fail — used to test that
        #: a claims outage degrades gracefully instead of dropping the call.
        self.fail_next_with: int | None = None

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method

        if self.fail_next_with is not None and method in ("POST", "PATCH", "PUT"):
            code, self.fail_next_with = self.fail_next_with, None
            return httpx.Response(code, json={"detail": "injected failure"})

        if method == "PUT" and path.startswith("/calls/"):
            body = json.loads(request.content)
            self.calls[body["call_id"]] = body
            return httpx.Response(200, json=body)
        if method == "GET" and path.startswith("/calls/"):
            call = self.calls.get(path.rsplit("/", 1)[-1])
            if call is None:
                return httpx.Response(404, json={"detail": "no such call"})
            return httpx.Response(200, json=call)
        if method == "GET" and path == "/calls":
            return httpx.Response(200, json=list(self.calls.values()))

        if method == "GET" and path == "/policies/lookup":
            return self._lookup(request)
        if method == "GET" and path.startswith("/policies/"):
            policy = self.by_id.get(path.rsplit("/", 1)[-1])
            if policy is None:
                return httpx.Response(404, json={"detail": "no such policy"})
            return httpx.Response(200, json=policy.model_dump(mode="json"))
        if method == "POST" and path == "/claims":
            return self._create_claim(request)
        if method == "GET" and path.startswith("/claims/"):
            claim = self.claims.get(path.rsplit("/", 1)[-1])
            if claim is None:
                return httpx.Response(404, json={"detail": "no such claim"})
            return httpx.Response(200, json=claim)
        if method == "GET" and path == "/claims":
            return httpx.Response(200, json=list(self.claims.values()))
        if method == "POST" and path == "/escalations":
            return self._create_escalation(request)

        return httpx.Response(404, json={"detail": f"unrouted {method} {path}"})

    def _lookup(self, request: httpx.Request) -> httpx.Response:
        params = request.url.params
        if number := params.get("policy_number"):
            policy = self.policies.get(normalize_policy_number(number))
        elif all(params.get(k) for k in ("name", "dob", "zip")):
            policy = next(
                (
                    p
                    for p in self.policies.values()
                    if p.holder.name.lower() == params["name"].strip().lower()
                    and p.holder.dob == params["dob"]
                    and p.holder.zip_code == params["zip"]
                ),
                None,
            )
        else:
            return httpx.Response(422, json={"detail": "insufficient search terms"})

        if policy is None:
            return httpx.Response(404, json={"detail": "no matching policy"})
        return httpx.Response(200, json=policy.model_dump(mode="json"))

    def _create_claim(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["policy_id"] not in self.by_id:
            return httpx.Response(404, json={"detail": "no such policy"})

        self._counter += 1
        claim_number = f"CLM-2026-{self._counter:06d}"
        now = datetime.now(UTC).isoformat()
        record = {
            "claim_number": claim_number,
            "policy_id": body["policy_id"],
            "status": "filed",
            "created_at": now,
            "updated_at": now,
            "draft": body["draft"],
            "fraud_flag": bool(body["draft"].get("fraud_flags")),
            "call_id": body.get("call_id"),
        }
        self.claims[claim_number] = record
        return httpx.Response(201, json=record)

    def _create_escalation(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        record = {
            "escalation_id": f"ESC-{len(self.escalations) + 1:06d}",
            "created_at": datetime.now(UTC).isoformat(),
            "summary": body["summary"],
            "claim_number": body.get("claim_number"),
            "call_id": body.get("call_id"),
        }
        self.escalations.append(record)
        return httpx.Response(201, json=record)


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Pin settings so a developer's real `.env` can't change test behaviour."""
    monkeypatch.setenv("CLAIMS_API_URL", "http://claims.test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def claims_backend() -> InMemoryClaims:
    return InMemoryClaims()


@pytest.fixture
async def claims(claims_backend: InMemoryClaims) -> Any:
    transport = httpx.MockTransport(claims_backend.handle)
    async with httpx.AsyncClient(transport=transport) as http:
        yield ClaimsClient(base_url="http://claims.test", client=http)
