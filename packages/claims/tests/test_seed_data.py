"""Seed-data invariants. No database, no network — these always run."""

from __future__ import annotations

import pytest

from claimvoice_claims.repository import normalize_policy_number
from claimvoice_claims.seed.data import POLICY_DOCS_DIR, PROFILES, build_policies


def test_seed_is_deterministic() -> None:
    """Scenarios assert on exact VINs and vehicles; a re-roll between runs would
    turn every such assertion into a flake."""
    first = [p.model_dump(mode="json") for p in build_policies()]
    second = [p.model_dump(mode="json") for p in build_policies()]
    assert first == second


def test_policy_numbers_are_unique_and_well_formed() -> None:
    policies = build_policies()
    numbers = [p.policy_number for p in policies]
    assert len(set(numbers)) == len(numbers)
    assert all(n.startswith("MM-2024-") and len(n) == 12 for n in numbers)


def test_every_referenced_document_exists_on_disk() -> None:
    """Guards the pairing that makes per-policy retrieval filtering meaningful:
    a doc_id with no file behind it would silently retrieve nothing."""
    available = {p.stem for p in POLICY_DOCS_DIR.glob("*.md")}
    for policy in build_policies():
        for doc_id in policy.doc_ids:
            assert doc_id in available, f"{policy.policy_number} references missing {doc_id}"


def test_every_profile_is_actually_used() -> None:
    used = {tuple(p.doc_ids) for p in build_policies()}
    for profile in PROFILES:
        assert profile.doc_ids in used, f"profile {profile.name} has no policyholders"


def test_coverage_profiles_differ_so_answers_differ_per_caller() -> None:
    """The whole point of varied coverage: the same question must have
    different correct answers for different callers (PLAN.md §4.3)."""
    policies = build_policies()
    with_rental = [p for p in policies if p.has_coverage("RENTAL")]
    without_rental = [p for p in policies if not p.has_coverage("RENTAL")]
    assert with_rental and without_rental


def test_liability_only_policies_have_no_physical_damage_coverage() -> None:
    """S06's premise: a flood question against these must yield "not covered"."""
    liability_only = [p for p in build_policies() if "END-LIAB-ONLY-01" in p.doc_ids]
    assert liability_only
    for policy in liability_only:
        assert not policy.has_coverage("COLL")
        assert not policy.has_coverage("COMP")
        assert not policy.has_coverage("RENTAL")


def test_no_policy_grants_a_doc_it_has_no_coverage_for() -> None:
    """Cross-check the S14 premise from the other direction: a caller entitled
    to the rental endorsement must actually carry rental coverage."""
    for policy in build_policies():
        if "END-RENTAL-01" in policy.doc_ids:
            assert policy.has_coverage("RENTAL")
        if "END-ROADSIDE-01" in policy.doc_ids:
            assert policy.has_coverage("ROADSIDE")
        if "END-GLASS-01" in policy.doc_ids:
            assert policy.has_coverage("GLASS")


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("MM-2024-0001", "MM-2024-0001"),
        ("mm-2024-0001", "MM-2024-0001"),
        ("MM20240001", "MM-2024-0001"),
        ("mm 2024 0001", "MM-2024-0001"),
        ("  MM-2024-0001  ", "MM-2024-0001"),
    ],
)
def test_policy_number_normalization_handles_spoken_forms(spoken: str, expected: str) -> None:
    """Callers read numbers aloud; STT drops the hyphens. Normalizing here is
    cheaper than making the agent produce a canonical format every time."""
    assert normalize_policy_number(spoken) == expected


def test_unrecognizable_policy_number_passes_through_without_crashing() -> None:
    assert normalize_policy_number("who knows") == "WHO KNOWS"
