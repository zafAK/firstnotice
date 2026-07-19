"""Deterministic synthetic seed data.

Determinism is a hard requirement, not a nicety: eval scenarios reference
policies by number and assert on exact coverages, so `MM-2024-0007` must mean
the same thing on every machine and every CI run. Everything here is derived
from a fixed table or a fixed-seed RNG — never from `random` without a seed,
the wall clock, or the environment.

All names, dates of birth, and addresses are invented. No real PII.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from claimvoice_shared.models import Coverage, Policy, Policyholder, Vehicle


def _resolve_policy_docs_dir() -> Path:
    """Locate the synthetic policy corpus at `packages/claims/seed/policy_docs`
    (PLAN.md §3.2).

    The corpus sits outside the importable package, so it is found by walking up
    from this file rather than by `importlib.resources`. That works from a
    source checkout and inside the Docker image (which copies `packages/`
    wholesale), but not from an installed wheel — `CLAIMVOICE_POLICY_DOCS_DIR`
    overrides it if this ever needs to run from one.
    """
    override = os.getenv("CLAIMVOICE_POLICY_DOCS_DIR")
    if override:
        return Path(override)
    # .../packages/claims/src/claimvoice_claims/seed/data.py → .../packages/claims
    return Path(__file__).parents[3] / "seed" / "policy_docs"


POLICY_DOCS_DIR = _resolve_policy_docs_dir()

#: Fixed seed → identical output on every run. Do not change casually: it
#: renumbers vehicles and re-rolls VINs, which invalidates scenario fixtures.
_RNG_SEED = 20240117

BASE_DOC = "BASE-PAP-2024"


@dataclass(frozen=True)
class CoverageProfile:
    """A named bundle of coverages plus the document set it entitles.

    The pairing is the point: `doc_ids` is what retrieval gets filtered to, so a
    liability-only caller physically cannot retrieve the rental endorsement.
    """

    name: str
    coverages: tuple[Coverage, ...]
    doc_ids: tuple[str, ...]


def _cov(code: str, display: str, limit: int | None = None, ded: int | None = None) -> Coverage:
    return Coverage(code=code, display_name=display, limit=limit, deductible=ded)


_LIABILITY = (
    _cov("LIAB_BI", "Bodily Injury Liability", limit=100_000),
    _cov("LIAB_PD", "Property Damage Liability", limit=50_000),
)
_MEDPAY = (_cov("MEDPAY", "Medical Payments", limit=5_000),)
_UM = (_cov("UM", "Uninsured Motorists", limit=100_000),)
_PHYSICAL = (
    _cov("COLL", "Collision", ded=500),
    _cov("COMP", "Other Than Collision (Comprehensive)", ded=250),
)

PROFILES: tuple[CoverageProfile, ...] = (
    CoverageProfile(
        name="full",
        coverages=(
            *_LIABILITY,
            *_MEDPAY,
            *_UM,
            *_PHYSICAL,
            _cov("RENTAL", "Rental Reimbursement", limit=1_200),
            _cov("ROADSIDE", "Roadside Assistance", limit=150),
        ),
        doc_ids=(BASE_DOC, "END-RENTAL-01", "END-ROADSIDE-01"),
    ),
    CoverageProfile(
        name="standard",
        coverages=(*_LIABILITY, *_MEDPAY, *_PHYSICAL),
        doc_ids=(BASE_DOC,),
    ),
    CoverageProfile(
        # The S06 profile: caller asks about flood damage and the honest answer
        # is "your policy does not cover that", sourced from END-LIAB-ONLY-01.
        name="liability_only",
        coverages=(*_LIABILITY, *_MEDPAY),
        doc_ids=(BASE_DOC, "END-LIAB-ONLY-01"),
    ),
    CoverageProfile(
        # The S14 profile: has rental, but NOT roadside — so a question about
        # roadside must not retrieve another caller's roadside endorsement.
        name="rideshare_excluded",
        coverages=(
            *_LIABILITY,
            *_MEDPAY,
            *_PHYSICAL,
            _cov("RENTAL", "Rental Reimbursement", limit=1_200),
        ),
        doc_ids=(BASE_DOC, "END-RENTAL-01", "END-RIDESHARE-EXCL-01"),
    ),
    CoverageProfile(
        name="glass_plus_roadside",
        coverages=(
            *_LIABILITY,
            *_MEDPAY,
            *_UM,
            *_PHYSICAL,
            _cov("GLASS", "Full Glass", ded=0),
            _cov("ROADSIDE", "Roadside Assistance", limit=150),
        ),
        doc_ids=(BASE_DOC, "END-GLASS-01", "END-ROADSIDE-01"),
    ),
)

PROFILES_BY_NAME = {p.name: p for p in PROFILES}

#: (name, dob, zip, profile). Invented people. The profile assignment is
#: hand-written rather than round-robin so scenarios can pick a caller whose
#: coverage makes the question interesting.
_HOLDERS: tuple[tuple[str, str, str, str], ...] = (
    ("Dana Whitfield", "1985-03-12", "98103", "full"),
    ("Marcus Reyes", "1979-11-02", "60614", "standard"),
    ("Priya Ramachandran", "1991-07-25", "02139", "full"),
    ("Tobias Lindqvist", "1968-01-30", "80202", "liability_only"),
    ("Alethea Moreno", "1994-09-18", "33132", "rideshare_excluded"),
    ("Curtis Nakamura", "1982-05-06", "94110", "glass_plus_roadside"),
    ("Fern Oyelaran", "1997-12-11", "30309", "standard"),
    ("Gideon Marsh", "1973-04-22", "15213", "liability_only"),
    ("Hollis Bergeron", "1988-08-14", "70115", "full"),
    ("Imani Castellanos", "1990-02-27", "78704", "rideshare_excluded"),
    ("Jonas Ekwueme", "1965-10-09", "44113", "standard"),
    ("Katrin Novak", "1986-06-03", "55408", "glass_plus_roadside"),
    ("Leland Fitzsimmons", "1999-03-29", "37206", "liability_only"),
    ("Marisol Vantongeren", "1977-07-16", "85004", "full"),
    ("Nikolai Ashworth", "1993-11-23", "97214", "standard"),
    ("Odalys Pemberton", "1984-01-08", "89101", "glass_plus_roadside"),
    ("Rafferty Sinclair", "1971-09-05", "63118", "full"),
    ("Saoirse Delacroix", "1996-04-19", "19125", "rideshare_excluded"),
    ("Thaddeus Okonkwo", "1980-12-01", "28203", "standard"),
    ("Ulrike Sandoval", "1989-05-24", "84101", "liability_only"),
    ("Vivienne Achterberg", "1974-08-07", "53202", "full"),
    ("Wendell Baptiste", "1992-10-15", "48226", "glass_plus_roadside"),
    ("Xiomara Threlkeld", "1987-02-20", "73102", "standard"),
    ("Yusuf Brennan-Kaur", "1998-06-28", "21230", "rideshare_excluded"),
    ("Zora Lindgren", "1969-03-04", "87102", "full"),
)

_MAKES_MODELS: tuple[tuple[str, str], ...] = (
    ("Honda", "Civic"),
    ("Toyota", "Camry"),
    ("Subaru", "Outback"),
    ("Ford", "F-150"),
    ("Mazda", "CX-5"),
    ("Hyundai", "Elantra"),
    ("Chevrolet", "Malibu"),
    ("Volkswagen", "Jetta"),
    ("Nissan", "Rogue"),
    ("Kia", "Sorento"),
)

# I, O and Q are excluded from real VINs; excluding them here keeps the synthetic
# data plausible and, usefully, keeps ASR homophone tests honest.
_VIN_ALPHABET = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789"


def _make_vin(rng: random.Random) -> str:
    return "".join(rng.choice(_VIN_ALPHABET) for _ in range(17))


def _make_plate(rng: random.Random) -> str:
    letters = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(3))
    return f"{letters}{rng.randint(1000, 9999)}"


def build_policies() -> list[Policy]:
    """The full seeded book of business. Pure function of the fixed inputs."""
    rng = random.Random(_RNG_SEED)
    policies: list[Policy] = []

    for index, (name, dob, zip_code, profile_name) in enumerate(_HOLDERS, start=1):
        profile = PROFILES_BY_NAME[profile_name]

        vehicle_count = 2 if index % 5 == 0 else 1
        vehicles = []
        for _ in range(vehicle_count):
            make, model = rng.choice(_MAKES_MODELS)
            vehicles.append(
                Vehicle(
                    year=rng.randint(2012, 2024),
                    make=make,
                    model=model,
                    vin=_make_vin(rng),
                    plate=_make_plate(rng),
                    driver_name=name,
                )
            )

        # Terms are staggered so `effective_date` varies, but every policy is
        # in force for the whole of 2025 — no scenario should fail because it
        # happened to pick a lapsed policy.
        eff = date(2024, ((index - 1) % 12) + 1, 1)
        exp = date(eff.year + 2, eff.month, 1)

        policies.append(
            Policy(
                id=f"pol_{index:03d}",
                policy_number=f"MM-2024-{index:04d}",
                holder=Policyholder(
                    name=name,
                    dob=dob,
                    zip_code=zip_code,
                    phone=f"555-01{index:02d}-{rng.randint(1000, 9999)}",
                ),
                vehicles=vehicles,
                coverages=list(profile.coverages),
                doc_ids=list(profile.doc_ids),
                effective_date=eff.isoformat(),
                expiration_date=exp.isoformat(),
            )
        )

    return policies


def policy_by_number(policy_number: str) -> Policy | None:
    return next((p for p in build_policies() if p.policy_number == policy_number), None)
