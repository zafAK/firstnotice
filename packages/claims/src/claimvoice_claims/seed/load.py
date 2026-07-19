"""Load the synthetic book of business into Postgres.

Idempotent by design: `make seed` is safe to run repeatedly, and re-running it
after editing `data.py` updates existing rows rather than erroring on the
unique policy number. Claims and escalations are never touched — wiping eval
side effects is a separate, explicit action.
"""

from __future__ import annotations

from claimvoice_claims import repository as repo
from claimvoice_claims.db import create_all, get_session_factory
from claimvoice_claims.seed.data import build_policies


def load_policies() -> int:
    create_all()
    policies = build_policies()
    factory = get_session_factory()
    with factory() as session:
        for policy in policies:
            repo.upsert_policy(session, policy)
        session.commit()
    return len(policies)


def main() -> None:
    count = load_policies()
    print(f"seeded {count} policies")


if __name__ == "__main__":
    main()
