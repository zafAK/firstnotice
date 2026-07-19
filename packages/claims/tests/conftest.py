"""Test fixtures for the claims service.

Split by dependency, on purpose (PLAN.md §6: no network in unit tests):

* Tests that need no database import nothing from `db` and always run.
* Tests marked `integration` need a live Postgres and **skip** — never fail —
  when one is not reachable, so `make test` is green on a laptop with Docker
  stopped and meaningful in CI where Postgres is a service container.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session


def _postgres_available() -> bool:
    try:
        from claimvoice_claims.db import get_engine

        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except (SQLAlchemyError, OSError):
        return False


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip `@pytest.mark.integration` tests when Postgres is down.

    Done as a collection hook rather than an importable `skipif` mark so the
    connection is probed once per session, and so test modules stay plain
    modules (the test directories are not importable packages).
    """
    if _postgres_available():
        return
    skip = pytest.mark.skip(reason="Postgres not reachable — run `make up` first.")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def session() -> Iterator[Session]:
    """A session whose writes are rolled back at test end.

    Each test runs inside an outer transaction that is never committed, so the
    seeded book of business stays pristine and tests do not see each other's
    claims.
    """
    from claimvoice_claims.db import create_all, get_engine

    create_all()
    connection = get_engine().connect()
    transaction = connection.begin()
    db = Session(bind=connection, expire_on_commit=False)
    try:
        yield db
    finally:
        db.close()
        transaction.rollback()
        connection.close()


@pytest.fixture
def seeded_session(session: Session) -> Session:
    from claimvoice_claims import repository as repo
    from claimvoice_claims.seed.data import build_policies

    for policy in build_policies():
        repo.upsert_policy(session, policy)
    session.flush()
    return session
