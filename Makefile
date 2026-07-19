.PHONY: install up down seed policy-docs claims repl test lint typecheck check

install:
	uv sync

up:
	docker compose up -d --wait

down:
	docker compose down

# Regenerate the synthetic policy corpus (Markdown -> PDF).
policy-docs:
	uv run python -m claimvoice_claims.seed.render_docs

# Idempotent: recreates schema-missing tables, upserts seed policies.
seed:
	uv run python -m claimvoice_claims.seed.load

claims:
	uv run uvicorn claimvoice_claims.api:app --port 8001 --reload

# ARGS is passed through, e.g. `make repl ARGS=--show-state`
repl:
	uv run python -m claimvoice_agent.cli $(ARGS)

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

check: lint typecheck test
