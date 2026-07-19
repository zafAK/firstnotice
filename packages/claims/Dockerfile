# Build context is the repo root so the uv workspace resolves.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

# Dependency layer first: manifests change far less often than source, so this
# layer survives most rebuilds.
COPY pyproject.toml uv.lock ./
COPY packages/shared/pyproject.toml packages/shared/
COPY packages/claims/pyproject.toml packages/claims/
COPY packages/agent/pyproject.toml packages/agent/
RUN uv sync --frozen --no-install-workspace --no-dev

COPY packages/ packages/
RUN uv sync --frozen --no-dev

EXPOSE 8001
CMD ["uv", "run", "--no-dev", "uvicorn", "claimvoice_claims.api:app", \
     "--host", "0.0.0.0", "--port", "8001"]
