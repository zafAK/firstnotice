-- Runs once on first container start (docker-entrypoint-initdb.d).
-- Tables are created by SQLAlchemy metadata; this file owns extensions only,
-- because CREATE EXTENSION needs privileges the app role should not carry.
CREATE EXTENSION IF NOT EXISTS vector;      -- Phase 2: policy-document embeddings
CREATE EXTENSION IF NOT EXISTS pg_trgm;     -- Phase 2: fuzzy name lookup
