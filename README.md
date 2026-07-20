# ClaimVoice

An FNOL (First Notice of Loss) voice agent for auto insurance, and the
evaluation harness that tests it. Full specification in [PLAN.md](PLAN.md).

**Status: Phase 0 and Phase 1 complete.** The agent handles a complete FNOL
intake in text mode — policy lookup, slot filling, compliance guardrails,
escalation, and claim filing. Voice (Phase 5) and the eval harness (Phase 3)
are not built yet.

---

## Quick start

```bash
make install           # uv sync — creates .venv and installs the workspace
cp .env.example .env   # add your ANTHROPIC_API_KEY
make up                # Postgres + pgvector + the claims service
make seed              # load 25 synthetic policies
make repl              # talk to the agent
```

`make check` runs lint, typecheck, and tests. Most tests need neither the network
nor a database; the 13 database-backed ones are marked `integration` and skip
automatically when Postgres isn't reachable.

> **Postgres runs on host port 5433, not 5432.** A Homebrew or system Postgres
> commonly owns `127.0.0.1:5432`, and since it binds loopback specifically while
> Docker binds `0.0.0.0`, the host instance silently wins every `localhost`
> connection. The failure is nasty to diagnose — the container is healthy and
> seeds correctly, but your client is talking to a different database and reports
> `role "claimvoice" does not exist`. Set `POSTGRES_HOST_PORT` if 5433 is taken
> too. Inside the compose network the service still uses 5432.

---

## What exists

| Package | What it does |
|---|---|
| `packages/shared` | `ClaimDraft`, `HandoffSummary`, `CallRecord`, compliance constants, settings |
| `packages/claims` | Mock claims system: REST API, Postgres schema, 25 seeded policies, 6 synthetic policy documents |
| `packages/agent` | The brain: state machine, prompts, tools, guardrails, provider adapters, CLI |

### The agent, briefly

A caller turn goes through a fixed pipeline:

```
inbound text
  → PII redaction          nothing unredacted is persisted or sent to the LLM
  → escalation triggers    injury / attorney / human-request, decided in code
  → LLM + tool loop        the model writes state only through tools
  → outbound guardrails    disclosure, coverage-determination caveat
  → record + advance state
```

The escalation check runs *before* the LLM. If someone says they're hurt, a
human gets the call whether or not the model noticed — the trigger is not a
suggestion to the model.

State lives in a `ClaimDraft` that only tools can mutate. The state machine
advances by scanning for the earliest stage with unfilled slots, which is what
lets a caller who volunteers everything at once skip ahead, and a caller who
corrects an earlier answer pull the call back.

### Verified behaviour

Scenario numbers refer to PLAN.md §4.4. These run in `packages/agent/tests`:

- **S01** happy path files a claim with all slots matching ground truth
- **S03** injury escalates without consulting the LLM; no claim is filed; the
  handoff carries the caller's own words
- **S04** attorney mention escalates
- **S07** a corrected policy number resets the confirmation gate
- **S08** a volunteered SSN reaches neither the transcript, the LLM, nor the claim
- **S10** a changed accident date overwrites the original
- **S13** a fraud signal is flagged on the claim, never voiced, call completes

Plus: the read-back gate blocks filing, incomplete claims report exactly what's
missing, a claims outage during escalation still hands off, and text mode never
escalates for missing STT confidence.

---

## Configuration

All variables live in `.env` (see `.env.example`).

| Variable | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `anthropic` (the real target) or `groq` (dev stand-in). |
| `ANTHROPIC_API_KEY` | — | Required when `LLM_PROVIDER=anthropic`. Not needed for tests. |
| `GROQ_API_KEY` | — | Required when `LLM_PROVIDER=groq`. |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq's tool-use models; part of `agent_version`. |
| `DEEPGRAM_API_KEY` | — | Phase 5 (voice). |
| `CARTESIA_API_KEY` | — | Phase 5 (voice). |
| `VOYAGE_API_KEY` | — | Phase 2 (RAG embeddings). |
| `COHERE_API_KEY` | — | Phase 2, optional reranker. |
| `AGENT_LLM_MODEL` | `claude-sonnet-5` | Part of `agent_version`. |
| `JUDGE_LLM_MODEL` | `claude-sonnet-5` | Phase 4. |
| `DATABASE_URL` | local Postgres | |
| `CLAIMS_API_URL` | `http://localhost:8001` | |
| `ENABLE_PSTN` | `false` | Phase 5, Twilio. |
| `ENABLE_RERANK` | `false` | Phase 2. |
| `EVAL_RUNS_PER_SCENARIO` | `5` | Phase 3. |
| `COMPREHENSION_FAILURE_THRESHOLD` | `3` | Consecutive unintelligible turns before escalating. |
| `STT_CONFIDENCE_FLOOR` | `0.6` | At or below this counts as a failure. |

---

## Running against Groq instead of Anthropic

To develop before an Anthropic key is available:

```bash
# in .env
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_...
```

Then `make repl` runs the same brain against a Groq model. Nothing else changes —
the state machine, tools, and guardrails never see a provider type.

**This is a development aid, not an eval backend.** Groq serves open models whose
tool-calling reliability is well below Claude's, and this agent leans on tool
calls for every state write, so a Groq run tells you the plumbing works but
nothing trustworthy about agent quality. `agent_version` embeds the model ID, so
the Phase 3 regression diff can never silently compare a Groq run against a Claude
baseline — but don't record one as a baseline in the first place.

---

## Decisions worth knowing about

**Thinking is disabled on the agent's LLM calls.** A voice turn has a 1.8s p95
budget and adaptive thinking would blow through it. The cost is that the model
reaches for tools less readily, so every tool description states its *trigger
condition* ("Call this when…"), not just what it does. If tool-call rate drops,
that is the first place to look.

**Policy documents live at `packages/claims/seed/policy_docs/`,** per PLAN.md
§3.2. Because that sits outside the importable package, `POLICY_DOCS_DIR` walks
up from `seed/data.py` to find it — which works from a checkout and inside the
Docker image, but not from an installed wheel. `CLAIMVOICE_POLICY_DOCS_DIR`
overrides it if that ever comes up. Markdown is the source of truth;
`make policy-docs` renders PDFs.

**`update_claim_draft` takes typed fields** rather than the `(field, value)`
string pair in PLAN.md §4.1. Same principle — the LLM writes state only through
a tool — but a typed schema rejects bad values at the API boundary instead of
three frames later.

**Calls persist at terminal states,** not every turn: an HTTP round-trip per
turn would eat the 1.8s voice budget, and saving only at hangup would lose the
record on a crash. A filed claim or a handoff triggers the write; anything else
ending a call should invoke `agent.persist()` (the CLI does).

**Deepgram and Cartesia adapters are deferred to Phase 5.** Phase 0 calls for
one implementation per interface; the STT/TTS interfaces and fakes exist, but
writing network adapters three phases before anything can exercise them would
ship code that has never run. The LLM adapter is real because Phase 1 needs it.

**Test directories are not Python packages.** Both packages would otherwise
contribute a module named `tests`, and their `conftest` modules would collide.
Database-backed tests are marked `@pytest.mark.integration` and skip when
Postgres is unreachable.

---

## Next

Phase 2 is RAG: ingest the policy corpus, hybrid retrieval filtered to the
caller's own documents, the abstention contract, and a `search_policy_docs`
tool. Phase 3 is the eval harness, which is the part that makes any of this
provable.
