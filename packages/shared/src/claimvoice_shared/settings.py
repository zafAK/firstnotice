"""Configuration. Every var here is documented in the README (PLAN.md §6)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Providers ---
    anthropic_api_key: str | None = None
    deepgram_api_key: str | None = None
    cartesia_api_key: str | None = None
    voyage_api_key: str | None = None
    cohere_api_key: str | None = None
    groq_api_key: str | None = None

    #: Which LLM backend the agent uses. Anthropic is the real target
    #: (PLAN.md §3.1); Groq exists to develop against without an Anthropic key
    #: and to keep the provider seam honest. Never run eval baselines on Groq —
    #: its tool-calling reliability is not comparable.
    llm_provider: Literal["anthropic", "groq"] = "anthropic"

    agent_llm_model: str = "claude-sonnet-5"
    judge_llm_model: str = "claude-sonnet-5"
    groq_model: str = "openai/gpt-oss-120b"

    # --- Infrastructure ---
    database_url: str = "postgresql+psycopg://claimvoice:claimvoice@localhost:5433/claimvoice"
    claims_api_url: str = "http://localhost:8001"

    # --- Feature flags ---
    enable_pstn: bool = False
    enable_rerank: bool = False
    eval_runs_per_scenario: int = Field(default=5, ge=1)

    # --- Agent behaviour ---
    #: Consecutive low-comprehension turns before escalating (PLAN.md §4.1).
    comprehension_failure_threshold: int = Field(default=3, ge=1)
    #: STT confidence at or below this counts as a comprehension failure.
    stt_confidence_floor: float = Field(default=0.6, ge=0.0, le=1.0)
    max_turns_per_call: int = Field(default=60, ge=1)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings. Cached so `.env` is read once.

    Call `get_settings.cache_clear()` in tests that patch the environment.
    """
    return Settings()
