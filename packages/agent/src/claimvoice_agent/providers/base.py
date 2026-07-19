"""Provider-agnostic interfaces for STT, LLM, TTS, and embeddings.

Two reasons this abstraction exists (PLAN.md §3.1):

1. **Testability.** Unit tests run against `FakeLLM` / `FakeSTT` with no network,
   which is what makes the eval harness's text mode cheap and deterministic.
2. **Substitutability.** The eval harness is only meaningful if you can swap a
   provider and measure the difference. That requires the seam to exist before
   you need it.

The message/content types here are deliberately *not* Anthropic's SDK types.
Each adapter translates at its own boundary, so a second provider does not force
a refactor of the brain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class TextBlock:
    text: str
    type: Literal["text"] = "text"


@dataclass(frozen=True)
class ToolUseBlock:
    id: str
    name: str
    input: dict[str, Any]
    type: Literal["tool_use"] = "tool_use"


@dataclass(frozen=True)
class ToolResultBlock:
    tool_use_id: str
    content: str
    is_error: bool = False
    type: Literal["tool_result"] = "tool_result"


ContentBlock = TextBlock | ToolUseBlock | ToolResultBlock


@dataclass(frozen=True)
class Message:
    role: Role
    content: list[ContentBlock]

    @classmethod
    def user(cls, text: str) -> Message:
        return cls(role="user", content=[TextBlock(text=text)])

    @classmethod
    def assistant(cls, text: str) -> Message:
        return cls(role="assistant", content=[TextBlock(text=text)])


@dataclass(frozen=True)
class ToolSpec:
    """A tool the LLM may call. `input_schema` is JSON Schema."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


@dataclass(frozen=True)
class LLMResponse:
    content: list[ContentBlock]
    stop_reason: str | None = None
    usage: Usage = field(default_factory=Usage)
    model: str | None = None

    @property
    def text(self) -> str:
        """Concatenated text blocks — what the caller would speak."""
        return " ".join(b.text for b in self.content if isinstance(b, TextBlock)).strip()

    @property
    def tool_uses(self) -> list[ToolUseBlock]:
        return [b for b in self.content if isinstance(b, ToolUseBlock)]

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_uses)


@runtime_checkable
class LLMProvider(Protocol):
    """Single-turn completion with tool use. Deliberately not streaming.

    Streaming belongs in Phase 5, where sentence-chunked TTS makes it matter.
    Adding it now would complicate the brain for a latency win nothing measures
    yet — the text-mode harness doesn't care about time-to-first-token.
    """

    @property
    def model_id(self) -> str:
        """Part of `agent_version`; every eval score is tagged with it."""
        ...

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 1024,
    ) -> LLMResponse: ...


@dataclass(frozen=True)
class Transcript:
    text: str
    #: 0.0-1.0. Feeds the comprehension-failure escalation counter, so a
    #: provider that cannot report confidence should return None rather than
    #: a fabricated 1.0 — which would silently disable that trigger.
    confidence: float | None = None
    is_final: bool = True


@runtime_checkable
class STTProvider(Protocol):
    @property
    def model_id(self) -> str: ...

    async def transcribe(self, audio: bytes, *, sample_rate: int = 16_000) -> Transcript: ...


@runtime_checkable
class TTSProvider(Protocol):
    @property
    def model_id(self) -> str: ...

    async def synthesize(self, text: str) -> bytes: ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dimensions(self) -> int:
        """Must match the pgvector column width, so it is part of the schema."""
        ...

    async def embed(
        self, texts: list[str], *, purpose: Literal["document", "query"] = "document"
    ) -> list[list[float]]: ...
