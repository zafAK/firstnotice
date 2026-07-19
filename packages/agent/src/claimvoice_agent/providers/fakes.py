"""Deterministic fake providers for unit tests.

These are not mocks that assert on calls — they are *scriptable stand-ins*. A
test says what the model should do next; the fake records what it was asked.
That keeps tests readable as scenarios rather than as call-sequence assertions.

No network, no clock, no randomness (PLAN.md §6).
"""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from claimvoice_agent.providers.base import (
    ContentBlock,
    LLMResponse,
    Message,
    TextBlock,
    ToolSpec,
    ToolUseBlock,
    Transcript,
    Usage,
)


@dataclass
class FakeCall:
    """One recorded `complete()` invocation."""

    system: str
    messages: list[Message]
    tools: list[ToolSpec]
    max_tokens: int


#: A scripted turn: either a canned response, or a function of the call so a
#: test can react to what the brain actually sent.
Script = LLMResponse | Callable[[FakeCall], LLMResponse]


class FakeLLM:
    """Replays a scripted sequence of responses.

    When the script is exhausted it returns `default` rather than raising, so a
    test that only cares about the first two turns does not have to enumerate
    the rest. Tests that *do* care assert on `call_count`.
    """

    def __init__(
        self,
        script: Iterable[Script] | None = None,
        *,
        default: Script | None = None,
        model: str = "fake-llm-v1",
    ) -> None:
        self._script: deque[Script] = deque(script or [])
        self._default: Script = default or say("(fake default response)")
        self._model = model
        self.calls: list[FakeCall] = []

    @property
    def model_id(self) -> str:
        return self._model

    @property
    def call_count(self) -> int:
        return len(self.calls)

    @property
    def last_call(self) -> FakeCall:
        if not self.calls:
            raise AssertionError("FakeLLM was never called")
        return self.calls[-1]

    def tool_names_offered(self) -> list[str]:
        """Which tools the brain exposed on the most recent turn."""
        return [t.name for t in self.last_call.tools]

    def push(self, *responses: Script) -> None:
        """Append to the script mid-test (e.g. after inspecting state)."""
        self._script.extend(responses)

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        call = FakeCall(
            system=system, messages=list(messages), tools=list(tools or []), max_tokens=max_tokens
        )
        self.calls.append(call)

        scripted = self._script.popleft() if self._script else self._default
        return scripted(call) if callable(scripted) else scripted


def say(text: str) -> LLMResponse:
    """Scripted plain-text reply."""
    return LLMResponse(content=[TextBlock(text=text)], stop_reason="end_turn", usage=Usage(10, 10))


def call_tool(
    name: str, arguments: dict[str, Any] | None = None, *, text: str = "", tool_id: str = ""
) -> LLMResponse:
    """Scripted tool call, optionally alongside spoken text."""
    blocks: list[ContentBlock] = []
    if text:
        blocks.append(TextBlock(text=text))
    blocks.append(
        ToolUseBlock(id=tool_id or f"toolu_fake_{name}", name=name, input=arguments or {})
    )
    return LLMResponse(content=blocks, stop_reason="tool_use", usage=Usage(10, 10))


def call_tools(*calls: tuple[str, dict[str, Any]], text: str = "") -> LLMResponse:
    """Several tool calls in one turn — the parallel-tool-use shape."""
    blocks: list[ContentBlock] = []
    if text:
        blocks.append(TextBlock(text=text))
    blocks.extend(
        ToolUseBlock(id=f"toolu_fake_{i}_{name}", name=name, input=args)
        for i, (name, args) in enumerate(calls)
    )
    return LLMResponse(content=blocks, stop_reason="tool_use", usage=Usage(10, 10))


@dataclass
class FakeSTT:
    """Returns queued transcripts. Confidence is explicit so tests can drive the
    comprehension-failure escalation counter directly."""

    transcripts: list[Transcript] = field(default_factory=list)
    model_id: str = "fake-stt-v1"

    async def transcribe(self, audio: bytes, *, sample_rate: int = 16_000) -> Transcript:
        if self.transcripts:
            return self.transcripts.pop(0)
        return Transcript(text="", confidence=0.0)


@dataclass
class FakeTTS:
    """Returns deterministic bytes and records what it was asked to say."""

    spoken: list[str] = field(default_factory=list)
    model_id: str = "fake-tts-v1"

    async def synthesize(self, text: str) -> bytes:
        self.spoken.append(text)
        return text.encode("utf-8")


@dataclass
class FakeEmbeddings:
    """Hash-based pseudo-embeddings: stable across runs and processes, and
    similar strings do NOT get similar vectors. That is intentional — a test
    asserting retrieval quality against fake embeddings would be testing
    nothing. Use these only for plumbing tests."""

    dimensions: int = 8
    model_id: str = "fake-embed-v1"

    async def embed(self, texts: list[str], *, purpose: str = "document") -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def _vector(self, text: str) -> list[float]:
        # blake2b, not the builtin hash(): PYTHONHASHSEED randomizes str hashing
        # per process, which would make these vectors differ between the test
        # run and the ingestion run they are supposed to match.
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=self.dimensions).digest()
        norm = sum(b * b for b in digest) ** 0.5 or 1.0
        return [b / norm for b in digest]
