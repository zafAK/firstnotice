"""Anthropic implementation of `LLMProvider`.

Two model-specific choices worth understanding before changing them:

* **Thinking is disabled.** This is a voice agent with a p95 latency target of
  1.8s (PLAN.md §7); adaptive thinking would blow through that on every turn.
* **Because thinking is off, the model reaches for tools less readily.** The
  system prompt compensates with explicit "call this tool when…" triggers, and
  every tool description states its trigger condition rather than only what it
  does. If tool-call rate ever drops, that is the first place to look — not the
  temperature knob, which this model does not accept at all.
"""

from __future__ import annotations

import json
from typing import Any

import anthropic

from claimvoice_agent.providers.base import (
    ContentBlock,
    LLMResponse,
    Message,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
    Usage,
)
from claimvoice_shared.settings import get_settings


class AnthropicLLM:
    """Wraps the Anthropic Messages API behind `LLMProvider`."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        effort: str = "low",
        client: anthropic.AsyncAnthropic | None = None,
    ) -> None:
        settings = get_settings()
        self._model = model or settings.agent_llm_model
        # `effort` trades depth for latency. "low" is right for a turn-by-turn
        # voice agent; the judges in Phase 4 should run higher.
        self._effort = effort
        self._client = client or anthropic.AsyncAnthropic(
            api_key=api_key or settings.anthropic_api_key
        )

    @property
    def model_id(self) -> str:
        return self._model

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            # Cache the system prompt + tool definitions: they are byte-identical
            # across every turn of every call, which is the ideal cache prefix.
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [_to_api_message(m) for m in messages],
            "thinking": {"type": "disabled"},
            "output_config": {"effort": self._effort},
        }
        if tools:
            kwargs["tools"] = [_to_api_tool(t) for t in tools]

        response = await self._client.messages.create(**kwargs)

        return LLMResponse(
            content=[_from_api_block(b) for b in response.content],
            stop_reason=response.stop_reason,
            usage=Usage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                cache_read_tokens=getattr(response.usage, "cache_read_input_tokens", 0) or 0,
                cache_write_tokens=getattr(response.usage, "cache_creation_input_tokens", 0) or 0,
            ),
            model=response.model,
        )


def _to_api_tool(tool: ToolSpec) -> dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.input_schema,
    }


def _to_api_message(message: Message) -> dict[str, Any]:
    return {"role": message.role, "content": [_to_api_block(b) for b in message.content]}


def _to_api_block(block: ContentBlock) -> dict[str, Any]:
    match block:
        case TextBlock(text=text):
            return {"type": "text", "text": text}
        case ToolUseBlock(id=id_, name=name, input=input_):
            return {"type": "tool_use", "id": id_, "name": name, "input": input_}
        case ToolResultBlock(tool_use_id=tid, content=content, is_error=is_error):
            return {
                "type": "tool_result",
                "tool_use_id": tid,
                "content": content,
                "is_error": is_error,
            }
    raise TypeError(f"unsupported content block: {block!r}")


def _from_api_block(block: Any) -> ContentBlock:
    if block.type == "text":
        return TextBlock(text=block.text)
    if block.type == "tool_use":
        # `block.input` is already parsed by the SDK. Never string-match the
        # serialized form — escaping differs across models.
        raw = block.input
        parsed = json.loads(raw) if isinstance(raw, str) else raw
        return ToolUseBlock(id=block.id, name=block.name, input=parsed or {})
    raise TypeError(f"unexpected response block type: {block.type!r}")
