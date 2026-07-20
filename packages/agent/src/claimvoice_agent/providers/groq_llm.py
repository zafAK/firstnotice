"""Groq implementation of `LLMProvider`.

Exists to unblock development before an Anthropic key is available, and to prove
the provider seam PLAN.md §3.1 calls for is real rather than aspirational.

**Not valid for eval baselines.** Groq serves open models whose tool-calling
reliability is well below Claude's, and this agent leans on tool calls for every
state write. A Groq run tells you whether the plumbing works; it tells you
nothing trustworthy about agent quality. `agent_version` embeds the model ID, so
the Phase 3 regression diff cannot silently compare across providers.

Translation notes — the two message shapes differ in ways that matter:

* Anthropic carries tool results as blocks inside a `user` message; Groq needs a
  separate `role: "tool"` message per result. A single one of our messages can
  therefore become several of theirs.
* Our brain appends a state note (a `TextBlock`) onto the same message as the
  tool results. That has to be split back out into its own `user` message,
  because a `role: "tool"` message carries nothing but the result.
* Groq returns tool arguments as a JSON **string**, not a parsed object.
"""

from __future__ import annotations

import json
from typing import Any

from groq import AsyncGroq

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


class GroqLLM:
    """Wraps Groq's OpenAI-compatible chat completions behind `LLMProvider`."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        settings = get_settings()
        self._model = model or settings.groq_model
        self._client = client or AsyncGroq(api_key=api_key or settings.groq_api_key)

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
        payload: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, *_to_api_messages(messages)],
        }
        if tools:
            payload["tools"] = [_to_api_tool(t) for t in tools]
            payload["tool_choice"] = "auto"

        response = await self._client.chat.completions.create(**payload)
        choice = response.choices[0]

        content: list[ContentBlock] = []
        if choice.message.content:
            content.append(TextBlock(text=choice.message.content))
        for call in choice.message.tool_calls or []:
            content.append(
                ToolUseBlock(
                    id=call.id,
                    name=call.function.name,
                    input=_parse_arguments(call.function.arguments),
                )
            )

        usage = response.usage
        return LLMResponse(
            content=content,
            stop_reason=choice.finish_reason,
            usage=Usage(
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            ),
            model=response.model,
        )


def _parse_arguments(raw: str | dict[str, Any] | None) -> dict[str, Any]:
    """Tool arguments arrive as a JSON string.

    Malformed JSON degrades to an empty dict rather than raising: the tool
    router turns empty arguments into a recoverable "nothing was recorded"
    result the model can retry from, which beats killing a live call. Open
    models emit invalid JSON often enough that this matters.
    """
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _to_api_tool(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.input_schema,
        },
    }


def _to_api_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Flatten our block-structured messages into Groq's message list.

    One input message can produce several outputs — see the module docstring.
    """
    out: list[dict[str, Any]] = []

    for message in messages:
        texts = [b.text for b in message.content if isinstance(b, TextBlock)]
        tool_uses = [b for b in message.content if isinstance(b, ToolUseBlock)]
        tool_results = [b for b in message.content if isinstance(b, ToolResultBlock)]

        if message.role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": " ".join(texts) or None}
            if tool_uses:
                entry["tool_calls"] = [
                    {
                        "id": b.id,
                        "type": "function",
                        "function": {"name": b.name, "arguments": json.dumps(b.input)},
                    }
                    for b in tool_uses
                ]
            out.append(entry)
            continue

        # Tool results first: Groq requires them to immediately follow the
        # assistant turn that requested them.
        for result in tool_results:
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": result.tool_use_id,
                    "content": result.content,
                }
            )

        if texts:
            out.append({"role": "user", "content": " ".join(texts)})

    return out
