"""Groq adapter translation, tested without touching the network.

The value here is the message-shape conversion, not the HTTP call: our
block-structured messages have to flatten into Groq's `role: "tool"` scheme,
and a single message carrying both tool results and a trailing state note has
to split into several. That reshaping is where a provider adapter breaks.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from claimvoice_agent.providers.base import (
    Message,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)
from claimvoice_agent.providers.groq_llm import GroqLLM, _parse_arguments, _to_api_messages


def test_assistant_tool_call_becomes_openai_shape() -> None:
    messages = [
        Message(
            role="assistant",
            content=[
                TextBlock(text="Let me look that up."),
                ToolUseBlock(
                    id="t1", name="lookup_policy", input={"policy_number": "MM-2024-0001"}
                ),
            ],
        )
    ]
    (entry,) = _to_api_messages(messages)

    assert entry["role"] == "assistant"
    assert entry["content"] == "Let me look that up."
    (call,) = entry["tool_calls"]
    assert call["id"] == "t1"
    assert call["function"]["name"] == "lookup_policy"
    # Arguments must be a JSON string, not an object.
    assert json.loads(call["function"]["arguments"]) == {"policy_number": "MM-2024-0001"}


def test_tool_results_and_trailing_state_note_split_into_separate_messages() -> None:
    """The brain appends a state note onto the same user message as the tool
    results. Groq's `role: "tool"` message holds only a result, so the note has
    to become its own `user` message."""
    messages = [
        Message(
            role="user",
            content=[
                ToolResultBlock(tool_use_id="t1", content="Found policy MM-2024-0001."),
                TextBlock(text="[Call state] Stage: triage."),
            ],
        )
    ]
    out = _to_api_messages(messages)

    assert [m["role"] for m in out] == ["tool", "user"]
    assert out[0]["tool_call_id"] == "t1"
    assert out[0]["content"] == "Found policy MM-2024-0001."
    assert out[1]["content"] == "[Call state] Stage: triage."


def test_multiple_tool_results_each_get_their_own_message() -> None:
    messages = [
        Message(
            role="user",
            content=[
                ToolResultBlock(tool_use_id="a", content="ok a"),
                ToolResultBlock(tool_use_id="b", content="ok b"),
            ],
        )
    ]
    out = _to_api_messages(messages)
    assert [(m["role"], m["tool_call_id"]) for m in out] == [("tool", "a"), ("tool", "b")]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"policy_number": "MM-2024-0001"}', {"policy_number": "MM-2024-0001"}),
        ({"already": "parsed"}, {"already": "parsed"}),
        ("", {}),
        (None, {}),
        ("not json at all", {}),  # open models emit this; must not raise
        ("[1, 2, 3]", {}),  # valid JSON, wrong shape
    ],
)
def test_argument_parsing_is_defensive(raw: Any, expected: dict[str, Any]) -> None:
    assert _parse_arguments(raw) == expected


async def test_complete_maps_a_tool_call_response() -> None:
    """A stubbed Groq client, so the response-side translation is covered too."""

    class StubCompletions:
        async def create(self, **_: Any) -> Any:
            return SimpleNamespace(
                model="openai/gpt-oss-120b",
                choices=[
                    SimpleNamespace(
                        finish_reason="tool_calls",
                        message=SimpleNamespace(
                            content="One moment.",
                            tool_calls=[
                                SimpleNamespace(
                                    id="call_1",
                                    function=SimpleNamespace(
                                        name="lookup_policy",
                                        arguments='{"policy_number": "MM-2024-0001"}',
                                    ),
                                )
                            ],
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=120, completion_tokens=8),
            )

    stub = SimpleNamespace(chat=SimpleNamespace(completions=StubCompletions()))
    llm = GroqLLM(model="openai/gpt-oss-120b", client=stub)

    result = await llm.complete(
        system="sys",
        messages=[Message.user("My policy is MM-2024-0001.")],
        tools=[ToolSpec("lookup_policy", "Find a policy.", {"type": "object", "properties": {}})],
    )

    assert result.text == "One moment."
    assert result.wants_tools
    (call,) = result.tool_uses
    assert call.name == "lookup_policy"
    assert call.input == {"policy_number": "MM-2024-0001"}
    assert result.usage.input_tokens == 120
    assert llm.model_id == "openai/gpt-oss-120b"
