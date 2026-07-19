"""Provider interfaces and implementations.

Phase 0 ships the LLM adapter (needed by Phase 1) plus fakes for every
interface. Real Deepgram/Cartesia adapters land in Phase 5, where the voice
pipeline can actually exercise them — writing untestable network adapters three
phases early is how you ship code that has never once run.
"""

from claimvoice_agent.providers.base import (
    ContentBlock,
    EmbeddingProvider,
    LLMProvider,
    LLMResponse,
    Message,
    STTProvider,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
    Transcript,
    TTSProvider,
    Usage,
)
from claimvoice_agent.providers.fakes import (
    FakeEmbeddings,
    FakeLLM,
    FakeSTT,
    FakeTTS,
    call_tool,
    call_tools,
    say,
)

__all__ = [
    "ContentBlock",
    "EmbeddingProvider",
    "FakeEmbeddings",
    "FakeLLM",
    "FakeSTT",
    "FakeTTS",
    "LLMProvider",
    "LLMResponse",
    "Message",
    "STTProvider",
    "TTSProvider",
    "TextBlock",
    "ToolResultBlock",
    "ToolSpec",
    "ToolUseBlock",
    "Transcript",
    "Usage",
    "call_tool",
    "call_tools",
    "say",
]


def get_llm() -> LLMProvider:
    """The configured LLM. Imported lazily so unit tests never construct a real
    client (which would require an API key at import time)."""
    from claimvoice_agent.providers.anthropic_llm import AnthropicLLM

    return AnthropicLLM()
