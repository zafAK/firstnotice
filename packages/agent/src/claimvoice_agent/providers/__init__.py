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
from claimvoice_shared.settings import get_settings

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
    """The LLM backend selected by `LLM_PROVIDER`.

    Adapters are imported lazily so unit tests never construct a real client
    (which would need an API key at import time), and so a missing SDK for the
    provider you aren't using can't break startup.
    """
    settings = get_settings()

    if settings.llm_provider == "groq":
        if not settings.groq_api_key:
            raise RuntimeError("LLM_PROVIDER=groq but GROQ_API_KEY is not set.")
        from claimvoice_agent.providers.groq_llm import GroqLLM

        return GroqLLM()

    if not settings.anthropic_api_key:
        raise RuntimeError("LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set.")
    from claimvoice_agent.providers.anthropic_llm import AnthropicLLM

    return AnthropicLLM()
