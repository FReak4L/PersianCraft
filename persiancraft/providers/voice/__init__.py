"""Voice providers (cloud REST, MCP, and local zero-credit fallbacks)."""

from persiancraft.providers.voice.elevenlabs_mcp import ElevenLabsMcpVoiceProvider
from persiancraft.providers.voice.elevenlabs_rest import ElevenLabsRestVoiceProvider
from persiancraft.providers.voice.local_fallbacks import (
    Ava82mFallbackProvider,
    HumanDeepFilterProvider,
    Kokoro82mEnglishProvider,
    TinyAvaPreviewProvider,
)

__all__ = [
    "Ava82mFallbackProvider",
    "ElevenLabsMcpVoiceProvider",
    "ElevenLabsRestVoiceProvider",
    "HumanDeepFilterProvider",
    "Kokoro82mEnglishProvider",
    "TinyAvaPreviewProvider",
]
