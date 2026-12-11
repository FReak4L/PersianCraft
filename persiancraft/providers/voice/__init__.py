"""Voice providers (cloud REST, MCP, Music v2.5, Scribe v3, Dubbing v2, and local fallbacks)."""

from persiancraft.providers.voice.elevenlabs_dubbing import ElevenLabsDubbingV2Client
from persiancraft.providers.voice.elevenlabs_mcp import ElevenLabsMcpVoiceProvider
from persiancraft.providers.voice.elevenlabs_music import ElevenLabsMusicProvider
from persiancraft.providers.voice.elevenlabs_qa_scribe import ElevenLabsScribeV3Client
from persiancraft.providers.voice.elevenlabs_rest import ElevenLabsRestVoiceProvider
from persiancraft.providers.voice.local_fallbacks import (
    Ava82mFallbackProvider,
    GeminiFlashTtsProvider,
    HumanDeepFilterProvider,
    Kokoro82mEnglishProvider,
    SileroVadSegmenter,
    TinyAvaPreviewProvider,
    create_onnx_session_options,
    trim_silence_edges_binary_search,
)

__all__ = [
    "Ava82mFallbackProvider",
    "ElevenLabsDubbingV2Client",
    "ElevenLabsMcpVoiceProvider",
    "ElevenLabsMusicProvider",
    "ElevenLabsRestVoiceProvider",
    "ElevenLabsScribeV3Client",
    "GeminiFlashTtsProvider",
    "HumanDeepFilterProvider",
    "Kokoro82mEnglishProvider",
    "SileroVadSegmenter",
    "TinyAvaPreviewProvider",
    "create_onnx_session_options",
    "trim_silence_edges_binary_search",
]
