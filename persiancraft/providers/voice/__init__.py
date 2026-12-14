"""Voice providers (cloud REST v4/v3, Gemini Flash TTS backup, and local CPU DSP/VAD/preview)."""

from persiancraft.providers.voice.elevenlabs_rest import ElevenLabsRestVoiceProvider
from persiancraft.providers.voice.local_fallbacks import (
    GeminiFlashTtsProvider,
    HumanDeepFilterProvider,
    PiperFarsiProvider,
    SileroVadSegmenter,
    TinyAvaPreviewProvider,
    create_onnx_session_options,
    trim_silence_edges_binary_search,
)

__all__ = [
    "ElevenLabsRestVoiceProvider",
    "GeminiFlashTtsProvider",
    "HumanDeepFilterProvider",
    "PiperFarsiProvider",
    "SileroVadSegmenter",
    "TinyAvaPreviewProvider",
    "create_onnx_session_options",
    "trim_silence_edges_binary_search",
]
