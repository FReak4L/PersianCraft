"""Built-in 9-contract provider registration and hot-swappable JSON config application."""

from __future__ import annotations

from persiancraft.core.plugins import PluginRegistry
from persiancraft.core.settings import Settings
from persiancraft.providers.aligner import (
    ElevenLabsNativeAligner,
    FasterWhisperStableTsAligner,
    MmsOnnxQ8Aligner,
)
from persiancraft.providers.audio import FfmpegTwoPassAudioMaster
from persiancraft.providers.director import (
    InteractiveHandoffDirector,
    ManualEditorDirector,
    MarkdownVideoDirector,
)
from persiancraft.providers.export import (
    MultiPlatformExportProvider,
    OpenTimelineExportProvider,
)
from persiancraft.providers.media import (
    CommercialMattingProvider,
    HeroArtMediaProvider,
    RealPhotoTaslProvider,
    UserUploadMediaProvider,
    VectorMotionProvider,
)
from persiancraft.providers.overlays import BuiltinOverlayProvider, SponsorAdOverlayProvider
from persiancraft.providers.qa import DeterministicQaCritic
from persiancraft.providers.render import Chrome158CdpFfmpegBackend
from persiancraft.providers.video_gen.registry import load_video_gen_plugins
from persiancraft.providers.voice import (
    Ava82mFallbackProvider,
    ElevenLabsMcpVoiceProvider,
    ElevenLabsRestVoiceProvider,
    GeminiFlashTtsProvider,
    HumanDeepFilterProvider,
    Kokoro82mEnglishProvider,
    TinyAvaPreviewProvider,
)


def register_builtin_plugins(
    registry: PluginRegistry,
    settings: Settings,
    *,
    allow_unrestricted_licenses: bool | None = None,
) -> PluginRegistry:
    """Register all built-in plugins across all 9 PluginKinds and apply config/plugins.json."""
    effective_unrestricted = (
        bool(settings.unrestricted_licenses)
        if allow_unrestricted_licenses is None
        else bool(allow_unrestricted_licenses)
    )
    builtin_plugins = [
        # 1. Director (interactive_handoff=10, manual_editor=20, markdown_video_director=30)
        InteractiveHandoffDirector(),
        ManualEditorDirector(),
        MarkdownVideoDirector(),
        # 2. Voice
        ElevenLabsRestVoiceProvider(settings=settings),
        ElevenLabsMcpVoiceProvider(settings=settings),
        GeminiFlashTtsProvider(settings=settings),
        HumanDeepFilterProvider(),
        Ava82mFallbackProvider(),
        TinyAvaPreviewProvider(),
        Kokoro82mEnglishProvider(),
        # 3. Aligner
        ElevenLabsNativeAligner(),
        FasterWhisperStableTsAligner(allow_unrestricted_licenses=effective_unrestricted),
        MmsOnnxQ8Aligner(allow_unrestricted_licenses=effective_unrestricted),
        # 4. Media
        HeroArtMediaProvider(),
        RealPhotoTaslProvider(),
        CommercialMattingProvider(allow_unrestricted_licenses=effective_unrestricted),
        VectorMotionProvider(),
        UserUploadMediaProvider(),
        # 5. Overlay
        BuiltinOverlayProvider(),
        SponsorAdOverlayProvider(),
        # 6. Audio Master
        FfmpegTwoPassAudioMaster(),
        # 7. Render
        Chrome158CdpFfmpegBackend(settings=settings),
        # 8. QA Critic
        DeterministicQaCritic(settings=settings),
        # 9. Export
        MultiPlatformExportProvider(),
        OpenTimelineExportProvider(),
    ]

    for plugin in builtin_plugins:
        registry.register(plugin, replace=True)

    load_video_gen_plugins(registry, settings)

    plugins_config = settings.resolved_config_dir() / "plugins.json"
    registry.apply_config_file(plugins_config)
    return registry
