"""Built-in 9-contract provider registration and hot-swappable JSON config application."""

from __future__ import annotations

import re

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
from persiancraft.providers.director.reel_remixer import ReelRemixerDirector
from persiancraft.providers.export import MultiPlatformExportProvider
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
    ElevenLabsRestVoiceProvider,
    GeminiFlashTtsProvider,
    HumanDeepFilterProvider,
    PiperFarsiProvider,
    TinyAvaPreviewProvider,
)

_NON_COMMERCIAL_LICENSE_RE = re.compile(
    r"(?:^|[\s\-_/])nc(?:$|[\s\-_/])|non[- ]?commercial",
    re.IGNORECASE,
)


def _is_non_commercial_manifest_config(config: dict[str, object]) -> bool:
    if config.get("commercial_safe") is False:
        return True
    if config.get("commercial_safe") is True:
        return False
    raw_license = config.get("license")
    return isinstance(raw_license, str) and bool(_NON_COMMERCIAL_LICENSE_RE.search(raw_license))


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
        # 1. Director (interactive_handoff=10, manual_editor=20, markdown_video_director=30,
        # reel_remixer_director=40 [opt-in])
        InteractiveHandoffDirector(),
        ManualEditorDirector(),
        MarkdownVideoDirector(),
        ReelRemixerDirector(),
        # 2. Voice
        ElevenLabsRestVoiceProvider(settings=settings),
        GeminiFlashTtsProvider(settings=settings),
        HumanDeepFilterProvider(),
        PiperFarsiProvider(),
        TinyAvaPreviewProvider(),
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
    ]

    for plugin in builtin_plugins:
        registry.register(plugin, replace=True)

    load_video_gen_plugins(registry, settings)

    plugins_config = settings.resolved_config_dir() / "plugins.json"
    registry.apply_config_file(plugins_config)
    if not effective_unrestricted:
        for manifest in registry.list_manifests():
            if manifest.enabled and _is_non_commercial_manifest_config(manifest.config):
                registry.configure(manifest.id, enabled=False)
    return registry
