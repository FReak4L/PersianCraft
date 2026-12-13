"""Built-in modular AI Video-Gen provider adapters."""

from __future__ import annotations

from persiancraft.providers.video_gen.providers.blender_local import BlenderLocalVideoProvider
from persiancraft.providers.video_gen.providers.fal import FalVideoProvider
from persiancraft.providers.video_gen.providers.higgsfield import HiggsfieldVideoProvider
from persiancraft.providers.video_gen.providers.jenca import JencaVideoProvider
from persiancraft.providers.video_gen.providers.runpod_comfy import RunpodComfyVideoProvider
from persiancraft.providers.video_gen.providers.wavespeed import WavespeedVideoProvider

__all__ = [
    "BlenderLocalVideoProvider",
    "FalVideoProvider",
    "HiggsfieldVideoProvider",
    "JencaVideoProvider",
    "RunpodComfyVideoProvider",
    "WavespeedVideoProvider",
]
