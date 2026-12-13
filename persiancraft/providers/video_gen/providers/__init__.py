"""Built-in modular AI Video-Gen provider adapters."""

from __future__ import annotations

from persiancraft.providers.video_gen.providers.blender_local import BlenderLocalVideoProvider
from persiancraft.providers.video_gen.providers.jenca import JencaVideoProvider

__all__ = [
    "BlenderLocalVideoProvider",
    "JencaVideoProvider",
]
