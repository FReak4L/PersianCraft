"""Media providers (hero art, TASL real photos, commercial matting, vector motion, uploads)."""

from persiancraft.providers.media.adapters import (
    HeroArtMediaProvider,
    RealPhotoTaslProvider,
    UserUploadMediaProvider,
    VectorMotionProvider,
)
from persiancraft.providers.media.matting import (
    ALLOWED_MATTING_MODELS,
    BLOCKED_MATTING_MODELS,
    CommercialMattingProvider,
)

__all__ = [
    "ALLOWED_MATTING_MODELS",
    "BLOCKED_MATTING_MODELS",
    "CommercialMattingProvider",
    "HeroArtMediaProvider",
    "RealPhotoTaslProvider",
    "UserUploadMediaProvider",
    "VectorMotionProvider",
]
