"""Zero-mandatory-dependency Persian NLP adapter package."""

from __future__ import annotations

from persiancraft.providers.persian_nlp.adapters import (
    HOMORICH_HOMOGRAPHS,
    ParsiNormTtsVerbalizer,
    PersianG2pTinyAdapter,
    PersianTextPipeline,
    ShekarNormalizerAdapter,
    compute_persian_wer,
    create_onnx_session_options,
    persian_int_to_words,
    persian_number_to_words,
)

__all__ = [
    "HOMORICH_HOMOGRAPHS",
    "ParsiNormTtsVerbalizer",
    "PersianG2pTinyAdapter",
    "PersianTextPipeline",
    "ShekarNormalizerAdapter",
    "compute_persian_wer",
    "create_onnx_session_options",
    "persian_int_to_words",
    "persian_number_to_words",
]
