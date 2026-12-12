"""Pronunciation dictionary CRUD and Credit Ledger visibility routes."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from persiancraft.api.deps import ContainerDep, OperatorDep
from persiancraft.core.ledger import (
    estimate_music_credits,
    estimate_scribe_cost_usd,
    estimate_sfx_credits,
    estimate_tts_credits,
)
from persiancraft.core.persian_tones import list_tone_presets
from persiancraft.core.security import redact_secrets
from persiancraft.providers.persian_nlp import PersianTextPipeline

router = APIRouter(prefix="/api/v1", tags=["audio-and-credits"])


class PronDictEntryRequest(BaseModel):
    term: str = Field(min_length=1, max_length=120)
    rule_type: Literal["alias", "phoneme"] = "alias"
    replacement: str = Field(min_length=1, max_length=200)
    alphabet: Literal["ipa", "cmu-arpabet"] | None = None
    lang: Literal["fa", "en"] = "fa"
    notes: str | None = None


class CreditEstimateRequest(BaseModel):
    text: str | None = None
    model_id: str = "eleven_v4_turbo"
    sfx_duration_seconds: float | None = Field(default=None, ge=0.5, le=30.0)
    music_duration_seconds: float | None = Field(default=None, ge=1.0, le=600.0)
    music_model_id: str = "music_v2_5"
    scribe_duration_seconds: float | None = Field(default=None, ge=1.0, le=36_000.0)
    promo_mult: float = Field(default=1.0, gt=0.0, le=2.0)


class PersianPrepareRequest(BaseModel):
    display_text: str = Field(min_length=1, max_length=2500)
    tts_text: str | None = Field(default=None, max_length=2500)
    tone_id: str = Field(default="conversational_tehrani", min_length=1, max_length=64)


@router.get("/pronunciation-dict")
def list_pron_dict(
    container: ContainerDep,
    _op: OperatorDep,
    lang: str | None = None,
) -> dict:
    entries = container.db.list_pron_entries(lang=lang)
    return {"count": len(entries), "entries": entries}


@router.post("/pronunciation-dict")
def upsert_pron_dict(
    body: PronDictEntryRequest,
    container: ContainerDep,
    operator: OperatorDep,
) -> dict:
    row = container.db.upsert_pron_entry(
        body.term,
        body.rule_type,
        body.replacement,
        alphabet=body.alphabet,
        lang=body.lang,
        notes=body.notes,
    )
    container.db.append_audit_log(operator, "upsert_pron_entry", target=body.term)
    return {"entry": row}


@router.delete("/pronunciation-dict/{term}")
def delete_pron_dict(
    term: str,
    container: ContainerDep,
    operator: OperatorDep,
) -> dict:
    deleted = container.db.delete_pron_entry(term)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Term not found")
    container.db.append_audit_log(operator, "delete_pron_entry", target=term)
    return {"deleted": True, "term": term}


@router.get("/credits/summary")
def credits_summary(
    container: ContainerDep,
    _op: OperatorDep,
) -> dict:
    used = container.ledger.daily_spent_or_reserved()
    cap = container.settings.daily_credit_cap
    return {
        "daily_used_or_reserved": used,
        "daily_cap": cap,
        "daily_remaining": max(0, cap - used),
        "max_credits_per_job": container.settings.max_credits_per_job,
        "max_chars_per_request": container.settings.max_chars_per_request,
        "kill_switch": container.ledger.is_kill_switch_active(),
    }


@router.post("/credits/estimate")
def estimate_credits_endpoint(
    body: CreditEstimateRequest,
    _op: OperatorDep,
) -> dict:
    result: dict = {"promo_mult": body.promo_mult}
    if body.text is not None:
        result["tts_credits"] = estimate_tts_credits(
            body.text, body.model_id, promo_mult=body.promo_mult
        )
        result["model_id"] = body.model_id
        result["char_count"] = len(body.text)
    if body.sfx_duration_seconds is not None:
        result["sfx_credits"] = estimate_sfx_credits(
            body.sfx_duration_seconds, promo_mult=body.promo_mult
        )
    if body.music_duration_seconds is not None:
        try:
            result["music_credits"] = estimate_music_credits(
                body.music_duration_seconds,
                model_id=body.music_model_id,
                promo_mult=body.promo_mult,
            )
            result["music_model_id"] = body.music_model_id
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=redact_secrets(str(exc)),
            ) from exc
    if body.scribe_duration_seconds is not None:
        result["scribe_cost_usd"] = estimate_scribe_cost_usd(body.scribe_duration_seconds)
    return result


@router.get("/persian/tones")
def get_persian_tones(_op: OperatorDep) -> dict:
    presets = [preset.model_dump() for preset in list_tone_presets()]
    return {"count": len(presets), "tones": presets}


@lru_cache(maxsize=1)
def _get_persian_text_pipeline() -> PersianTextPipeline:
    """Return a cached, thread-safe singleton PersianTextPipeline instance."""
    return PersianTextPipeline()


@router.post("/persian/prepare")
def prepare_persian_tracks(
    body: PersianPrepareRequest,
    _op: OperatorDep,
) -> dict:
    pipeline = _get_persian_text_pipeline()
    try:
        display_out, tts_out, report = pipeline.prepare(
            body.display_text,
            tts_text=body.tts_text,
            tone_id=body.tone_id,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=redact_secrets(str(exc)),
        ) from exc
    return {
        "display_text": display_out,
        "tts_text": tts_out,
        "report": report,
    }
