"""Pronunciation dictionary CRUD and Credit Ledger visibility routes."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from persiancraft.api.deps import get_container, require_operator
from persiancraft.core.container import StudioContainer
from persiancraft.core.ledger import estimate_sfx_credits, estimate_tts_credits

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
    promo_mult: float = Field(default=1.0, gt=0.0, le=2.0)


@router.get("/pronunciation-dict")
def list_pron_dict(
    lang: str | None = None,
    container: StudioContainer = Depends(get_container),
    _op: str = Depends(require_operator),
) -> dict:
    entries = container.db.list_pron_entries(lang=lang)
    return {"count": len(entries), "entries": entries}


@router.post("/pronunciation-dict")
def upsert_pron_dict(
    body: PronDictEntryRequest,
    container: StudioContainer = Depends(get_container),
    operator: str = Depends(require_operator),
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
    container: StudioContainer = Depends(get_container),
    operator: str = Depends(require_operator),
) -> dict:
    deleted = container.db.delete_pron_entry(term)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Term not found")
    container.db.append_audit_log(operator, "delete_pron_entry", target=term)
    return {"deleted": True, "term": term}


@router.get("/credits/summary")
def credits_summary(
    container: StudioContainer = Depends(get_container),
    _op: str = Depends(require_operator),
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
    _op: str = Depends(require_operator),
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
    return result
