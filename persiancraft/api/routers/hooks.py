"""Lifecycle HookBus introspection routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from persiancraft.api.deps import get_container, require_operator
from persiancraft.core.container import StudioContainer
from persiancraft.core.hooks import HookEvent

router = APIRouter(prefix="/api/v1/hooks", tags=["hooks"])


@router.get("")
def list_hooks(
    event: HookEvent | None = None,
    container: StudioContainer = Depends(get_container),
    _op: str = Depends(require_operator),
) -> dict:
    subs = container.hooks.list_subscriptions(event=event)
    return {
        "available_events": [e.value for e in HookEvent],
        "count": len(subs),
        "subscriptions": subs,
    }
