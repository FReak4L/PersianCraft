"""Lifecycle HookBus introspection routes."""

from __future__ import annotations

from fastapi import APIRouter

from persiancraft.api.deps import ContainerDep, OperatorDep
from persiancraft.core.hooks import HookEvent

router = APIRouter(prefix="/api/v1/hooks", tags=["hooks"])


@router.get("")
def list_hooks(
    container: ContainerDep,
    _op: OperatorDep,
    event: HookEvent | None = None,
) -> dict:
    subs = container.hooks.list_subscriptions(event=event)
    return {
        "available_events": [e.value for e in HookEvent],
        "count": len(subs),
        "subscriptions": subs,
    }
