"""Async Lifecycle Event / HookBus enabling zero-core-edit extensions."""

from __future__ import annotations

import copy
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class HookEvent(StrEnum):
    BEFORE_SCRIPT_LOCK = "before_script_lock"
    BEFORE_TTS_SPEND = "before_tts_spend"
    AFTER_AUDIO_COMMIT = "after_audio_commit"
    BEFORE_COMPOSE_LAYERS = "before_compose_layers"
    AFTER_COMPOSE_LAYERS = "after_compose_layers"
    BEFORE_RENDER = "before_render"
    AFTER_RENDER = "after_render"
    BEFORE_EXPORT = "before_export"


HookHandler = Callable[[dict[str, Any]], dict[str, Any] | None | Awaitable[dict[str, Any] | None]]


@dataclass(order=True)
class HookSubscription:
    priority: int
    subscriber_id: str = field(compare=False)
    event: HookEvent = field(compare=False)
    handler: HookHandler = field(compare=False)
    critical: bool = field(default=False, compare=False)
    description: str = field(default="", compare=False)


class HookBus:
    """Deterministic priority-ordered lifecycle hook bus with non-critical error isolation."""

    def __init__(self) -> None:
        self._subs: dict[HookEvent, list[HookSubscription]] = {e: [] for e in HookEvent}

    def subscribe(
        self,
        event: HookEvent,
        subscriber_id: str,
        handler: HookHandler,
        *,
        priority: int = 100,
        critical: bool = False,
        description: str = "",
    ) -> None:
        self.unsubscribe(event, subscriber_id)
        sub = HookSubscription(
            priority=priority,
            subscriber_id=subscriber_id,
            event=event,
            handler=handler,
            critical=critical,
            description=description,
        )
        self._subs[event].append(sub)
        self._subs[event].sort()

    def unsubscribe(self, event: HookEvent, subscriber_id: str) -> bool:
        before = len(self._subs[event])
        self._subs[event] = [s for s in self._subs[event] if s.subscriber_id != subscriber_id]
        return len(self._subs[event]) < before

    def list_subscriptions(self, event: HookEvent | None = None) -> list[dict[str, Any]]:
        events = [event] if event else list(HookEvent)
        out: list[dict[str, Any]] = []
        for ev in events:
            for s in self._subs[ev]:
                out.append(
                    {
                        "event": ev.value,
                        "subscriber_id": s.subscriber_id,
                        "priority": s.priority,
                        "critical": s.critical,
                        "description": s.description,
                    }
                )
        return out

    async def emit(
        self, event: HookEvent, payload: dict[str, Any]
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Dispatch event sequentially by priority; handlers may return updated payload."""
        current = copy.deepcopy(payload)
        errors: list[dict[str, Any]] = []
        for sub in list(self._subs[event]):
            candidate = current if sub.critical else copy.deepcopy(current)
            try:
                res = sub.handler(candidate)
                if inspect.isawaitable(res):
                    res = await res
                if isinstance(res, dict):
                    current = res
            except Exception as exc:
                if sub.critical:
                    raise
                errors.append(
                    {
                        "event": event.value,
                        "subscriber_id": sub.subscriber_id,
                        "error_type": type(exc).__name__,
                    }
                )
        return current, errors
