"""Calibrated quantitative resilience primitives & VPS bulkheads for AI Video-Gen."""

from __future__ import annotations

import asyncio
import math
import random
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass

import httpx


class CircuitBreakerOpenError(RuntimeError):
    """Raised when a provider circuit breaker is open and refusing outbound calls."""

    def __init__(self, message: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


@dataclass(frozen=True)
class TimeoutProfile:
    """Calibrated HTTP and polling timeouts for video-gen control plane & CDN downloads."""

    connect_s: float = 5.0
    read_s: float = 15.0
    submit_read_s: float = 30.0
    download_read_s: float = 30.0
    download_total_deadline_s: float = 180.0
    retry_max_attempts: int = 3
    retry_base_s: float = 0.5
    retry_cap_s: float = 8.0
    poll_base_s: float = 2.0
    poll_cap_s: float = 15.0

    def as_httpx_timeout(self, *, read_s: float | None = None) -> httpx.Timeout:
        eff_read = self.read_s if read_s is None else read_s
        return httpx.Timeout(
            connect=self.connect_s,
            read=eff_read,
            write=self.read_s,
            pool=self.connect_s,
        )


DEFAULT_TIMEOUT_PROFILE = TimeoutProfile()


class SlidingWindowCircuitBreaker:
    """Time-windowed circuit breaker calibrated for low-volume video-gen APIs.

    Defaults: window=180s, min_samples=5, failure_threshold=0.5,
    open_cooldown=30s, half_open_successes=2 (0.116% false-trip at 5% error).
    """

    def __init__(
        self,
        *,
        window_s: float = 180.0,
        min_samples: int = 5,
        failure_threshold: float = 0.5,
        open_cooldown_s: float = 30.0,
        half_open_successes: int = 2,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if window_s <= 0 or min_samples < 1 or not (0.0 < failure_threshold <= 1.0):
            raise ValueError("Invalid circuit breaker parameters")
        if open_cooldown_s < 0 or half_open_successes < 1:
            raise ValueError("Invalid cooldown or half-open success threshold")
        self.window_s = float(window_s)
        self.min_samples = int(min_samples)
        self.failure_threshold = float(failure_threshold)
        self.open_cooldown_s = float(open_cooldown_s)
        self.half_open_successes = int(half_open_successes)
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._samples: deque[tuple[float, bool]] = deque()
        self._state: str = "closed"
        self._generation: int = 0
        self._opened_at: float = 0.0
        self._half_open_ok_count: int = 0
        self._half_open_in_flight: int = 0
        self._half_open_probe_token: int = 0
        self._token_seq: int = 0

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_s
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    def _maybe_transition_open_to_half_open_locked(self, now: float) -> None:
        if self._state == "open" and (now - self._opened_at) >= self.open_cooldown_s:
            self._state = "half_open"
            self._generation += 1
            self._half_open_ok_count = 0
            self._half_open_in_flight = 0
            self._half_open_probe_token = 0

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def remaining_cooldown_s(self) -> float:
        """Return remaining cooldown seconds while open (0.0 otherwise)."""
        with self._lock:
            if self._state != "open":
                return 0.0
            now = float(self._clock())
            return max(0.0, self.open_cooldown_s - (now - self._opened_at))

    @property
    def state(self) -> str:
        with self._lock:
            now = float(self._clock())
            self._maybe_transition_open_to_half_open_locked(now)
            return self._state

    def acquire_request_context(self) -> tuple[bool, int | None, int]:
        """Atomically admit a request and return `(allowed, half_open_probe_token, generation)`.

        When the breaker is HALF_OPEN, at most one recovery probe is admitted at a time
        and receives a unique positive integer token bound to the current generation so
        stale completions cannot release, pollute, or close another epoch's state.
        """
        with self._lock:
            now = float(self._clock())
            self._maybe_transition_open_to_half_open_locked(now)
            if self._state == "open":
                return False, None, self._generation
            if self._state == "half_open":
                if self._half_open_in_flight >= 1:
                    return False, None, self._generation
                self._half_open_in_flight = 1
                self._token_seq += 1
                self._half_open_probe_token = self._token_seq
                return True, self._half_open_probe_token, self._generation
            return True, None, self._generation

    def acquire_request_token(self) -> tuple[bool, int | None]:
        """Admit a request and return `(allowed, half_open_probe_token)`."""
        allowed, token, _ = self.acquire_request_context()
        return allowed, token

    def allow_request(self) -> bool:
        allowed, _ = self.acquire_request_token()
        return allowed

    def release_half_open_probe(
        self,
        probe_token: int | None = None,
        *,
        generation: int | None = None,
    ) -> None:
        """Release an in-flight half-open probe slot only if owned by `probe_token` & generation."""
        with self._lock:
            if generation is not None and generation != self._generation:
                return
            if self._state != "half_open" or self._half_open_in_flight <= 0:
                return
            if (
                probe_token is None
                or self._half_open_probe_token == 0
                or probe_token != self._half_open_probe_token
            ):
                return
            self._half_open_in_flight = 0
            self._half_open_probe_token = 0

    def record_success(
        self,
        *,
        probe_token: int | None = None,
        generation: int | None = None,
    ) -> None:
        with self._lock:
            if generation is not None and generation != self._generation:
                return
            if self._state == "open":
                return
            now = float(self._clock())
            if self._state == "half_open":
                if (
                    probe_token is None
                    or self._half_open_probe_token == 0
                    or probe_token != self._half_open_probe_token
                ):
                    return
                if self._half_open_in_flight > 0:
                    self._half_open_in_flight -= 1
                self._half_open_probe_token = 0
                self._half_open_ok_count += 1
                if (
                    self._half_open_ok_count >= self.half_open_successes
                    and self._half_open_in_flight == 0
                ):
                    self._state = "closed"
                    self._generation += 1
                    self._half_open_ok_count = 0
                    self._half_open_in_flight = 0
                    self._samples.clear()
                return
            self._prune(now)
            self._samples.append((now, True))

    def record_failure(
        self,
        *,
        probe_token: int | None = None,
        generation: int | None = None,
    ) -> None:
        with self._lock:
            if generation is not None and generation != self._generation:
                return
            if self._state == "open":
                return
            now = float(self._clock())
            if self._state == "half_open":
                if (
                    probe_token is None
                    or self._half_open_probe_token == 0
                    or probe_token != self._half_open_probe_token
                ):
                    return
                self._state = "open"
                self._generation += 1
                self._opened_at = now
                self._half_open_ok_count = 0
                self._half_open_in_flight = 0
                self._half_open_probe_token = 0
                self._samples.clear()
                return
            self._prune(now)
            self._samples.append((now, False))
            total = len(self._samples)
            if total >= self.min_samples:
                failures = sum(1 for _, ok in self._samples if not ok)
                if (failures / total) >= self.failure_threshold:
                    self._state = "open"
                    self._generation += 1
                    self._opened_at = now
                    self._half_open_ok_count = 0
                    self._half_open_in_flight = 0
                    self._half_open_probe_token = 0
                    self._samples.clear()


class AsyncTokenBucket:
    """Async token bucket with r = 0.85 * L / W and burst B = max(1, floor(0.5 * L))."""

    def __init__(
        self,
        *,
        limit: int,
        window_s: float,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if limit < 1 or window_s <= 0:
            raise ValueError("limit must be >= 1 and window_s > 0")
        self.limit = int(limit)
        self.window_s = float(window_s)
        self.rate: float = (0.85 * self.limit) / self.window_s
        self.capacity: float = float(max(1, math.floor(0.5 * self.limit)))
        self._tokens: float = self.capacity
        self._clock = clock or time.monotonic
        self._last_refill: float = float(self._clock())
        self._lock = threading.Lock()

    def _refill_locked(self, now: float) -> None:
        elapsed = max(0.0, now - self._last_refill)
        if elapsed > 0:
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
            self._last_refill = now

    def try_acquire(self, tokens: float = 1.0) -> tuple[bool, float]:
        """Attempt immediate token acquisition; returns `(allowed, retry_after_s)`."""
        if tokens <= 0:
            return True, 0.0
        with self._lock:
            now = float(self._clock())
            self._refill_locked(now)
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True, 0.0
            deficit = tokens - self._tokens
            wait_s = deficit / self.rate if self.rate > 0 else self.window_s
            return False, max(0.01, wait_s)

    async def acquire(
        self,
        tokens: float = 1.0,
        *,
        shutdown_event: asyncio.Event | None = None,
    ) -> bool:
        """Wait until tokens are available or shutdown_event fires. Returns False on shutdown."""
        while True:
            if shutdown_event is not None and shutdown_event.is_set():
                return False
            allowed, wait_s = self.try_acquire(tokens)
            if allowed:
                return True
            interrupted = await interruptible_sleep(wait_s, shutdown_event=shutdown_event)
            if interrupted:
                return False


class SlidingWindowRateLimiter:
    """Bounded-memory per-key sliding-window HTTP rate limiter (OrderedDict LRU + TTL)."""

    def __init__(
        self,
        *,
        max_requests: int = 30,
        window_s: float = 60.0,
        max_keys: int = 4096,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_requests < 1 or window_s <= 0:
            raise ValueError("max_requests must be >= 1 and window_s > 0")
        if max_keys < 1:
            raise ValueError("max_keys must be >= 1")
        self.max_requests = int(max_requests)
        self.window_s = float(window_s)
        self.max_keys = int(max_keys)
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()

    def check(self, key: str) -> tuple[bool, int]:
        """Record a hit if under budget; return `(allowed, retry_after_seconds)`."""
        with self._lock:
            now = float(self._clock())
            cutoff = now - self.window_s
            # Amortized O(1) LRU-head TTL eviction of expired idle keys
            while self._buckets:
                _oldest_key, oldest_dq = next(iter(self._buckets.items()))
                if not oldest_dq or oldest_dq[-1] <= cutoff:
                    self._buckets.popitem(last=False)
                else:
                    break

            dq = self._buckets.get(key)
            if dq is not None:
                while dq and dq[0] <= cutoff:
                    dq.popleft()
                self._buckets.move_to_end(key)
            else:
                while len(self._buckets) >= self.max_keys:
                    self._buckets.popitem(last=False)
                dq = deque()
                self._buckets[key] = dq

            if len(dq) >= self.max_requests:
                oldest = dq[0]
                retry_after = max(1, math.ceil((oldest + self.window_s) - now))
                return False, retry_after
            dq.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


def decorrelated_jitter_sleep(
    prev_sleep: float,
    *,
    base_s: float = 0.5,
    cap_s: float = 8.0,
    rng: random.Random | None = None,
) -> float:
    """Compute AWS-style decorrelated jitter sleep duration."""
    upper = max(base_s, prev_sleep * 3.0)
    sampled = (
        rng.uniform(base_s, upper)
        if rng is not None
        else random.uniform(base_s, upper)  # noqa: S311
    )
    return min(cap_s, sampled)


async def interruptible_sleep(
    seconds: float,
    *,
    shutdown_event: asyncio.Event | None = None,
) -> bool:
    """Sleep for `seconds` unless `shutdown_event` triggers first; return True if interrupted."""
    delay = max(0.0, float(seconds))
    if shutdown_event is None:
        await asyncio.sleep(delay)
        return False
    if shutdown_event.is_set():
        return True
    try:
        await asyncio.wait_for(shutdown_event.wait(), timeout=delay)
        return True
    except TimeoutError:
        return False


class VideoGenBulkheads:
    """Bounded VPS concurrency bulkheads (4-6 GiB RAM & TasksMax=64 safe)."""

    def __init__(
        self,
        *,
        max_concurrent_jobs: int = 3,
        max_concurrent_downloads: int = 2,
        max_concurrent_ffprobe: int = 2,
    ) -> None:
        self.max_concurrent_jobs = max(1, int(max_concurrent_jobs))
        self.max_concurrent_downloads = max(1, int(max_concurrent_downloads))
        self.max_concurrent_ffprobe = max(1, int(max_concurrent_ffprobe))
        self._jobs_sem = asyncio.Semaphore(self.max_concurrent_jobs)
        self._downloads_sem = asyncio.Semaphore(self.max_concurrent_downloads)
        self._ffprobe_sem = asyncio.Semaphore(self.max_concurrent_ffprobe)

    @property
    def jobs(self) -> asyncio.Semaphore:
        return self._jobs_sem

    @property
    def downloads(self) -> asyncio.Semaphore:
        return self._downloads_sem

    @property
    def ffprobe(self) -> asyncio.Semaphore:
        return self._ffprobe_sem
