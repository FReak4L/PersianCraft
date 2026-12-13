# PersianCraft Core Invariants (SQLite, Ledger, CAS, Security, API & Systemd)

> Live baseline: `main @ c7160ed`. Items tagged **[Target: Track A]** represent V6 hardening targets enforced as Track A lands.

## 1. Security & Settings (`persiancraft/core/security.py`, `settings.py`, `container.py`)
- `ssrf_safe_fetch()` validates ALL resolved IPs, connects IPv4-first with IPv6 fallback using `extensions={"sni_hostname": ascii_sni}` + `Host`, enforces `allowed_ports={443}`, bounds total DNS+connect+stream time with `asyncio.timeout(timeout)`, and coalesces per-host DNS lookups (single-flight + short-TTL cache, `max_workers=8`) **[Target: Track A]**.
- `_detect_magic_format()` and `validate_upload_bytes()` in `persiancraft/core/security.py` remain strictly preserved security boundaries.
- `sanitize_exception_message()` traverses `BaseExceptionGroup.exceptions` recursively; `redact_value()` scrubs `set`, `frozenset`, `httpx.Request`, and all 5 video-gen keys (`jenca`, `fal`, `wavespeed`, `higgsfield`, `runpod_comfy`) **[Target: Track A]**.
- `revoke_session_token()` retains full `exp` ONLY when `secret` is provided and HMAC-verified (preserving `_MAX_REVOCATION_TTL_SECONDS` cap when `secret is None` to prevent unverified permanent-pin DoS); `is_token_revoked()` caches persisted DB `expires_at` **[Target: Track A]**.
- `Settings` overrides `settings_customise_sources()` so `$CREDENTIALS_DIRECTORY` (`SecretsSettingsSource`) > `env` > `.env` (`AliasChoices` for all 5 provider keys); no `os.environ.get()` in `get_provider_api_key()` **[Target: Track A]**.
- `StudioContainer.aclose()` drains `videogen_db_executor` off-loop (`asyncio.to_thread`), isolates every step in `try/finally`, closes plugin hooks, and clears `security._REVOCATION_STORE` (`persiancraft/core/security.py:56`) when bound to `self.db` **[Target: Track A]**.

## 2. SQLite WAL, CreditLedger & POSIX CAS (`persiancraft/core/db.py`, `ledger.py`, `cas.py`)
- Connections use Python 3.12+ `autocommit=True`. Nesting `transaction(immediate=True)` inside an active `DEFERRED` transaction MUST raise `sqlite3.OperationalError` (while keeping `IMMEDIATE`-in-`IMMEDIATE` `SAVEPOINT` valid) **[Target: Track A]**.
- Each `_ThreadConnHolder` owns a `threading.RLock` + `closed` flag held across `read_connection()`/`transaction()` and acquired by `close_all()` before rollback+close **[Target: Track A]**.
- Spend partitioning uses case-sensitive, literal-underscore `provider GLOB 'video_gen:*'` / `NOT GLOB 'video_gen:*'`. `reserve()` rejects `video_gen:` providers **[Target: Track A]**.
- `reconcile_stale_reservations()` queries `min(ttl_seconds, video_gen_stale_ttl_s)`; `reconcile_unknown_outcomes()` skips active jobs and fresh heartbeats **[Target: Track A]**.
- `<cas_dir>/.cas.lock` is permanent (NEVER unlinked): `LOCK_SH` for `get_entry`/`put_atomic`, `LOCK_EX` for `gc_unreferenced`, always acquired BEFORE `db.transaction()`. `_atomic_write_bytes()` calls `os.fsync(dir_fd)` after `os.replace()`. Never unlink promoted blobs on DB error **[Target: Track A]**.

## 3. API, MCP & Systemd (`persiancraft/api/`, `persiancraft/mcp_server.py`, `deploy/*.service`)
- `_ObservabilityASGIMiddleware` wraps `receive` for `http.disconnect` -> records HTTP `499` (never `500`), preserving `5xx` for server-side errors without client disconnect, with strictly synchronous `finally:` **[Target: Track A]**.
- `CircuitBreakerOpenError` -> HTTP `503` + integer `Retry-After`; Pydantic `ValidationError` -> HTTP `422` **[Target: Track A]**.
- `SlidingWindowRateLimiter` uses `collections.OrderedDict` (`max_keys=4096`) with amortized O(1) LRU-head TTL eviction **[Target: Track A]**.
- `mcp_server.py:studio_health` validates canonical `(data_dir.resolve(), (data_dir / "renders").resolve())`, receipt filename allowlist (`qa_receipt*.json`, `*.qa.json`), open-once `os.fstat` `S_ISREG` + `<= 256 KiB` bounded read in `verify_receipt()`, and keeps `verify_receipt()` inside `try/except` **[Target: Track A]**.
- Systemd migrates from `DynamicUser=yes` (`deploy/persiancraft-render.service`) to static `persiancraft-api` / `persiancraft-render` users + shared `persiancraft-ipc` group, template `deploy/persiancraft-render@.service` (`%i`, no `WantedBy=multi-user.target`), `InaccessiblePaths=-/opt/persiancraft/.env`, and Chromium userns `SystemCallFilter=chroot pivot_root unshare setns mount umount2` **[Target: Track A]**.
