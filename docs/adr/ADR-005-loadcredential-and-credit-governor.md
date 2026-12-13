# ADR-005: Secret Isolation (`LoadCredentialEncrypted`) & Atomic 2-Phase Credit Governor

| Field | Value |
| --- | --- |
| **Status** | Accepted |
| **Date** | 2026-12-11 |
| **Scope** | Secret management, admin authentication, billing safety, fail-closed credit ledger |
| **Related Contracts** | `Settings`, `CreditReservation` (`CreditLedgerEntry`), `JobStage.BUDGET_RESERVED`, `deploy/persiancraft-api.service`, `deploy/persiancraft-render@.service` |

## Context

PersianCraft Studio runs continuously on a Linux VPS, exposes an authenticated HTTPS Web Studio via Caddy, and holds a billable ElevenLabs API key. Two catastrophic failure modes must be prevented by design:

1. **Secret Exposure**: Storing plaintext API keys or session secrets in world-readable `.env` files, SQLite databases, logs, git commits, or shell history risks account compromise and unauthorized billing.
2. **Runaway Credit Burn**: A retry bug, UI double-click, runaway loop, or misconfigured script could silently exhaust an entire monthly ElevenLabs quota in minutes if credit accounting happens only *after* API calls succeed or relies on non-atomic in-memory counters.

## Decision

### 1. systemd `LoadCredentialEncrypted` Secret Precedence
- `persiancraft/core/settings.py` resolves production secrets in strict precedence order:
  1. `$CREDENTIALS_DIRECTORY/<name>` injected transiently in tmpfs by systemd (`LoadCredentialEncrypted=elevenlabs_api_key:...` and `LoadCredentialEncrypted=session_secret:...`).
  2. `PERSIANCRAFT_*` `SecretStr` fallback strictly for local development/testing.
- Encrypted credential blobs live in `/etc/credstore.encrypted/` (mode `0700`, sealed with host/TPM key via `systemd-creds encrypt`), readable only by root/systemd and decrypted into the service's private mount namespace at start time.
- Admin login passwords are stored exclusively as **Argon2id** hashes (`argon2-cffi`) in `PERSIANCRAFT_ADMIN_PASSWORD_HASH`; plaintext passwords are never persisted.
- `persiancraft/core/security.py` enforces defense-in-depth across the runtime boundary: automatic secret redaction (`xi-api-key`, `Authorization`, `Bearer`, `sk_*`, `el_*`, and registered runtime secrets), HMAC-signed session/CSRF tokens, SSRF private/CGNAT/link-local IP blocking, SVG sanitization (`<script>`, `foreignObject`, `xlink:href`, `<!ENTITY>`), and BiDi spoofing neutralization that explicitly preserves Persian ZWNJ (`U+200C`).
- Secrets are wrapped in Pydantic `SecretStr`, never written to SQLite, never serialized in API responses or handoff notes, and scanned in CI/pre-commit with `gitleaks`.

### 2. Fail-Closed 2-Phase Atomic Credit Governor (SQLite WAL)
Every paid cloud synthesis call executes a strict 2-phase protocol against SQLite in `WAL` mode (`data/persiancraft.db`):

1. **Phase 1 — Atomic `RESERVED` Gate (Before Any Network I/O)**:
   - Check `PERSIANCRAFT_SYNTHESIS_KILL_SWITCH` (default `false`; if `true`, reject immediately with zero network traffic).
   - Within an immediate SQLite transaction (`BEGIN IMMEDIATE`), verify all three ceilings against `SUM(reserved + committed)`:
     - `PERSIANCRAFT_MAX_CHARS_PER_REQUEST` (default `2500`)
     - `PERSIANCRAFT_MAX_CREDITS_PER_JOB` (default `5000`)
     - `PERSIANCRAFT_DAILY_CREDIT_CAP` (default `15000`, rolling UTC day)
   - Insert a `CreditLedgerEntry` with state `RESERVED` and commit the WAL transaction **before** opening the HTTP connection.
2. **Phase 2 — Reconcile (`COMMITTED` or `RELEASED`)**:
   - On HTTP 200 + atomic CAS write success: transition the ledger row `RESERVED -> COMMITTED` (updating actual billed character count if returned by provider headers).
   - On HTTP 4xx/5xx, timeout, or transport failure before audio commit: transition `RESERVED -> RELEASED` so failed requests do not permanently lock daily quota.
   - Any orphaned `RESERVED` rows left by an unexpected process kill are reconcilable on startup via bounded stale-reservation audit without ever under-counting spend.

## Alternatives Considered

- **Plaintext `.env` in Production**: Rejected. Plaintext files on disk are easily leaked by backups, misconfigured permissions, or accidental `cat`/copy operations.
- **Post-Hoc Usage Tracking Only**: Rejected. Concurrent requests or tight retry loops can exceed caps before post-hoc accounting reacts.
- **External Redis / Vault Server**: Rejected for 6 GiB VPS footprint. systemd `LoadCredentialEncrypted` + SQLite WAL provide zero-daemon-overhead cryptographic secret sealing and ACID concurrency.

## Consequences & Guardrails

- **Positive**: Zero plaintext production secrets in `/opt/persiancraft/`.
- **Positive**: Concurrent requests cannot race past `daily_credit_cap` due to SQLite `BEGIN IMMEDIATE` serialization.
- **Positive**: Flipping `PERSIANCRAFT_SYNTHESIS_KILL_SWITCH=true` halts all paid calls immediately while preserving `CAS_HIT` previews and overlay re-renders.
- **Trade-off**: Production secret rotation requires re-sealing with `systemd-creds encrypt` and restarting `persiancraft-api.service` (the offline render worker `deploy/persiancraft-render@.service` holds zero credentials).

## Verification Criteria

- `Settings.get_elevenlabs_api_key()` prefers `$CREDENTIALS_DIRECTORY/elevenlabs_api_key` over `PERSIANCRAFT_ELEVENLABS_API_KEY`.
- `deploy/persiancraft-api.service` includes `LoadCredentialEncrypted`, `MemoryMax=1.6G`, `PrivateTmp=yes`, `ProtectSystem=strict`, `NoNewPrivileges=yes`, `InaccessiblePaths` blocking `.env` and Chrome/FFmpeg, and restricted `ReadWritePaths`; `deploy/persiancraft-render@.service` enforces `PrivateNetwork=yes`, `MemoryMax=3.2G`, and zero credentials.
- Credit Governor tests verify rejection on kill-switch, per-request cap, per-job cap, daily cap, and automatic `RELEASED` transition on simulated HTTP error.
