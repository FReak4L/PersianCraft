# Security Policy

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities.
Report security issues privately via GitHub Security Advisories (`Security -> Advisories -> New draft security advisory`).

## Built-In Security Invariants

- **Zero Plaintext Secrets:** Production deployments load `PERSIANCRAFT_ELEVENLABS_API_KEY` and `PERSIANCRAFT_SESSION_SECRET` via `systemd` `LoadCredentialEncrypted` (`$CREDENTIALS_DIRECTORY`, mode `0400`).
- **Log & SSE Redaction:** `SecretRedactingFilter` strips `xi-api-key`, `Authorization`, `Bearer`, `sk_*`, `el_*`, and registered runtime secrets before logging or SSE framing.
- **Zero Autonomous Spend:** Imported external URLs/scripts are SSRF-validated, sanitized against HTML/BiDi spoofing, and locked in `DRAFT` until an authenticated operator confirms `expected_max_credits` against the 2-phase SQLite WAL `CreditLedger` and instant `synthesis_kill_switch`.
- **Sandboxed Rendering & Uploads:** Chrome CDP runs with loopback-only proxy allowlisting (`--proxy-server=http://127.0.0.1:0`), uploads use UUID filenames with magic-byte + SVG XSS checks, and `custom_html` overlays are isolated inside `<iframe sandbox="">`.
