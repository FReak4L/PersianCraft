# ADR-001: Dual ElevenLabs Protocol Architecture (Deterministic REST Primary + Isolated Read-Only MCP)

| Field | Value |
| --- | --- |
| **Status** | Accepted |
| **Date** | 2026-12-11 |
| **Scope** | Voice synthesis transport, credit governance, agent tooling isolation |
| **Related Contracts** | `VoiceProvider`, `AudioConfigSpec`, `Settings.elevenlabs_*`, `.agents/mcp_config.json.example` |

## Context

ElevenLabs exposes both a deterministic HTTPS REST API (`https://api.elevenlabs.io`) and a hosted Model Context Protocol (MCP) server (`https://api.elevenlabs.io/v1/mcp`). While MCP is convenient for interactive developer or assistant discovery (listing available voices, checking models, inspecting pronunciation dictionaries, or checking subscription quotas), letting an LLM agent directly invoke paid speech synthesis tools over MCP introduces severe operational risks:

1. **Credit Governance Bypass**: Ad-hoc MCP synthesis calls bypass PersianCraft's 2-phase SQLite WAL Credit Ledger (`RESERVED -> COMMITTED | RELEASED`), per-request/per-job/daily caps, and emergency `synthesis_kill_switch`.
2. **Loss of Determinism & Precision**: PersianCraft requires raw `pcm_24000` output, exact character-level alignment timestamps (`/with-timestamps`), deterministic `seed` control, and atomic writes into block-level Content-Addressed Storage (`assets/audio_cas/`).
3. **Global Tooling Pollution**: Registering ElevenLabs MCP globally inside `~/.gemini/config/mcp_config.json` or `cilipy` exposes studio credentials and paid endpoints to unrelated sessions.

## Decision

PersianCraft Studio adopts a **strict Dual-Protocol Architecture**:

1. **Primary Production Synthesis Path — Deterministic REST API (`elevenlabs_rest`)**:
   - All default paid audio synthesis flows through `VoiceProvider` (`id="elevenlabs_rest"`) over `https://api.elevenlabs.io` (`POST /v1/text-to-speech/{voice_id}/with-timestamps`).
   - Every synthesis call is gated by `HookEvent.BEFORE_TTS_SPEND`, the 2-phase Credit Governor, and Block-Level CAS lookup.
   - Pricing estimation in `VoiceProvider.estimate_credits(text, model_id, promo_mult)` supports `PERSIANCRAFT_ELEVENLABS_MCP_PROMO_ACTIVE` only as an explicit, audited configuration flag rather than implicit magic.
2. **Secondary Optional MCP Tier — Isolated `ElevenLabsMcpVoiceProvider` (`elevenlabs_mcp`) & Read-Only Dev Config**:
   - The optional MCP provider (`persiancraft/providers/voice/elevenlabs_mcp.py`, `id="elevenlabs_mcp"`, `auth_scheme="oauth2.1+cimd"`) ships **disabled by default** (`enabled=False`, `smoke_test_verified=False`), enforces a strict `daily_cap=1000` with `two_take_warning=True`, and falls back automatically to `fallback_provider="elevenlabs_rest"`.
   - For local developer/agent tooling, an isolated project-local configuration template lives at `.agents/mcp_config.json.example` pointing to `https://api.elevenlabs.io/v1/mcp`.
   - It enforces an explicit read-only `enabledTools` allowlist (`search_voices`, `get_voice`, `list_models`, `get_user_subscription`, `list_pronunciation_dictionaries`) and explicitly disables all paid/mutating tools (`text_to_speech`, `text_to_dialogue`, `sound_generation`, `voice_clone`, `delete_voice`).
   - It is NEVER merged into global `cilipy` or host-wide agent MCP configs.

## Alternatives Considered

- **MCP-Only Integration**: Rejected. Makes atomic 2-phase credit reservation, raw PCM 24 kHz binary streaming, and deterministic CAS caching brittle and vulnerable to uncontrolled agent retries.
- **REST-Only with Zero MCP Support**: Viable for production, but providing a strictly sandboxed, read-only `.agents/mcp_config.json.example` improves developer ergonomics when inspecting voices and subscription status without risking accidental spend.

## Consequences & Guardrails

- **Positive**: 100% of billable character spend is auditable in SQLite WAL, protected by `PERSIANCRAFT_SYNTHESIS_KILL_SWITCH`, and deduplicated in CAS.
- **Positive**: Zero credential or tool leakage into global host agent configs.
- **Trade-off**: Developers wanting interactive voice discovery in local dev must opt in by copying `.agents/mcp_config.json.example` locally and exporting a scoped dev key.

## Verification Criteria

- `.agents/mcp_config.json.example` is valid JSON, contains zero hardcoded keys, and excludes all synthesis/mutation tools from `enabledTools`.
- `Settings` keeps `elevenlabs_base_url` and `elevenlabs_mcp_url` separated and resolves API keys via `LoadCredentialEncrypted` first.
- No production pipeline path invokes the MCP endpoint for audio synthesis.
