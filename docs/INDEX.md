# PersianCraft Studio — Master Documentation Index

**Version 2.2.0** · Living Docs Governance & HADS-Aligned Hub · `FReak4L/PersianCraft`

## AI Manifest

- **Purpose:** Canonical routing table assigning one authoritative owner per fact across human and Claude Code documentation.
- **Read first:** The Living Docs Governance table and Context-Routing Matrix below; jump directly to the single canonical file for your task.
- **Skip:** Do not load multiple deep reference docs when one canonical owner answers the question.

---

## 1. Living Docs Governance (One Canonical Owner Per Fact)

**[SPEC]**
Every document in this repository owns one non-overlapping role so documentation cannot drift from code:

| Governance Role | Authoritative Owner(s) | Scope | Never Duplicates |
|---|---|---|---|
| **Front Door** | [`README.md`](../README.md) | Project identity, quickstart, capability overview, hardware matrix, deployment summary | Deep endpoint tables or per-flag CLI specs |
| **Agent Constitution** | [`CLAUDE.md`](../CLAUDE.md), [`AGENTS.md`](../AGENTS.md), [`TIERS.md`](../TIERS.md) | Claude Code commands, locked invariants, 6-step agent workflow, model-tier authority | Long architectural prose or API schemas |
| **Architect Skill** | [`.claude/skills/persiancraft-architect/SKILL.md`](../.claude/skills/persiancraft-architect/SKILL.md) | 5-stage contract-first audit funnel & progressive `references/*.md` | End-user video authoring instructions |
| **System Map** | [`docs/ARCHITECTURE.md`](ARCHITECTURE.md), [`docs/c4/c4-architecture.md`](c4/c4-architecture.md) | Dataflow, `JobStage` FSM, 9 `PluginKind` protocols, 8 `HookEvent` points, render paths, dual CAS | Per-env-var defaults or MCP tool signatures |
| **Claude & MCP Guide** | [`docs/CLAUDE_ECOSYSTEM.md`](CLAUDE_ECOSYSTEM.md), [`persiancraft/agent_docs/`](../persiancraft/agent_docs/agent_workflow.md) | `.mcp.json` setup, all 11 MCP tools, 3 MCP resources, error hints, progressive disclosure | REST API routes or Blender workstation setup |
| **Capability Catalog** | [`docs/CAPABILITIES_CATALOG.md`](CAPABILITIES_CATALOG.md) | Exhaustive catalog of every subsystem, 27 plugins, NLP, VideoGen, Tier-2 opt-in modules, scenes, themes | Systemd unit files or CI workflow YAML |
| **CLI & API Reference** | [`docs/CLI_AND_API_REFERENCE.md`](CLI_AND_API_REFERENCE.md) | All 9 CLI commands & flags, exit codes, `persiancraft-mcp` CLI, all 43 FastAPI routes & auth | Architecture diagrams or ADR rationale |
| **Security, QA & Ops** | [`docs/SECURITY_QA_AND_OPERATIONS.md`](SECURITY_QA_AND_OPERATIONS.md), [`SECURITY.md`](../SECURITY.md) | 17+23 linter rules, Gate 4 Media QA, 22 evals, 38 env vars, Zero-Trust controls, systemd/Caddy | MCP client setup or `VIDEO.md` grammar |
| **Specialized Workflows** | [`docs/OFFLINE_3D_BLENDER_WORKFLOW.md`](OFFLINE_3D_BLENDER_WORKFLOW.md), [`GLOSSARY.md`](../GLOSSARY.md) | Offline GPU Blender 4.3–5.3 cutaway workstation lane & domain terminology | Runtime API/CLI references |
| **Decision History** | [`docs/adr/`](adr/ADR-001-dual-elevenlabs-protocol.md), [`CHANGELOG.md`](../CHANGELOG.md) | Durable ADRs (001–006) & release-please generated release history | Live runtime settings or mutable status |

---

## 2. Diátaxis Navigation Matrix (Humans & Claude)

**[SPEC]**

| Quadrant | Need | Document |
|---|---|---|
| **Tutorial / Onboarding** | Clone, install, run tests, render a zero-credit `3x2` contact sheet | [`README.md`](../README.md#quickstart-local-development) |
| **Tutorial / Authoring** | Write a lossless Persian `VIDEO.md` script (6 tested capsule examples) | [`persiancraft/agent_docs/video_md.md`](../persiancraft/agent_docs/video_md.md) |
| **How-To / Claude Code** | Connect Claude Code / Claude Desktop to `persiancraft-mcp` safely | [`docs/CLAUDE_ECOSYSTEM.md`](CLAUDE_ECOSYSTEM.md) |
| **How-To / 3D Cutaway** | Render offline 3D plates with Blender GPU workstation + CAS ingest | [`docs/OFFLINE_3D_BLENDER_WORKFLOW.md`](OFFLINE_3D_BLENDER_WORKFLOW.md) |
| **How-To / Production** | Seal `systemd-creds`, deploy dual-unit `systemd` + Caddy TLS 1.3 | [`docs/SECURITY_QA_AND_OPERATIONS.md`](SECURITY_QA_AND_OPERATIONS.md) |
| **Explanation / Design** | Understand Dual-Track, 9 Protocols, 3 Render Engines, Dual CAS | [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) & [`docs/c4/c4-architecture.md`](c4/c4-architecture.md) |
| **Explanation / ADRs** | Why dual ElevenLabs, PCM 24kHz, Block CAS, Credit Governor, Overlays | [`docs/adr/`](adr/ADR-001-dual-elevenlabs-protocol.md) |
| **Reference / Features** | Inspect every granular feature, 27 plugins, 5 VideoGen providers, Tier-2 opt-ins | [`docs/CAPABILITIES_CATALOG.md`](CAPABILITIES_CATALOG.md) |
| **Reference / Interfaces** | Look up every CLI flag, exit code, and all 43 REST API endpoints | [`docs/CLI_AND_API_REFERENCE.md`](CLI_AND_API_REFERENCE.md) |
| **Reference / Governance** | Look up all 17+23 linter rules, 22 evals, 38 env vars, Gate 4 Media QA | [`docs/SECURITY_QA_AND_OPERATIONS.md`](SECURITY_QA_AND_OPERATIONS.md) |

---

## 3. Architecture Decision Records (ADRs)

**[SPEC]**
- [ADR-001: Dual ElevenLabs Protocol (REST Primary + Isolated Read-Only MCP)](adr/ADR-001-dual-elevenlabs-protocol.md)
- [ADR-002: Persian-First Synthesis (`eleven_v4_turbo` / `eleven_v4`) & Dual-Track Beats](adr/ADR-002-persian-v4-and-v4-turbo.md)
- [ADR-003: Block-Level Audio CAS & Isolated Hook A/B Variants](adr/ADR-003-block-cas-and-hook-ab.md)
- [ADR-004: PCM 24 kHz Zero-Drift Stitching & AAC Edit-List Mastering](adr/ADR-004-pcm24k-zero-drift-and-aac-editlist.md)
- [ADR-005: `LoadCredentialEncrypted` & Atomic 2-Phase Credit Governor](adr/ADR-005-loadcredential-and-credit-governor.md)
- [ADR-006: Composable Overlay & Ad Engine (`CompositionGraphV1`)](adr/ADR-006-composable-overlay-and-ad-engine.md)

---

## 4. Contract Tests Enforcing Zero Documentation Drift

**[SPEC]**
Documentation is verified automatically in CI on every pull request:
- `tests/test_v20_wave4_docs_and_3d_contract.py` — Verifies `README.md` lists all 11 MCP tools, 6 genre capsules, 9 style packs, 10 scene types, deployment anchors, valid `docs/` & `deploy/` relative links, and zero removed legacy references.
- `tests/test_agent_surface.py` — Verifies `AGENTS.md`, `persiancraft/agent_docs/*`, MCP tool docstrings/defaults/hints, and `.claude/skills/persiancraft-architect/SKILL.md` (`<= 150` lines + 4 reference files).
- `tests/test_ecosystem_hardening.py` & `.github/workflows/ci.yml` — Enforces exact byte parity `cmp -s TIERS.md persiancraft/agent_docs/tiers.md`.
