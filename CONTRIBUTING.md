# Contributing to PersianCraft

## Workflow

1. Create a feature branch from `main` using Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`, `ci:`).
2. Follow the ubiquitous domain vocabulary in [`GLOSSARY.md`](GLOSSARY.md) and record significant architectural decisions in [`docs/adr/`](docs/adr/).
3. Keep every extension modular: prefer registering a plugin under one of the 9 contracts in `persiancraft/core/plugins.py` or subscribing to `HookBus` in `persiancraft/core/hooks.py` rather than coupling logic into core.
4. Run the full local verification gate before opening a PR:

```bash
uv run pytest -v
ruff check persiancraft tests
node --check renderer/engine/cdp_pipe.mjs renderer/templates/overlays.js
gitleaks detect --source . --redact
```
