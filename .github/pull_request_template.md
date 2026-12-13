## Summary

- What modular contract / plugin / overlay / pipeline / workflow does this PR touch?
- Any architectural invariants or security boundaries affected?

## Verification Checklist

- [ ] `uvx ruff==0.17.7 check .` passes with 0 errors
- [ ] `uvx ty==1.4.0 check persiancraft evals tests/property tests/contract --python .venv/bin/python` passes with 0 errors
- [ ] `.venv/bin/pytest -q --cov=persiancraft --cov-branch --cov-fail-under=80` passes with 0 failures (strictly offline, 0 cloud spend)
- [ ] `.venv/bin/python -m evals.harness --trials 3` passes (`pass^3 = 1.00`)
- [ ] `gitleaks detect --source . --redact` passes with 0 findings
- [ ] `cmp -s TIERS.md persiancraft/agent_docs/tiers.md` passes (byte-identical)
- [ ] Modular contracts preserved: `PluginKind` = 9, MCP `TOOL_NAMES` = 10, `config/linter_rules.json` = 17 rules, extensions wired via `PluginRegistry` / `HookBus`, zero subject-specific hardcoding in core
